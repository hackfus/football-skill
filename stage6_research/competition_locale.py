"""
Competition Locale Resolver — 赛事 → 国家/地区 → 搜索语言（2026-08-16）

解决 Research 只能中文/英文搜索的问题：不同赛事应优先当地语言
（英超 → en-GB、日职 → ja-JP、韩K → ko-KR、巴甲 → pt-BR …）。

设计：
- canonical competition key：优先 competition_id（= sclass_id，权威数值 ID，
  跨 stage 稳定）；league_name 经静态 alias 映射到语义 key
  （"欧冠"/"欧洲冠军联赛"/"UEFA Champions League" → uefa_champions_league）
- alias 匹配：精确优先，≥3 字符才子串——避免 西甲/墨西甲、J1/J2、
  K League 1/K League 2 误归一
- 洲际赛事（欧冠/解放者杯）：region + primary languages + 参赛球队当地
  语言（从 Team Entity Resolver 推导），形成多通道搜索
- 国家队赛事：按参赛队 country → language（country_languages 表）
- fallback：competition 未识别 → 球队 country → language → ["en"]，
  并标记 locale_resolution_fallback=true（绝不 crash）

配置：data/competition_locales.json（可扩展，不硬编码进主逻辑）
"""
import json
import logging
from pathlib import Path
from typing import Optional

from .team_entity import EntityResolver, TeamEntity

logger = logging.getLogger(__name__)
# team_entity 的 country 字段为中文名（team_aliases.json 配置）——
# 归一为 ISO alpha-2 供 country_languages 查询
_CN_COUNTRY_TO_ISO = {
    "日本": "JP", "韩国": "KR", "中国": "CN", "巴西": "BR", "葡萄牙": "PT",
    "阿根廷": "AR", "西班牙": "ES", "墨西哥": "MX", "哥伦比亚": "CO",
    "智利": "CL", "秘鲁": "PE", "厄瓜多尔": "EC", "乌拉圭": "UY",
    "巴拉圭": "PY", "玻利维亚": "BO", "委内瑞拉": "VE",
    "土耳其": "TR", "沙特阿拉伯": "SA", "沙特": "SA", "阿联酋": "AE",
    "卡塔尔": "QA", "英格兰": "GB", "英国": "GB", "美国": "US",
    "澳大利亚": "AU", "爱尔兰": "IE", "新西兰": "NZ",
    "德国": "DE", "奥地利": "AT", "瑞士": "CH", "法国": "FR",
    "比利时": "BE", "荷兰": "NL", "意大利": "IT", "瑞典": "SE",
    "挪威": "NO", "丹麦": "DK", "芬兰": "FI", "希腊": "GR",
    "俄罗斯": "RU", "波兰": "PL", "捷克": "CZ", "匈牙利": "HU",
    "罗马尼亚": "RO", "保加利亚": "BG", "塞尔维亚": "RS",
    "斯洛伐克": "SK", "克罗地亚": "HR", "阿尔巴尼亚": "AL",
    "乌克兰": "UA", "埃及": "EG", "摩洛哥": "MA", "苏格兰": "GB",
}


def _iso_country(country):
    """country（中文名或 ISO）→ ISO alpha-2；未知返回 None。"""
    if not country:
        return None
    c = str(country).strip()
    if len(c) == 2 and c.isascii() and c.isalpha():  # isalpha 对 CJK 也为 True
        return c.upper()
    return _CN_COUNTRY_TO_ISO.get(c)



class LocaleProfile:
    """赛事语言档案（输出给 research task）。"""

    def __init__(self, competition_key=None, competition_id=None, country=None,
                 region=None, languages=None, market=None,
                 fallback_languages=None, intercontinental=False,
                 locale_resolution_fallback=False):
        self.competition_key = competition_key
        self.competition_id = str(competition_id) if competition_id is not None else None
        self.country = country            # ISO alpha-2
        self.region = region
        self.languages = list(languages or [])      # 首选搜索语言（去重保序）
        self.market = market                          # BCP-47 语言区域，如 ja-JP
        self.fallback_languages = list(fallback_languages or ["en"])
        self.intercontinental = intercontinental
        self.locale_resolution_fallback = locale_resolution_fallback

    def to_dict(self) -> dict:
        return {
            "competition_key": self.competition_key,
            "competition_id": self.competition_id,
            "country": self.country,
            "region": self.region,
            "preferred_languages": self.languages,
            "search_locale": self.market,
            "fallback_languages": self.fallback_languages,
            "intercontinental": self.intercontinental,
            "locale_resolution_fallback": self.locale_resolution_fallback,
        }


def _match_alias(name: str, alias: str) -> bool:
    """alias 匹配：精确优先；≥3 字符才子串（防 西甲/墨西甲、J1/J2 误匹配）。"""
    if not alias:
        return False
    if name == alias:
        return True
    return len(alias) >= 3 and alias in name


class CompetitionLocaleResolver:
    """静态配置 profile + 训练库 competition_id 索引 + 球队 country 推导。"""

    def __init__(self, locales_path: Optional[str | Path] = None,
                 tr_conn=None):
        self._profiles: list[tuple[dict, dict]] = []   # (spec, aliases)
        self._country_languages: dict[str, list[str]] = {}
        self._id_names: dict[str, str] = {}   # competition_id → 训练库中文名
        self._load(locales_path)
        self._load_training_ids(tr_conn)

    def _load_training_ids(self, tr_conn) -> None:
        """来源：训练库 competition_id → competition_name（中文权威名）。

        使 competition_id（= sclass_id）能定位 profile——即使 league_name
        是 provider 变体/英文名，id 仍可解析到 canonical key（优先使用
        competition_id，而非只依赖 league_name 字符串）。
        """
        if tr_conn is None:
            return
        try:
            rows = tr_conn.execute(
                "SELECT DISTINCT competition_id, competition_name "
                "FROM matches_train").fetchall()
        except Exception as e:  # noqa: BLE001 — 训练库缺失降级 league_name 匹配
            logger.warning("训练库 competition 读取失败（%s）", e)
            return
        for r in rows:
            cid = str(r["competition_id"])
            name = str(r["competition_name"] or "").strip()
            if cid and name and cid not in self._id_names:
                self._id_names[cid] = name
        logger.info("competition_id 索引: %d 个（训练库）", len(self._id_names))

    def _load(self, locales_path: Optional[str | Path]) -> None:
        if not locales_path:
            return
        p = Path(locales_path)
        if not p.exists():
            logger.warning("competition locales 文件不存在（%s）——仅球队 country fallback", p)
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("competition locales 解析失败（%s）: %s", p, e)
            return
        for key, spec in data.items():
            if key == "_country_languages":
                self._country_languages = {
                    str(cc): list(langs) for cc, langs in spec.items()}
                continue
            if not isinstance(spec, dict):
                continue
            spec = dict(spec)
            spec["_key"] = key
            aliases = [a for a in spec.get("aliases", []) if isinstance(a, str)]
            self._profiles.append((spec, aliases))
        logger.info("competition locales 已加载: %d 个 profile + %d 个国家语言",
                    len(self._profiles), len(self._country_languages))

    # ── 解析入口 ────────────────────────────────────────────

    def resolve(self, competition_id: Optional[str] = None,
                league_name: Optional[str] = None,
                home_entity: Optional[TeamEntity] = None,
                away_entity: Optional[TeamEntity] = None) -> LocaleProfile:
        """解析赛事语言档案。

        优先级：competition alias（league_name 匹配）→ 球队 country 推导
        → ["en"] fallback（标记 locale_resolution_fallback）。
        """
        # competition_id 优先：训练库权威名 → profile（即使 league_name 是
        # provider 变体/英文名也能解析）；league_name 作为补充匹配
        name = str(league_name or "")
        id_name = self._id_names.get(str(competition_id or "")) if competition_id else None
        spec = self._match_profile(id_name) if id_name else None
        if spec is None:
            spec = self._match_profile(name)
        if spec is not None:
            return self._profile_from_spec(spec, competition_id,
                                           id_name or name,
                                           home_entity, away_entity)
        # 未识别：球队 country → language 推导
        langs: list[str] = []
        countries = []
        for ent in (home_entity, away_entity):
            cc = _iso_country((ent.country if ent else None) or "")
            if cc:
                countries.append(cc)
                for lg in self._country_languages.get(cc, []):
                    if lg not in langs:
                        langs.append(lg)
        if langs:
            market = self._market_for(langs[0], countries[0] if countries else None)
            return LocaleProfile(
                competition_id=competition_id,
                country=countries[0] if len(set(countries)) == 1 else None,
                languages=langs + [lg for lg in ("en",) if lg not in langs],
                market=market,
                locale_resolution_fallback=True)
        # 完全无法判断 → English fallback + 标记
        return LocaleProfile(competition_id=competition_id,
                             languages=["en"], market="en-GB",
                             locale_resolution_fallback=True)

    def _match_profile(self, name: str) -> Optional[dict]:
        for spec, aliases in self._profiles:
            if any(_match_alias(name, a) for a in aliases):
                return spec
        return None

    def _profile_from_spec(self, spec: dict, competition_id, name,
                           home_entity, away_entity) -> LocaleProfile:
        langs = list(spec.get("languages", []))
        profile = LocaleProfile(
            competition_key=spec.get("_key"),
            competition_id=competition_id,
            country=spec.get("country"),
            region=spec.get("region"),
            languages=langs,
            market=spec.get("market"),
            intercontinental=bool(spec.get("intercontinental", False)),
            locale_resolution_fallback=False,
        )
        if profile.intercontinental:
            # 洲际赛事：primary + 参赛球队当地语言（多通道搜索）
            for ent in (home_entity, away_entity):
                cc = _iso_country((ent.country if ent else None) or "")
                for lg in self._country_languages.get(cc, []):
                    if lg not in profile.languages:
                        profile.languages.append(lg)
        return profile

    @staticmethod
    def _market_for(language: str, country: Optional[str]) -> Optional[str]:
        """language + country → BCP-47 market（en+GB→en-GB；未知 → language 本身）。"""
        if not country:
            return language
        return f"{language}-{country}"
