"""
Team Entity Resolver — 多语言球队名解析（2026-08-15）

解决 Research 搜索召回率问题：同一球队存在中文/英文/当地官方/简称等多种
名称，搜索只用一个名称会严重降低当地语言召回率。

核心原则：
- team_id 是最终 identity（业务主键），alias 只用于搜索，**绝不替代 team_id**
- 防误合并：U21 / B队 / 女足 / 预备队是独立 team_id；raw_name 匹配只做
  归一化后精确匹配，不做模糊/子串匹配（浦和红钻 ≠ 浦和红钻女足）
- 禁止 LLM 自由翻译成为主路径（错译/实体混淆风险）

Alias 来源优先级：
  A. training.db teams.names（结构化中文名，canonical 来源）
  B. data/team_aliases.json（静态官方别名：local/english/chinese/short）
  C. provider 映射（当前无第三方 provider id，预留扩展点）
  D. normalized fallback（raw_name 归一化，仅用于比较/匹配）
  E. LLM 推断：不实现

Normalize（仅比较用，绝不修改原始官方名称）：
  NFKC（全角半角统一）→ 小写 → 去重音（Fenerbahçe→Fenerbahce）→ 压缩空白
"""
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# 与训练库 teams.names 一致的结构化别名（来源 A）
# 静态 alias JSON 结构（来源 B）：
#   {
#     "team_id": {
#       "canonical_name": "官方名（可覆盖）",
#       "country": "日本",
#       "local_language": "ja",
#       "aliases": {
#         "local": ["浦和レッズ"],          # 当地官方语言名
#         "english": ["Urawa Red Diamonds"], # 英文官方名
#         "chinese": ["浦和红钻"],           # 中文名
#         "short": ["浦和", "Urawa Reds"]    # 简称
#       }
#     }
#   }


def normalize_name(name: Optional[str]) -> str:
    """名称归一化（比较/匹配用）：NFKC → 小写 → 去重音 → 压缩空白。

    绝不修改原始官方名称（只用于索引与比较键）。
    """
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name))
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    return re.sub(r"[\s\u3000]+", " ", s).strip()


@dataclass
class TeamEntity:
    """球队实体（identity=team_id；aliases 仅用于搜索）。"""
    team_id: str
    canonical_name: str                      # 官方/首选名（展示与搜索主名）
    country: Optional[str] = None
    local_language: Optional[str] = None
    aliases: dict = field(default_factory=dict)  # {"local": [...], "english": [...], ...}
    raw_name: Optional[str] = None           # 输入原始名（fallback 时使用）
    alias_missing: bool = False              # diagnostic：无当地语言 alias

    def search_names(self) -> list[str]:
        """搜索用球队名（当地语言 → 英文 → 中文 → 简称 → canonical），去重保序。

        注意：raw_name（输入原始名）不参与搜索名——team_id 权威命中时
        raw 可能指向**错误实体**（如浦和红钻 vs 浦和红钻女足），混入会
        泄漏错误实体名称进搜索词；fallback 实体 canonical 即 raw，已覆盖。
        """
        out: list[str] = []
        seen: set[str] = set()
        for lang in ("local", "english", "chinese", "short"):
            for n in self.aliases.get(lang, []):
                key = normalize_name(n)
                if key and key not in seen:
                    seen.add(key)
                    out.append(n)
        key = normalize_name(self.canonical_name)
        if key and key not in seen:
            seen.add(key)
            out.append(self.canonical_name)
        return out


class EntityResolver:
    """训练库结构化名（A）+ 静态 alias 配置（B）→ team_id 实体索引。"""

    def __init__(self, tr_conn=None, aliases_path: Optional[str | Path] = None):
        self._by_id: dict[str, TeamEntity] = {}
        self._name_index: dict[str, str] = {}  # normalize_name → team_id
        self._load_training_names(tr_conn)
        self._load_static_aliases(aliases_path)

    # ── 来源 A：训练库 teams.names ──────────────────────────

    def _load_training_names(self, tr_conn) -> None:
        if tr_conn is None:
            return
        try:
            rows = tr_conn.execute(
                "SELECT team_id, names FROM teams").fetchall()
        except Exception as e:  # noqa: BLE001 — 训练库缺失/损坏不阻塞（降级 raw）
            logger.warning("训练库 teams 读取失败（%s），resolver 降级为 raw_name", e)
            return
        for r in rows:
            tid = str(r["team_id"])
            try:
                names = json.loads(r["names"]) or []
            except (json.JSONDecodeError, TypeError):
                names = []
            if not isinstance(names, list):
                names = []
            names = [n for n in names if isinstance(n, str) and n.strip()]
            ent = TeamEntity(team_id=tid,
                             canonical_name=names[0] if names else tid,
                             aliases={"chinese": list(names)})
            self._by_id[tid] = ent
            for n in names:
                key = normalize_name(n)
                if key and key not in self._name_index:
                    self._name_index[key] = tid
        logger.info("resolver 训练库实体: %d 个", len(self._by_id))

    # ── 来源 B：静态 alias JSON ─────────────────────────────

    def _load_static_aliases(self, aliases_path: Optional[str | Path]) -> None:
        if not aliases_path:
            return
        p = Path(aliases_path)
        if not p.exists():
            logger.info("静态 alias 文件不存在（%s），跳过来源 B", p)
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("静态 alias 文件解析失败（%s）: %s", p, e)
            return
        for tid, spec in data.items():
            if not isinstance(spec, dict):
                continue
            ent = self._by_id.setdefault(
                str(tid), TeamEntity(team_id=str(tid), canonical_name=str(tid)))
            if spec.get("canonical_name"):
                ent.canonical_name = str(spec["canonical_name"])
            ent.country = spec.get("country") or ent.country
            ent.local_language = spec.get("local_language") or ent.local_language
            for lang, names in (spec.get("aliases") or {}).items():
                if not isinstance(names, list):
                    continue
                ent.aliases.setdefault(lang, [])
                for n in names:
                    if isinstance(n, str) and n.strip() and n not in ent.aliases[lang]:
                        ent.aliases[lang].append(n)
                        key = normalize_name(n)
                        if key and key not in self._name_index:
                            self._name_index[key] = str(tid)
        logger.info("resolver 静态 alias 已加载: %s（%d 条）", p, len(data))

    # ── 解析入口 ────────────────────────────────────────────

    def resolve(self, team_id: Optional[str] = None,
                raw_name: Optional[str] = None,
                competition_context: Optional[str] = None) -> TeamEntity:
        """解析球队实体。team_id 优先（identity 不变）；未知时按归一化
        raw_name 精确匹配（防 U21/女足/B队 等误合并——只做精确匹配）。"""
        if team_id and str(team_id) in self._by_id:
            ent = self._by_id[str(team_id)]
        elif raw_name:
            tid = self._name_index.get(normalize_name(raw_name))
            ent = self._by_id[tid] if tid else None
        else:
            ent = None
        if ent is not None:
            # 补充 raw 名（若不在别名中）供搜索/诊断
            if raw_name and raw_name != ent.canonical_name \
                    and not any(normalize_name(raw_name) == normalize_name(n)
                                for n in ent.search_names()):
                ent.raw_name = raw_name
            self._flag_alias_missing(ent)
            return ent
        # fallback：raw_name 作为 canonical（E 级不允许 → 降级 D），
        # 标记 alias_missing（当地语言缺失诊断），绝不 crash
        ent = TeamEntity(team_id=str(team_id) if team_id else "",
                         canonical_name=raw_name or "(未知球队)",
                         raw_name=raw_name,
                         alias_missing=True)
        logger.info("team 未解析（team_id=%s raw=%s），使用 raw_name 降级",
                    team_id, raw_name)
        return ent

    @staticmethod
    def _flag_alias_missing(ent: TeamEntity) -> None:
        ent.alias_missing = not ent.aliases.get("local") \
            and not ent.aliases.get("english")

    # ── 查询辅助 ────────────────────────────────────────────

    def get(self, team_id: str) -> Optional[TeamEntity]:
        return self._by_id.get(str(team_id))

    def lookup_by_name(self, name: str) -> Optional[TeamEntity]:
        tid = self._name_index.get(normalize_name(name))
        return self._by_id.get(tid) if tid else None
