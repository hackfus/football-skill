"""
Multi-language Research Query Planner（2026-08-16）

把"大而全单次搜索"（球队A vs 球队B 伤停 首发 战意）改为：
    按球队 × 按研究主题（intent）× 按语言
生成有限、可控、可解释的 query plan。

输入（防 confirmation bias 的代码级约束）：
- TeamEntity ×2（含多语言别名）
- LocaleProfile（赛事 → 语言）
- competition 上下文（is_cup / competition_key / league_name）
- **绝不接收 EV / bet selection / 推荐方向 / model probability / bookmaker**

输出：PlannedQuery 列表（query / language / intent / team_id / priority / pass），
供后续 provider 执行与审计（知道到底搜索过什么）。

分层（PASS）：
  P1 当地语言核心（伤停/缺阵/停赛/首发）——最高优先级
  P2 当地语言扩展（发布会/轮换/赛程/战意；杯赛加次回合/总比分）
  P3 英文 fallback（英文名 + en terms）
  P4 alias / 简称 fallback（预算富余时）

Budget：LIGHT 2-4 / STANDARD 4-8 / DEEP 8-15（配置 data/research_terms.json），
绝不无限 fan-out（语言 × alias × intent 笛卡尔积）。

去重：normalize（NFKC/小写/去空白）后去重，同一 query 只执行一次。
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .team_entity import EntityResolver, TeamEntity, normalize_name
from .competition_locale import LocaleProfile

logger = logging.getLogger(__name__)

# 核心 intent（P1）：伤停/首发 必选优先，缺阵/停赛 预算富余时补充
_CORE_INTENTS = ["injury", "lineup", "absence", "suspension"]
# 扩展 intent（P2）：发布会/轮换/赛程/战意
_EXTRA_INTENTS = ["press_conference", "rotation", "schedule_congestion", "motivation"]
# 杯赛扩展 intent：次回合 / 总比分（rotation 在杯赛语境提前）
_CUP_EXTRA_INTENTS = ["second_leg", "aggregate_score"]


@dataclass
class PlannedQuery:
    """单条计划搜索（可观测：语言/主题/球队/优先级/分层）。"""
    query: str
    language: str
    intent: str
    team_id: Optional[str]
    team_name: str
    priority: int          # 0 最高
    pass_no: str           # P1..P4

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "query_language": self.language,
            "query_intent": self.intent,
            "team_id": self.team_id,
            "team_name": self.team_name,
            "priority": self.priority,
            "search_pass": self.pass_no,
        }


def _normalize_query(query: str) -> str:
    """query 归一化（去重键）：NFKC + 小写 + 压缩空白。"""
    return normalize_name(query)


class QueryPlanner:
    """基于配置术语词典的 query planner（无 LLM 自由翻译）。"""

    def __init__(self, terms_path: Optional[str | Path] = None):
        self.budgets: dict[str, int] = {"LIGHT": 4, "STANDARD": 8, "DEEP": 15}
        self.terms: dict[str, dict] = {}
        self._load(terms_path)

    def _load(self, terms_path: Optional[str | Path]) -> None:
        if not terms_path:
            return
        p = Path(terms_path)
        if not p.exists():
            logger.warning("query terms 文件不存在（%s）——planner 仅英文 fallback", p)
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("query terms 解析失败（%s）: %s", p, e)
            return
        self.budgets = {k: int(v) for k, v in data.get("budgets", self.budgets).items()}
        self.terms = data.get("terms", {})
        logger.info("query terms 已加载: %d 种语言", len(self.terms))

    # ── 入口 ────────────────────────────────────────────────

    def plan(self, home: Optional[TeamEntity], away: Optional[TeamEntity],
             locale: Optional[LocaleProfile],
             competition_ctx: Optional[dict] = None,
             level: str = "STANDARD") -> list[PlannedQuery]:
        """生成 query plan（budget 内，去重，分层）。

        competition_ctx: {"is_cup": bool, "competition_key": str,
                          "league_name": str}——只用于 intent 调整，不含投注信息。
        """
        budget = self.budgets.get(level, 8)
        competition_ctx = competition_ctx or {}
        is_cup = bool(competition_ctx.get("is_cup"))
        langs = [lg for lg in ((locale.languages if locale else None) or ["en"])]
        if not langs:
            langs = ["en"]
        extra = list(_EXTRA_INTENTS)
        if is_cup:
            # 杯赛：rotation 提前 + 次回合/总比分 intent 加入
            extra = ["press_conference", "rotation"] + list(_CUP_EXTRA_INTENTS)
            extra += ["schedule_congestion", "motivation"]

        queries: list[PlannedQuery] = []
        seen: set[str] = set()
        prio_counter = {"n": 0}

        def add(query: str, language: str, intent: str, entity: Optional[TeamEntity],
                pass_no: str) -> bool:
            key = _normalize_query(query)
            if not key or key in seen:
                return False
            if len(queries) >= budget:
                return False
            seen.add(key)
            queries.append(PlannedQuery(
                query=query, language=language, intent=intent,
                team_id=entity.team_id if entity else None,
                team_name=entity.canonical_name if entity else "",
                priority=prio_counter["n"], pass_no=pass_no))
            prio_counter["n"] += 1
            return True

        def term(lang: str, intent: str) -> Optional[str]:
            t = (self.terms.get(lang) or {}).get(intent) or []
            return t[0] if t else None

        def local_name(entity: Optional[TeamEntity]) -> str:
            if entity is None:
                return ""
            names = entity.search_names()
            return names[0] if names else entity.canonical_name

        def en_name(entity: Optional[TeamEntity]) -> str:
            if entity is None:
                return ""
            for n in entity.aliases.get("english", []):
                return n
            return entity.canonical_name

        teams = [(home, "home"), (away, "away")]

        # ── PASS 1：当地语言核心（每语言 × 每队 × 核心 intent，预算均分） ──
        # 语言越多，每语言保留的核心意图越少（防止语言 × 意图 fan-out 超预算）
        per_lang = max(1, min(len(_CORE_INTENTS), budget // (len(langs) * 2)))
        for lang in langs:
            for entity, _side in teams:
                name = local_name(entity)
                for intent in _CORE_INTENTS[:per_lang]:
                    t = term(lang, intent)
                    if t:
                        add(f"{name} {t}", lang, intent, entity, "P1")

        # ── PASS 2：当地语言扩展（每语言 × 每队 × 扩展 intent） ──
        for lang in langs:
            for entity, _side in teams:
                name = local_name(entity)
                for intent in extra:
                    t = term(lang, intent)
                    if t:
                        add(f"{name} {t}", lang, intent, entity, "P2")

        # ── PASS 3：英文 fallback（locale 无英文时用英文名 + en terms） ──
        if "en" not in langs:
            for entity, _side in teams:
                name = en_name(entity)
                for intent in _CORE_INTENTS[:2]:   # injury / absence 足够
                    t = term("en", intent)
                    if t:
                        add(f"{name} {t}", "en", intent, entity, "P3")

        # ── PASS 4：alias / 简称 fallback（预算富余时） ──
        for entity, _side in teams:
            if entity is None:
                continue
            short = entity.aliases.get("short", [])
            if not short:
                continue
            t = term(langs[0], "injury")
            if t:
                add(f"{short[0]} {t}", langs[0], "injury", entity, "P4")

        return queries


_planner_cache: dict = {}


def get_planner(terms_path: Optional[str | Path] = None) -> QueryPlanner:
    """模块级缓存单例（避免每 task 重复解析 JSON）。"""
    key = str(terms_path or "")
    if key not in _planner_cache:
        _planner_cache[key] = QueryPlanner(terms_path)
    return _planner_cache[key]


def _is_cup_competition(competition_key: Optional[str],
                        league_name: Optional[str]) -> bool:
    """杯赛判定：canonical key 或联赛名含杯赛特征（欧冠/欧联/欧协/解放者/南美杯/各国杯）。"""
    key = str(competition_key or "")
    name = str(league_name or "")
    if any(k in key for k in ("cup", "uefa_", "conmebol_")):
        return True
    return any(k in name for k in ("杯", "欧冠", "欧联", "欧协"))
