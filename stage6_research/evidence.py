"""
Evidence Coverage Model（2026-08-16）

回答两个问题：
  A. 何时认为 Research 已经"足够"（COMPLETE 判定 + Early Stop 条件）
  B. Research 为什么"情报不足"（结构化 failure reason，替代笼统文案）

维度状态（per evidence dimension）：
  NOT_SEARCHED           该维度无搜索意图（query_plan 未覆盖）
  NO_EVIDENCE            有搜索意图但无任何结果
  FOUND_LOW_CONFIDENCE   有结果但 tier4/未知来源 或 信息过期
  FOUND_RELIABLE         tier1-3 + 时效合格
  CONFLICTING            同维度存在互相矛盾的声明（否定词对启发式）

COMPLETE 判定（配置化，非"结果数>0"）：
  核心维度（联赛 injuries/suspensions；杯赛 +rotation）中
  FOUND_RELIABLE 数量 ≥ core_required，且
  可靠来源（tier1/2）数量 ≥ tier_min，且
  证据时效合格（evidence_max_age_hours）

Early Stop：is_complete() 纯函数——执行循环每 query 后评估，
coverage 达标即停止（本阶段提供判定，provider 执行循环接入）。

Failure reason codes：
  NO_SEARCH_RESULTS / NO_RELIABLE_SOURCES / NO_RECENT_SOURCES /
  TEAM_ALIAS_MISSING / LOCALE_RESOLUTION_FAILED / INSUFFICIENT_COVERAGE /
  SOURCE_CONFLICT / SEARCH_PROVIDER_ERROR / QUERY_BUDGET_EXHAUSTED
"""
import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# evidence 维度
DIMENSIONS = ("injuries", "suspensions", "lineup", "rotation",
              "press_conference", "schedule", "motivation")

# 维度状态
NOT_SEARCHED = "NOT_SEARCHED"
NO_EVIDENCE = "NO_EVIDENCE"
FOUND_LOW_CONFIDENCE = "FOUND_LOW_CONFIDENCE"
FOUND_RELIABLE = "FOUND_RELIABLE"
CONFLICTING = "CONFLICTING"

# intent → evidence 维度（与 query_planner / schema 的 intent 对齐）
INTENT_TO_DIM = {
    "injury": "injuries", "absence": "injuries",
    "suspension": "suspensions",
    "lineup": "lineup", "rotation": "rotation",
    "press_conference": "press_conference",
    "schedule_congestion": "schedule",
    "second_leg": "schedule", "aggregate_score": "schedule",
    "motivation": "motivation",
}

# 冲突检测启发式：同维度 claim 的否定/肯定词对（文档说明为启发式，非语义判定）
_NEGATIVE_WORDS = ("不会", "缺阵", "伤缺", "停赛", "无缘", "缺席", "不能出场",
                   "out", "injured", "absent", "suspended", "ruled out", "doubtful")
_POSITIVE_WORDS = ("将出场", "复出", "首发", "可用", "available", "return",
                   "back", "fits", "cleared")


def _parse_dt(value: Optional[str]):
    """单一实现（2026-08-16 审查）：与 schema._parse_dt 同语义，
    统一引用 schema（避免同包两份漂移）。"""
    from .schema import _parse_dt as _impl
    return _impl(value)


FRESH = "FRESH"
STALE = "STALE"
UNKNOWN_FRESHNESS = "UNKNOWN_FRESHNESS"


def freshness_status(fact: dict, searched_at: Optional[str],
                     max_age_hours: float) -> str:
    """情报时效三态（2026-08-16 修复）：

      FRESH              published_at 存在且年龄 ≤ max_age
      STALE              published_at 存在但已过期
      UNKNOWN_FRESHNESS  published_at 缺失/不可解析

    原则：searched_at（什么时间搜到）≠ published_at（情报何时发布）。
    对 injury/suspension/lineup/rotation/press_conference 等强时效情报，
    没有可靠 published_at 绝不能因为"今天刚搜索"就判 fresh——
    一律 UNKNOWN_FRESHNESS（时效未知 → 不算可靠证据）。
    """
    published = _parse_dt(fact.get("published_at"))
    if published is None:
        return UNKNOWN_FRESHNESS
    now = _parse_dt(searched_at)
    if now is None:
        now = datetime.now()
    # naive/aware 混合相减会抛 TypeError——统一转 naive 比较
    age = (now.replace(tzinfo=None) - published.replace(tzinfo=None)).total_seconds()
    return FRESH if age <= max_age_hours * 3600 else STALE


def _is_fresh(fact: dict, searched_at: Optional[str], max_age_hours: float) -> bool:
    """evidence 时效（兼容签名）：FRESH 才算 fresh。

    修复前 published_at 缺省时用 searched_at 冒充（今天刚搜 → 恒 fresh）——
    现在缺 published_at → UNKNOWN_FRESHNESS → 不算 fresh（保守）。
    """
    return freshness_status(fact, searched_at, max_age_hours) == FRESH


def _strip_sentiment(text: str) -> str:
    """去掉否定/肯定情绪词，保留主体短语（冲突判定需共享主体）。"""
    out = text
    for w in _NEGATIVE_WORDS + _POSITIVE_WORDS:
        out = out.replace(w, "")
    return out.strip(" ，。：;: ")


def _conflicts(a: str, b: str) -> bool:
    """同维度两条 claim 是否矛盾（否定/肯定词对启发式）。

    防误报：仅当两条声明**共享主体**（去掉情绪词后的核心短语相似——
    如"前锋伤缺" vs "前锋将出场"）才判冲突；不同球员的声明
    （"A将出场" vs "B伤缺"）不算矛盾。文档说明为启发式，非语义判定。
    """
    la, lb = a.lower(), b.lower()
    neg_a = any(w in la for w in _NEGATIVE_WORDS)
    pos_a = any(w in la for w in _POSITIVE_WORDS)
    neg_b = any(w in lb for w in _NEGATIVE_WORDS)
    pos_b = any(w in lb for w in _POSITIVE_WORDS)
    if not ((neg_a and pos_b) or (neg_b and pos_a)):
        return False
    core_a, core_b = _strip_sentiment(la), _strip_sentiment(lb)
    if not core_a or not core_b:
        return False
    return (core_a[:3] == core_b[:3] or core_a in core_b or core_b in core_a)


def evaluate_coverage(facts: list[dict], cfg: dict,
                      searched_at: Optional[str] = None,
                      searched_intents: Optional[set] = None) -> dict:
    """评估 evidence coverage（facts 已含 source_tier/intent/published_at）。

    返回 {维度: 状态}；searched_intents 为 query_plan 覆盖的 intent 集合
    （缺省 None → 无搜索意图信息，NOT_SEARCHED 不适用）。
    """
    max_age = float(cfg.get("evidence_max_age_hours", 24))
    searched = set(searched_intents or [])
    dims: dict[str, dict] = {d: {"facts": [], "reliable": 0} for d in DIMENSIONS}
    for f in facts:
        dim = INTENT_TO_DIM.get(f.get("intent"), None)
        if dim is None:
            continue
        dims[dim]["facts"].append(f)
    coverage = {}
    searched_dims = _dim_searched(searched)
    for dim, info in dims.items():
        fs = info["facts"]
        if not fs:
            # 有搜索意图但无结果 → NO_EVIDENCE；无意图 → NOT_SEARCHED
            coverage[dim] = NO_EVIDENCE if dim in searched_dims else NOT_SEARCHED
            continue
        # 冲突检测（启发式）
        claims = [f.get("claim", "") for f in fs if f.get("source_tier") in (1, 2, 3)]
        if any(_conflicts(a, b) for i, a in enumerate(claims)
               for b in claims[i + 1:]):
            coverage[dim] = CONFLICTING
            continue
        reliable = any(f.get("source_tier") in (1, 2, 3)
                       and _is_fresh(f, searched_at, max_age) for f in fs)
        coverage[dim] = FOUND_RELIABLE if reliable else FOUND_LOW_CONFIDENCE
    return coverage


def _dim_searched(searched_intents: set) -> set:
    """query_plan 的 intent 集合 → 覆盖的维度集合。"""
    return {INTENT_TO_DIM[i] for i in searched_intents if i in INTENT_TO_DIM}


def is_complete(coverage: dict, level: str, cfg: dict,
                competition_ctx: Optional[dict] = None,
                facts: Optional[list] = None) -> tuple[bool, dict]:
    """COMPLETE 判定（Early Stop 条件）：核心维度可靠数 + 可靠来源数 + 时效。

    2026-08-16 修复（B3）：tier_min 真正参与判定——
      satisfied = 核心维度 FOUND_RELIABLE 数 ≥ core_required
                  AND 可靠来源（source_tier ∈ 1/2）数量 ≥ tier_min
    facts 提供时执行 tier_min 检查；facts 缺失（旧调用方）→ tier_min
    不参与（向后兼容），但记录 not_checked 标记。
    """
    req = (cfg.get("coverage_requirements") or {}).get(level, {})
    core_required = int(req.get("core_required", 2))
    tier_min = int(req.get("tier_min", 2))
    is_cup = bool((competition_ctx or {}).get("is_cup"))
    core = list(cfg.get("coverage_core_cup" if is_cup
                        else "coverage_core_league",
                        ["injuries", "suspensions"]))
    reliable_cores = [d for d in core if coverage.get(d) == FOUND_RELIABLE]
    core_ok = len(reliable_cores) >= core_required
    tier_ok = None
    if facts is not None:
        tier_ok = sum(1 for f in facts
                      if f.get("source_tier") in (1, 2)) >= tier_min
    satisfied = core_ok and (tier_ok is None or tier_ok)
    return satisfied, {"core_required": core_required,
                       "core_reliable": len(reliable_cores),
                       "core": core,
                       "reliable_core_dims": reliable_cores,
                       "tier_min": tier_min,
                       "tier_reliable_sources": (sum(
                           1 for f in facts
                           if f.get("source_tier") in (1, 2))
                           if facts is not None else None),
                       "tier_min_checked": facts is not None,
                       "tier_min_ok": tier_ok}


def failure_reason(coverage: dict, cfg: dict, level: str,
                   competition_ctx: Optional[dict] = None,
                   diagnostics: Optional[dict] = None) -> str:
    """结构化失败原因（替代笼统"情报不足"）。"""
    diag = diagnostics or {}
    facts_count = int(diag.get("results_after_dedup", 0))
    tier_counts = {f"tier{n}_count": int(diag.get(f"tier{n}_count", 0))
                   for n in (1, 2, 3)}
    if int(diag.get("provider_error", 0)) > 0:
        return "SEARCH_PROVIDER_ERROR"
    if facts_count == 0:
        return "NO_SEARCH_RESULTS"
    reliable = (tier_counts["tier1_count"] + tier_counts["tier2_count"]
                + tier_counts["tier3_count"])
    if reliable == 0:
        # 无任何可靠来源：先归因搜索质量问题（alias/locale），否则笼统拒绝
        if diag.get("alias_missing"):
            return "TEAM_ALIAS_MISSING"
        if diag.get("locale_fallback"):
            return "LOCALE_RESOLUTION_FAILED"
        return "NO_RELIABLE_SOURCES"
    # 时效：有可靠来源但全部非 fresh（2026-08-16 B2 区分）：
    #   明确过期（published_at 存在）→ NO_RECENT_SOURCES
    #   时效未知（无 published_at，不能用 searched_at 冒充）→ UNKNOWN_FRESHNESS
    stale_n = int(diag.get("stale_reliable_count", 0))
    unknown_n = int(diag.get("unknown_freshness_count", 0))
    if (stale_n + unknown_n) > 0 and reliable == (stale_n + unknown_n):
        return "NO_RECENT_SOURCES" if (stale_n > 0 and unknown_n == 0)             else "UNKNOWN_FRESHNESS"
    if diag.get("budget_exhausted"):
        return "QUERY_BUDGET_EXHAUSTED"
    if any(v == CONFLICTING for v in coverage.values()):
        return "SOURCE_CONFLICT"
    complete, _ = is_complete(coverage, level, cfg, competition_ctx)
    if not complete:
        return "INSUFFICIENT_COVERAGE"
    return "COMPLETE"


def stale_total(diag: dict) -> int:
    """过期可靠来源数（诊断字段）。"""
    return int(diag.get("stale_reliable_count", 0))
