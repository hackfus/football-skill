"""
结构化情报 schema + 校验

架构硬约束（代码级）：
- LLM 不能改概率：结果中出现 p_* / probability / ev / edge 字段 → 拒绝该条
- 风险类型与来源类型必须在配置白名单内
- facts 必须有 claim 与 source
"""
import json
import logging
import re
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

# 概率/EV 相关字段名（出现即拒绝）——LLM 不能改概率
# 精确匹配避免误拒合法词（如 problem 含 'prob' 前缀）
_FORBIDDEN_KEYS = re.compile(r"^(p_|prob$|probability|ev$|ev_|edge|odds|kelly)", re.IGNORECASE)
_FORBIDDEN_NESTED = ("p_1x2", "p_model", "p_market", "ev", "edge_pp")

# intent 关键词推断（2026-08-16）：agent 未填 intent 时按 claim 关键词
# 轻量推断（契约补全；避免"有情报却归 other 导致维度丢失"）。
# 优先级按列表顺序（首个命中）；无命中 → other。
_INTENT_KEYWORDS = [
    ("suspension", ["停赛", "禁赛", "红牌", "suspended", "suspension"]),
    ("injury", ["伤缺", "伤停", "受伤", "缺阵", "伤愈", "injury", "injured",
                "doubtful", "ruled out"]),
    ("lineup", ["首发", "阵容", "lineup", "rotation", "轮换"]),
    ("press_conference", ["发布会", "赛前采访", "press conference"]),
    ("schedule_congestion", ["赛程", "密集", "双赛", "fixture",
                             "congestion"]),
    ("motivation", ["战意", "保级", "争冠", "motivation", "relegation",
                    "title race"]),
]


def infer_intent(claim: str) -> str:
    text = str(claim or "").lower()
    for intent, kws in _INTENT_KEYWORDS:
        if any(kw in text for kw in kws):
            return intent
    return "other"


# fact intent 白名单（evidence 维度归类；与 query_planner 的 intent 对齐）
_FACT_INTENTS = (
    "injury", "absence", "suspension", "lineup", "rotation",
    "press_conference", "schedule", "schedule_congestion", "motivation",
    "second_leg", "aggregate_score", "other",
)

# favorable_to（该情报利好哪一方，2026-08-16）：home / away / neutral。
# agent 显式填写（SCHEMA_HINT 已声明）；未填时 ingest 层按 claim 关键词
# + 队名实体推断（见 infer_favorable_to），绝不因缺字段丢维度。
_FACT_FAVORABLE = ("home", "away", "neutral")

# 明确方向词（最高优先级，命中即定）
_FOR_HOME_KEYWORDS = (
    "利好主队", "主队利好", "对主队有利", "有利于主队", "主队占优",
    "主队优势", "主队更被看好", "favor home", "favours home", "favors home",
    "advantage home", "boost for home", "good news for home",
)
_FOR_AWAY_KEYWORDS = (
    "利好客队", "客队利好", "对客队有利", "有利于客队", "客队占优",
    "客队优势", "客队更被看好", "favor away", "favours away", "favors away",
    "advantage away", "boost for away", "good news for away",
)
# 队名 + 正面词 → 利好该队；队名 + 负面词 → 利好对方
_POSITIVE_WORDS = (
    "回归", "复出", "伤愈", "恢复训练", "状态出色", "状态火热", "状态正佳",
    "连胜", "两连胜", "三连胜", "主力齐整", "满员", "可出战", "解禁",
    "available", "return", "back in", "in form", "good form", "boosted",
)
_NEGATIVE_WORDS = (
    "缺阵", "伤缺", "伤停", "停赛", "禁赛", "缺席", "无缘", "受伤",
    "报销", "伤停名单", "ruled out", "suspended", "injured", "absent",
    "out of", "doubtful",
)


def normalize_favorable_to(value: Any) -> Optional[str]:
    """agent 显式填写的 favorable_to 规范化；空/未知 → None（留给 ingest 推断）。"""
    v = str(value or "").strip().lower()
    if v in ("home", "主队", "主", "home_team", "h"):
        return "home"
    if v in ("away", "客队", "客", "away_team", "a"):
        return "away"
    if v in ("neutral", "中性", "无", "none", "null", "n"):
        return "neutral"
    return None


def infer_favorable_to(claim: str, home_team: str = "", away_team: str = "") -> str:
    """按 claim 推断利好方向（契约补全，与 infer_intent 同思路）。

    优先级：明确方向词 → 队名+正面词（利好该队）→ 队名+负面词（利好对方）
    → 无明确倾向 neutral。队名实体匹配用 team_entity.normalize_name 归一。
    """
    text = str(claim or "").lower()
    if any(kw in text for kw in _FOR_HOME_KEYWORDS):
        return "home"
    if any(kw in text for kw in _FOR_AWAY_KEYWORDS):
        return "away"
    from .team_entity import normalize_name
    tn = normalize_name(text)
    h = normalize_name(str(home_team or ""))
    a = normalize_name(str(away_team or ""))
    has_h = bool(h) and h in tn
    has_a = bool(a) and a in tn
    # 称谓实体（"主队"/"客队"字样）与队名实体同权
    says_home = "主队" in text
    says_away = "客队" in text
    has_pos = any(kw in text for kw in _POSITIVE_WORDS)
    has_neg = any(kw in text for kw in _NEGATIVE_WORDS)
    if has_pos:
        if has_h and not has_a:
            return "home"
        if has_a and not has_h:
            return "away"
        if says_home and not says_away:
            return "home"
        if says_away and not says_home:
            return "away"
    if has_neg:
        if has_a and not has_h:
            return "home"   # 客队负面 → 利好主队
        if has_h and not has_a:
            return "away"   # 主队负面 → 利好客队
        if says_away and not says_home:
            return "home"
        if says_home and not says_away:
            return "away"
    return "neutral"


def _parse_dt(value: Optional[str]):
    """宽松 ISO8601 / 'YYYY-MM-DD HH:MM:SS' 解析（published_at 校验用）。

    2026-08-16 审查：与 evidence._parse_dt 完全同语义，合并为单一实现
    （schema 为源，evidence 引用），避免同包两份漂移。
    """
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except (ValueError, TypeError):
        try:
            return datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S")
        except (ValueError, TypeError):
            return None


class SchemaError(Exception):
    pass


def validate_result(data: Any, cfg: dict) -> dict:
    """
    校验 agent 返回的结构化结果。

    返回规范化后的 dict；非法输入抛 SchemaError（ingest 层捕获并跳过）。
    """
    if not isinstance(data, dict):
        raise SchemaError("结果不是 JSON 对象")

    # 1. 顶层拒绝概率字段（LLM 不能改概率）
    for key in data:
        if _FORBIDDEN_KEYS.match(str(key)) or str(key) in _FORBIDDEN_NESTED:
            raise SchemaError(f"结果包含被禁止的概率/EV 字段: {key}")

    # 2. facts（空数组 = agent 明确报告无搜索结果 → NO_SEARCH_RESULTS，非错误）
    facts = data.get("facts")
    if not isinstance(facts, list):
        raise SchemaError("facts 必须是数组")
    valid_facts = []
    for i, f in enumerate(facts):
        if not isinstance(f, dict):
            raise SchemaError(f"facts[{i}] 不是对象")
        claim = (f.get("claim") or "").strip()
        source = (f.get("source") or "").strip()
        if not claim:
            raise SchemaError(f"facts[{i}] 缺少 claim")
        ftype = str(f.get("source_type") or "unknown").lower()
        if ftype not in cfg["source_types"]:
            raise SchemaError(f"facts[{i}] 非法 source_type: {ftype}")
        for key in f:
            if _FORBIDDEN_KEYS.match(str(key)) or str(key) in _FORBIDDEN_NESTED:
                raise SchemaError(f"facts[{i}] 包含被禁止字段: {key}")
        # intent（可选）：evidence 维度归类（白名单；agent 未填时按
        # claim 关键词轻量推断，避免"有情报却归 other 导致维度丢失"）
        fintent = str(f.get("intent") or "").strip().lower()
        if not fintent:
            fintent = infer_intent(claim)
        if fintent not in _FACT_INTENTS:
            raise SchemaError(f"facts[{i}] 非法 intent: {fintent}")
        published_at = f.get("published_at")
        if published_at is not None:
            if not isinstance(published_at, str):
                raise SchemaError(f"facts[{i}] published_at 必须是字符串或 null")
            # 2026-08-16（B2）：published_at 必须是可解析时间戳——
            # freshness 判定依赖它；不可解析值会被 evidence 层当
            # UNKNOWN_FRESHNESS 保守处理，这里直接拒绝更明确
            if _parse_dt(published_at) is None:
                raise SchemaError(
                    f"facts[{i}] published_at 不是 ISO8601/YYYY-MM-DD HH:MM:SS: "
                    f"{published_at!r}（未知时间请填 null，不要用搜索时间冒充）")
        # favorable_to（可选，2026-08-16）：利好主队/客队/中性标识。
        # 非法值宽松处理为 None（不整条拒绝）→ ingest 层按 claim 推断。
        favorable_to = normalize_favorable_to(f.get("favorable_to"))
        valid_facts.append({"claim": claim, "source": source, "source_type": ftype,
                            "intent": fintent, "published_at": published_at,
                            "favorable_to": favorable_to})

    # 3. uncertainties
    uncertainties = data.get("uncertainties")
    if uncertainties is None:
        uncertainties = []
    if not isinstance(uncertainties, list):
        raise SchemaError("uncertainties 必须是数组")
    uncertainties = [str(u) for u in uncertainties]

    # 4. risks
    risks = data.get("risks")
    if risks is None:
        risks = []
    if not isinstance(risks, list):
        raise SchemaError("risks 必须是数组")
    valid_risks = []
    for i, r in enumerate(risks):
        if not isinstance(r, dict):
            raise SchemaError(f"risks[{i}] 不是对象")
        rtype = str(r.get("type") or "other").lower()
        if rtype not in cfg["risk_types"]:
            raise SchemaError(f"risks[{i}] 非法 type: {rtype}")
        detail = (r.get("detail") or "").strip()
        if not detail:
            raise SchemaError(f"risks[{i}] 缺少 detail")
        valid_risks.append({"type": rtype, "detail": detail})

    # 5. notes
    notes = data.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise SchemaError("notes 必须是字符串")
    if notes is not None and (_FORBIDDEN_KEYS.search(notes) or any(
            kw in notes.lower() for kw in ("ev=", "edge=", "p_model", "p_market"))):
        # notes 中夹带概率/EV 表述也拒绝（宽松检测）
        raise SchemaError("notes 包含被禁止的概率/EV 表述")

    return {
        "facts": valid_facts,
        "uncertainties": uncertainties,
        "risks": valid_risks,
        "notes": (notes or "").strip(),
    }


def parse_result_line(line: str, cfg: dict) -> Optional[dict]:
    """解析结果文件的一行 JSON（容错：坏行返回 None）。"""
    line = line.strip()
    if not line:
        return None
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        logger.warning("结果行 JSON 解析失败，跳过: %.80s", line)
        return None
    try:
        return validate_result(data, cfg)
    except SchemaError as e:
        logger.warning("结果行校验失败，跳过: %s", e)
        return None
