"""
决策规则 — 纯函数（输入候选 + 上下文 → CANDIDATE / WAIT / SKIP）

规则定稿于 stage5_value/README.md「阶段 7 决策规则草案」。
优先级：SKIP > WAIT > CANDIDATE（顺序检查，命中即止）。

时间口径（2026-08-14）：crawler 的 kickoff/quote timestamp 无时区，
实际属于站点时区（site_timezone，默认 Asia/Shanghai）——"现在"一律按
站点时区取值，不依赖 runner 的 OS 时区（部署到 UTC/Docker 也不漂移）。
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

DECISION_CANDIDATE = "CANDIDATE"
DECISION_WAIT = "WAIT"
DECISION_SKIP = "SKIP"

# 原因代码
R_EV_INSUFFICIENT = "ev_insufficient"
R_MODEL_MARKET_CONFLICT = "model_market_conflict"
R_NO_HISTORY = "no_history"
R_CUP_DISTORTION = "cup_distortion"
R_STALE_QUOTE = "stale_quote"
R_LINEUP_IMMINENT = "lineup_imminent"
R_RESEARCH_MISSING = "research_missing"
R_RESEARCH_STALE = "research_stale"
R_QUOTE_CHANGED = "quote_changed"
R_QUOTE_GONE = "quote_gone"
R_DATA_ERROR = "data_error"
R_EV_EXTREME = "ev_extreme"
R_DIVERGENT_LONG_SHOT = "divergent_long_shot"  # 冷门背离裕度不足（用户策略，2026-08-16）
R_COLD_EV_CAP = "cold_ev_cap"                  # 冷门背离 EV 超上限（模型幻觉治理，2026-08-16）
R_LEAGUE_EXCLUDED = "league_excluded"          # 黑名单赛事（友谊赛等，2026-08-16）
R_COMPETITION_OOD = "competition_out_of_domain"       # 训练库无该赛事（2026-08-17）
R_COMPETITION_INSUFFICIENT = "competition_insufficient_sample"  # 样本不足未验证（2026-08-17）
R_KICKOFF_PASSED = "kickoff_passed"
R_EV_RECOMPUTE = "ev_recompute_unavailable"  # 执行报价无法结算（fail-closed SKIP）


def _site_now(cfg: dict) -> datetime:
    """站点时区的当前时间（naive，与 crawler 无时区时间同口径）。

    site_timezone 缺省 Asia/Shanghai（数据源站点时区，UTC+8 无夏令时）；
    ZoneInfo 不可用时回退固定 UTC+8 偏移——绝不落入 OS 本地时区。
    """
    tz_name = cfg.get("site_timezone", "Asia/Shanghai")
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = timezone(timedelta(hours=8))  # Asia/Shanghai = UTC+8（无 DST）
    return datetime.now(tz).replace(tzinfo=None)


@dataclass
class CandidateContext:
    """规则输入（decide.py 负责从 value/analysis/research/football.db 聚合）。"""
    ev: float
    edge_pp: Optional[float]           # (P_model − P_market) × 100，可负
    selection: str                     # home/draw/away/home_cover/away_cover/over/under
    market_type: str                   # 1x2/ah/ou
    league_name: Optional[str]
    kickoff: Optional[str]             # 'YYYY-MM-DD HH:MM'
    quote_timestamp: Optional[str]     # 'YYYY-MM-DD HH:MM:SS'（created_at）
    quote_odds: Optional[float]        # 1x2 用
    quote_water: Optional[float]       # ah/ou 用
    quote_line: Optional[float] = None # ah/ou 盘口线（复核对比）
    team_n_games: dict = field(default_factory=dict)   # {'home': n, 'away': n}
    research: Optional[dict] = None    # {has_key_risks: bool}；None = 无情报
    quote_current: Optional[dict] = None  # 决策时点复核：None=消失；{odds/water/line}
    # Quote Quality（2026-08-16，Stage5 注入）：
    # {tier, tier_name, outlier, support_n, isolated}——极端 EV 异常检查用
    quote_quality: Optional[dict] = None
    is_cup: Optional[bool] = None      # 优先用训练库 route（None → 关键词 fallback）
    research_status: Optional[str] = None  # NOT_REQUIRED/PENDING/COMPLETE/INSUFFICIENT/FAILED/STALE
    # 冷门/背离诊断（2026-08-16 第三阶段，decide._cold_value_diag 注入）：
    # 1x2 高赔（≥LONG_SHOT_PRICE）+ 执行方向 ≠ 模型最高方向 → 稳定性门槛
    long_shot: bool = False
    direction_divergence: bool = False
    prob_margin_pp: Optional[float] = None  # p_model − breakeven（EV 敏感性）
    # 模型-市场背离连续 penalty（2026-08-17 P0：悬崖消除）——precheck
    # 在 [soft_start, hard_cap] 区间内标记，Stage 8 评分连续扣分
    conflict_penalty: float = 0.0
    # 赛事验证状态与 penalty（2026-08-17 P0 gate）——由 decide._build_ctx
    # 从 analysis.competition_validation_status 注入
    competition_validation_status: Optional[str] = None
    competition_validation_n: int = 0
    competition_penalty: float = 0.0
    now: Optional[datetime] = None


def _abs_edge(edge_pp: Optional[float]) -> Optional[float]:
    return abs(edge_pp) if edge_pp is not None else None


def is_cup(league_name: Optional[str], cfg: dict) -> bool:
    if not league_name:
        return False
    return any(kw in league_name for kw in cfg["cup_keywords"])


def _is_cup_context(ctx: CandidateContext, cfg: dict) -> bool:
    """杯赛判定：训练库 route 优先（'cups'=杯赛），route 未知时关键词 fallback。
    避免"英冠"等含"冠"的联赛被误判为杯赛。"""
    if ctx.is_cup is not None:
        return ctx.is_cup
    return is_cup(ctx.league_name, cfg)


def selection_sides(selection: str) -> tuple[str, ...]:
    """候选方向涉及的队伍侧（draw/over/under → 双方）。"""
    if selection in ("home", "home_cover"):
        return ("home",)
    if selection in ("away", "away_cover"):
        return ("away",)
    return ("home", "away")


def _league_excluded(league_name: Optional[str]) -> bool:
    """黑名单赛事判定（2026-08-16）：友谊赛等低价值/不稳定赛事。
    与联网黑名单同源（project_config.EXCLUDED_LEAGUE_KEYWORDS，
    stage6 research_league_exclude 引用同一常量），子串宽松匹配。
    """
    if not league_name:
        return False
    from project_config import EXCLUDED_LEAGUE_KEYWORDS
    return any(kw in league_name for kw in EXCLUDED_LEAGUE_KEYWORDS)


def _zero_sample(sides: tuple[str, ...],
                 team_n_games: dict) -> tuple[bool, list[str]]:
    """任一方零历史样本（2026-08-16 审计治理）：
    模型对无历史球队的估计是基线默认（Elo 初始值/联赛均值），
    n_games=0 → 概率完全不可信（实测：苏女超主队 0 场 + away@50.0
    EV+556% 等）。返回 (是否零样本, 涉及的零样本队伍)。"""
    zero = [s for s in sides if team_n_games.get(s, 0) == 0]
    return bool(zero), zero


def _minutes_ago(ts_str: Optional[str], fmt: str, now: datetime) -> Optional[float]:
    """时间戳距今多少分钟（报价新鲜度用）。"""
    if not ts_str:
        return None
    try:
        ts = datetime.strptime(ts_str, fmt)
    except ValueError:
        return None
    return (now - ts).total_seconds() / 60.0


def _minutes_until(ts_str: Optional[str], fmt: str, now: datetime) -> Optional[float]:
    """距目标时间还有多少分钟（开赛临近用）。"""
    if not ts_str:
        return None
    try:
        ts = datetime.strptime(ts_str, fmt)
    except ValueError:
        return None
    return (ts - now).total_seconds() / 60.0


def quote_drifted(market_type: str, quote: dict, current: dict, cfg: dict) -> bool:
    """决策时点报价漂移检测（odds/water 容差 + 盘口线变化容差）。

    单一判定来源：evaluate() 的 quote_changed 检查与 decide.py 的
    fallback 报价选择共用本函数，避免两处公式漂移。
    """
    if market_type == "1x2":
        if quote.get("odds") and current.get("odds"):
            if abs(current["odds"] - quote["odds"]) / quote["odds"] \
                    > float(cfg["quote_tolerance"]):
                return True
    else:
        if quote.get("water") and current.get("water"):
            if abs(current["water"] - quote["water"]) / max(quote["water"], 1e-9) \
                    > float(cfg["quote_tolerance"]):
                return True
        # 盘口线变化（≥ 0.25 刻度）→ 合同已变，即使水位未变也必须重算（SKIP 防错配）
        if (quote.get("line") is not None and current.get("line") is not None
                and abs(current["line"] - quote["line"])
                >= float(cfg.get("quote_line_tolerance", 0.25))):
            return True
    return False


def precheck(ctx: CandidateContext, cfg: dict,
             quotes: Optional[list[dict]] = None) -> Optional[tuple[str, list[str]]]:
    """静态/廉价规则预检（不依赖当前数据库报价，0 次 SQL）。

    evaluate() 的前缀子集，按原规则顺序执行；返回 (SKIP, reasons) 或 None=PASS。
    被这里淘汰的候选在 pipeline 中**不再访问 quote DB**。

    静态规则（candidate 自身字段即可判定）：
      ev_insufficient / kickoff_passed / ev_extreme / data_error /
      no_history / model_market_conflict / cup_distortion

    data_error 语义（与原 evaluate 第 4 步优先级一致）：
      quotes=None（evaluate 内复用）→ 用 ctx 的选中报价字段判定；
      pipeline 传入全部候选报价（best+fallbacks）→ 仅当**所有**报价字段
      无效时提前 SKIP（与原逻辑等价：pick 返回的报价必来自该集合，全无效
      则无论选谁都 data_error；非全无效时原逻辑也不必然 data_error，
      留给 evaluate 用 pick 后报价判定）。

    动态规则（必须复核当前可执行报价）留在 evaluate()：
      quote_gone / quote_changed / stale_quote（WAIT 须在动态 SKIP 之后）
    """
    now = ctx.now or _site_now(cfg)

    # ── SKIP 组（静态前缀，顺序与 evaluate 一致） ──────────
    if ctx.ev < float(cfg["min_ev"]):
        return DECISION_SKIP, [R_EV_INSUFFICIENT]

    # 已开赛：比赛开始后报价/首发/阵容信息对 EV 已无执行意义。
    # 必须先于 WAIT 判定（旧实现把负的距开赛分钟也当 < threshold → 误 WAIT，
    # 已开赛比赛被 lineup_imminent 卡死）
    # 2026-08-16 审计：开赛时间缺失 → 无法确认比赛未开赛 → 保守 SKIP
    # （宁缺毋滥；数据刷新后时间戳恢复自然放行）
    kick_minutes = _minutes_until(ctx.kickoff, "%Y-%m-%d %H:%M", now)
    if kick_minutes is None:
        return DECISION_SKIP, [R_KICKOFF_PASSED]
    if kick_minutes <= 0:
        return DECISION_SKIP, [R_KICKOFF_PASSED]

    # 极端 EV（> ev_extreme_threshold，与 Stage5/8 同源）→ 异常检查触发器：
    #   ① quote_quality.outlier（cross-book 严重偏离）→ SKIP（报价本身不可信）
    #   ② 旧候选无 quality 字段 → 保守 SKIP（沿用原语义）
    #   ③ 质量正常（真实高价，如冷门大赔率有 cross-book 支持）→ 放行 Candidate
    # 原则（2026-08-16 B1）：EV 高不是"超强信号"也不是机械禁止——
    # 先验证 quote sanity / market support / bookmaker quality。
    if ctx.ev > float(cfg.get("ev_extreme_threshold", 0.5)):
        qq = ctx.quote_quality or {}
        # 异常报价（cross-book outlier / 孤立低质报价）→ SKIP；
        # 质量正常（真实高价）→ 放行 Candidate
        if qq.get("outlier") or qq.get("isolated"):
            return DECISION_SKIP, [R_EV_EXTREME]
        if not qq:      # 旧 value 产物无 quality 字段 → 保守 SKIP
            return DECISION_SKIP, [R_EV_EXTREME]

    # 冷门背离门槛（2026-08-16 用户策略："减少冷门、要稳定"）：
    # 1x2 高赔（≥LONG_SHOT_PRICE）且执行方向背离模型最高方向的候选，
    # 模型裕度 < cold_value_min_margin_pp → SKIP。裕度 = EV 敏感性
    # （p_model − 盈亏平衡概率）：模型尾部估计误差超过裕度即亏——
    # 门槛保证只有模型对市场错误定价有充分信心的冷门才放行。
    # 方向一致候选 / 让球 / 大小球不适用（无背离语义或不可比）。
    if ctx.market_type == "1x2" and ctx.long_shot and ctx.direction_divergence:
        margin = ctx.prob_margin_pp
        if margin is None or margin < float(cfg["cold_value_min_margin_pp"]):
            return DECISION_SKIP, [R_DIVERGENT_LONG_SHOT]
        # EV 上限（2026-08-16 审计：+556% 等荒谬 EV 治理）：
        # 背离冷门 EV>30% 是模型幻觉特征（模型认为市场错 30pp+），
        # 即使 margin 达标也 SKIP——绝不放行"脱离实际"的回报
        if ctx.ev > float(cfg["cold_value_max_ev"]):
            return DECISION_SKIP, [R_COLD_EV_CAP]

    # 黑名单赛事（2026-08-16 用户反馈：球会友谊不应进下注清单）：
    # 与联网黑名单同源（project_config.EXCLUDED_LEAGUE_KEYWORDS）——
    # 友谊赛等低价值/不稳定赛事不参与任何下注决策
    if _league_excluded(ctx.league_name):
        return DECISION_SKIP, [R_LEAGUE_EXCLUDED]

    # 赛事验证 gate（2026-08-17 P0）：competition diagnostics 正式进入决策。
    # VALIDATED      → 正常（无拦截）
    # WEAK_VALIDATION → 标记 competition_penalty（Stage 8 连续扣分，不阻断）
    # INSUFFICIENT_SAMPLE → 默认 WAIT（未验证赛事不得仅凭 raw EV 进
    #   ★★/★★★；除非未来提供显式例外策略）
    # OUT_OF_DOMAIN  → 默认 SKIP（训练库无该赛事，模型不适用）
    # STALE          → 默认 WAIT（2026-08-17：训练数据过旧，概率质量过期）
    comp_status = ctx.competition_validation_status
    if comp_status is not None:
        if comp_status == "OUT_OF_DOMAIN":
            return DECISION_SKIP, [R_COMPETITION_OOD]
        if comp_status in ("INSUFFICIENT_SAMPLE", "STALE"):
            return DECISION_WAIT, [R_COMPETITION_INSUFFICIENT]
        if comp_status == "WEAK_VALIDATION":
            ctx.competition_penalty = 3.0  # Stage 8 评分连续扣分

    # 数据异常（防御，先于报价复核与 no_history/conflict）。
    # 原逻辑在 pick 之后用"选中报价"判定（第 4 步，优先于 5-7 静态规则）：
    # - 全部报价字段无效 → 无论 pick 选中谁都 data_error → 提前 SKIP
    # - 部分无效 → pick 结果依赖 DB（可能选中无效的 best 或有效的 fallback），
    #   无法预知 → 保守 PASS，留给 evaluate 用选中报价精确判定
    # - 全部有效 → 原逻辑不 data_error，5-7 静态规则可安全提前
    if quotes is None:
        quotes = [{"odds": ctx.quote_odds, "water": ctx.quote_water,
                   "line": ctx.quote_line}]
    invalid_any = any(_quote_invalid(ctx.market_type, q) for q in quotes)
    if quotes and invalid_any:
        if all(_quote_invalid(ctx.market_type, q) for q in quotes):
            return DECISION_SKIP, [R_DATA_ERROR]
        return None  # 部分无效：无法预知 pick 结果，保守放行到 evaluate

    edge = _abs_edge(ctx.edge_pp)

    # 零历史样本（2026-08-16 审计治理）：任一方 n_games=0 → 无条件 SKIP。
    # 模型对无历史球队的估计是基线默认值（Elo 初始/联赛均值），概率完全
    # 不可信——实测极端 EV（苏女超 away@50.0 EV+556%）均含零样本队伍。
    # 恒查双方（对手无历史同样影响结算：AH/OU 概率含对手强度）。
    zero_sample, zero_sides = _zero_sample(("home", "away"), ctx.team_n_games)
    if zero_sample:
        return DECISION_SKIP, [R_NO_HISTORY]

    # 历史不足队伍优先拦截（更具体的条件）：背离 > no_history_edge_pp 即 SKIP
    if edge is not None and edge > float(cfg["no_history_edge_pp"]):
        # 运行证据：5-10 场历史的低级别联赛队伍 attack/defence 噪声巨大，
        # 默认强度同样不可信 → 场次 < min_history_games 视为历史不足
        sides = selection_sides(ctx.selection)
        if any(ctx.team_n_games.get(side, 0) < int(cfg.get("min_history_games", 10))
               for side in sides):
            return DECISION_SKIP, [R_NO_HISTORY]

    # 模型-市场背离（2026-08-17 P0 修复：消除 9.9/10.1 悬崖）：
    #   旧：edge > edge_skip_pp(10) → 硬 SKIP——9.9pp 放行高分、10.1pp 突死。
    #   新：连续 penalty 区间 [edge_soft_start, edge_hard_cap] 内不再机械
    #   SKIP，仅标记 conflict_penalty（Stage 8 评分连续扣分）；超过 hard
    #   cap（极端分歧）或叠加低质报价/无验证数据 → 才 fail-safe SKIP。
    #   进入 hard skip 前必须存在"合理逻辑"（极端分歧 / 报价质量 / 验证），
    #   绝不单凭 raw edge 一个数字做离散裁决。
    if edge is not None and edge > float(cfg["edge_soft_start_pp"]):
        hard_cap = float(cfg["edge_hard_cap_pp"])
        qq = ctx.quote_quality or {}
        if edge > hard_cap:
            # 极端分歧 fail-safe（模型认为市场错 20pp+，实测多为幻觉）
            return DECISION_SKIP, [R_MODEL_MARKET_CONFLICT]
        # 连续区间：异常/孤立报价或质量缺失 → SKIP（报价不可信）；
        # 质量正常 → 放行并标记连续 penalty（不再离散跳变）
        if qq.get("outlier") or qq.get("isolated"):
            return DECISION_SKIP, [R_MODEL_MARKET_CONFLICT]
        if not qq:
            return DECISION_SKIP, [R_MODEL_MARKET_CONFLICT]
        ctx.conflict_penalty = round(
            (edge - float(cfg["edge_soft_start_pp"]))
            * float(cfg["edge_penalty_per_pp"]), 2)

    if edge is not None and edge > float(cfg["cup_edge_pp"]) \
            and _is_cup_context(ctx, cfg):
        return DECISION_SKIP, [R_CUP_DISTORTION]

    return None


def _quote_invalid(market_type: str, q: dict) -> bool:
    """报价字段无效（data_error 判定，与 evaluate 同公式）。"""
    if market_type == "1x2":
        return not q.get("odds") or q.get("odds") <= 1
    return q.get("water") is None


def evaluate(ctx: CandidateContext, cfg: dict) -> tuple[str, list[str]]:
    """对候选输出 (decision, reasons)。SKIP > WAIT > CANDIDATE。

    先执行静态 precheck（无 DB 依赖）；通过后再判动态规则
    （quote_gone / quote_changed）与 WAIT 组。
    """
    now = ctx.now or _site_now(cfg)

    static_skip = precheck(ctx, cfg)
    if static_skip is not None:
        return static_skip

    # ── SKIP 组（动态，依赖当前可执行报价） ────────────────
    # data_error 已在 precheck 用同一 ctx 报价判定过（quotes=None 路径），
    # 此处无需重复（2026-08-16 审查清理）

    # 报价复核（decide.py 注入）：消失 / 漂移超容差 → SKIP
    if ctx.quote_current is None:
        return DECISION_SKIP, [R_QUOTE_GONE]
    if quote_drifted(ctx.market_type,
                     {"odds": ctx.quote_odds, "water": ctx.quote_water,
                      "line": ctx.quote_line},
                     ctx.quote_current, cfg):
        return DECISION_SKIP, [R_QUOTE_CHANGED]

    # ── WAIT 组（可叠加） ─────────────────────────────────
    reasons_wait: list[str] = []
    minutes_since = _minutes_ago(ctx.quote_timestamp, "%Y-%m-%d %H:%M:%S", now)
    if minutes_since is None or minutes_since > float(cfg["stale_quote_minutes"]):
        reasons_wait.append(R_STALE_QUOTE)   # 缺失时间戳同样保守 WAIT

    kick_minutes = _minutes_until(ctx.kickoff, "%Y-%m-%d %H:%M", now)
    # lineup_imminent（2026-08-16 B5 修正 + 后续收紧）：阵容是否已验证只由
    # coverage.lineup 决定（FOUND_RELIABLE / FOUND_LOW_CONFIDENCE /
    # CONFLICTING = 已搜到实际阵容情报）——禁止通过 "COMPLETE + 无 lineup
    # 风险条目" 反推（没搜到阵容情报 ≠ 已确认无风险）。
    # 注意：agent 的 lineup 风险条目（如"可能轮换"）不反向拉低——
    # 那是有证据的风险声明，不代表首发未定；真正需要等首发的是
    # coverage.lineup 缺失（没搜到任何阵容信息）。
    # 兼容：旧 research 记录无 coverage 字段 → 视为阵容未知（保守 WAIT）。
    # 阵容未知只影响 risk/explanation（WAIT 非阻断），不阻止 Candidate。
    coverage = (ctx.research or {}).get("coverage") or {}
    lineup_covered = coverage.get("lineup") in (
        "FOUND_RELIABLE", "FOUND_LOW_CONFIDENCE", "CONFLICTING")
    lineup_risk_known = bool(lineup_covered)
    if kick_minutes is not None and 0 < kick_minutes < float(cfg["kickoff_wait_minutes"]) \
            and not lineup_risk_known:
        reasons_wait.append(R_LINEUP_IMMINENT)

    # 2026-08-17 架构重构：联网（research）是信息增强，不是量化裁决。
    # research 缺失/失败/冲突绝不改变 CANDIDATE/WAIT/SKIP 判定——
    # research 状态只作为 annotation（research_status/research_gap 标记），
    # 由 renderer 展示"Research unavailable"，不得篡改量化结果。
    if reasons_wait:
        return DECISION_WAIT, reasons_wait

    return DECISION_CANDIDATE, []
