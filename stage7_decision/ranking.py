"""Stage 7B Quant Ranking（2026-08-17 架构重构）。

Quant Decision（Stage 7A，decide.py）之后、Renderer（Stage 8）之前：
仅对量化输入评分，产生 base_score / base_stars / score_components /
diagnostics / hard_gates / decision_reason。

硬性约束：
  1. 联网 research/news/web 一律不进入本模块（无 research 参数）。
  2. 总分使用显式 allowlist（六个组件求和），禁止 sum(components.values())——
     diagnostics 中的任意数值（raw prob / ev_lower_bound / penalty /
     诊断字段）永不参与 score。
  3. base_score / base_stars 在本阶段一次性生成，下游（render）只读不改。
  4. 主流联赛无品牌 bonus——reliability 全部来自数据（validation 状态、
     样本量、校准、报价质量、新鲜度）。

评分组件（合计 100）：
  calibrated_probability_reliability  25   raw 概率仅是输入之一
  ev_robustness                       20   point EV + lower bound + 价格敏感度
  market_quality                      20   报价 tier/支持度/新鲜度/离散度
  model_stability                     15   背离/结算确定性/不确定性
  competition_reliability             10   validation 状态 + OOS 样本量
  edge_plausibility                   10   区间映射（大 edge 不再自动高分）
"""
import math
from datetime import datetime
from typing import Optional

# ── 组件 allowlist（唯一参与总分的键）──────────────────────
SCORE_COMPONENTS = (
    "calibrated_probability_reliability",
    "ev_robustness",
    "market_quality",
    "model_stability",
    "competition_reliability",
    "edge_plausibility",
)
TOTAL_WEIGHT = 100

# 三星硬门槛清单（全部通过才允许 ★★★）
THREE_STAR_GATES = (
    "decision_executable",       # decision=CANDIDATE 且 is_executable
    "competition_validated",     # competition validation 合格
    "model_validated",           # OOS 样本充分（n ≥ 100）
    "quote_fresh",               # 报价未过期
    "quote_not_isolated",        # 非孤立报价
    "quote_not_outlier",         # 非严重离群
    "bookmaker_support",         # 支持书商 ≥ 2
    "ev_lower_bound_positive",   # EV lower bound > 0
    "stability_ok",              # stability 合格（STABLE）
    "divergence_safe",           # 模型-市场分歧不处于极端危险区
    "data_fresh",                # 训练数据非明确 stale（comp != STALE）
)


def _safe_float(v, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _finite_abs(v) -> Optional[float]:
    """原始值 → |v|；None/NaN/inf/非数值 → None（保留非有限信号）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return abs(f) if math.isfinite(f) else None


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _selection_prob(decision: dict, contract_prob: Optional[dict]) -> Optional[float]:
    """合同自身赢盘概率（与 Stage 5 EV 同口径）。

    1x2：selection_prob = P(selection)（无 contract_prob 时回退 p_model）。
    AH/OU：contract_probability.selection_prob = full_win + 0.5×half_win；
    缺失（换线匹配失败/旧产物）→ None（fail-closed，不得用旧线概率）。
    """
    sp = None
    if contract_prob:
        v = contract_prob.get("selection_prob")
        sp = _safe_float(v, default=0.0) if v is not None else None
    if sp is None:
        if decision.get("market_type") == "1x2":
            p_sel = decision.get("p_model")
            sp = _safe_float(p_sel, default=0.0) if p_sel is not None else None
    if sp is None:
        return None
    return _clamp(sp, 0.0, 1.0)


def _stability_for(decision: dict, contract_prob: Optional[dict]) -> dict:
    """市场特定稳定性三态（迁移自 Stage 8 原实现，2026-08-17 架构重构）。

    {status, score(0/1), reasons}——UNKNOWN/UNSTABLE 不得拿正向奖励。
    """
    mt = decision.get("market_type")
    reasons: list[str] = []
    div_raw = decision.get("direction_divergence")
    if div_raw is None:
        return {"status": "UNKNOWN", "score": 0.0,
                "reasons": ["无背离诊断数据（旧产物）"]}
    div = bool(div_raw)
    cp = contract_prob or {}
    if mt == "1x2":
        if div:
            return {"status": "UNSTABLE", "score": 0.0,
                    "reasons": ["执行方向背离模型最高方向"]}
        return {"status": "STABLE", "score": 1.0,
                "reasons": ["与模型最高方向一致"]}
    sp = cp.get("selection_prob")
    if sp is None:
        return {"status": "UNKNOWN", "score": 0.0,
                "reasons": ["无合同结算分布数据"]}
    sp = _safe_float(sp, default=0.0)
    push = _safe_float(cp.get("push"))
    margin = abs(sp - 0.5)
    if div and mt == "ah":
        return {"status": "UNSTABLE", "score": 0.0,
                "reasons": ["执行方向背离模型最高方向"]}
    if push >= 0.25:
        return {"status": "UNSTABLE", "score": 0.0,
                "reasons": [f"走盘概率高（{push:.0%}）"]}
    if margin >= 0.15:
        return {"status": "STABLE", "score": 1.0,
                "reasons": [f"结算确定性充足（赢率余量 {margin:.0%}）"]}
    if margin >= 0.05:
        return {"status": "STABLE", "score": 0.5,
                "reasons": [f"结算确定性一般（赢率余量 {margin:.0%}）"]}
    return {"status": "UNSTABLE", "score": 0.0,
            "reasons": [f"方向无确定性（赢率余量 {margin:.0%}）"]}


def _uncertainty_penalty(comp_status: Optional[str], comp_n: int) -> float:
    """未验证/小样本赛事对 EV 下界的保守扣减（fail-closed 默认 0.05）。"""
    cvs = comp_status
    if cvs == "VALIDATED" and comp_n >= 500:
        return 0.0
    if cvs == "VALIDATED":
        return 0.02
    if cvs == "WEAK_VALIDATION":
        return 0.03
    if cvs == "INSUFFICIENT_SAMPLE":
        return 0.05
    return 0.05   # STALE / OUT_OF_DOMAIN / 缺失（保守）


def _component_calibrated_probability(sp: Optional[float], comp_status: Optional[str],
                                      comp_n: int) -> float:
    """Calibrated probability reliability（0-25）。

    raw 概率只是输入之一（最高 15/25）：sp 越远离 0.30 越有信息量。
    校准可信度（competition validation 状态）与样本量各贡献 5 分——
    小样本/未验证赛事即使 raw 概率高也拿不满。
    """
    if sp is None:
        return 0.0
    prob_score = _clamp((sp - 0.30) / 0.35, 0.0, 1.0) * 15.0
    cal_credit = {"VALIDATED": 5.0, "WEAK_VALIDATION": 3.0}.get(
        comp_status, 1.0)                       # INSUFFICIENT/STALE/OOD/None → 1
    sample_credit = 5.0 if comp_n >= 500 else (3.0 if comp_n >= 100 else 1.0)
    return round(prob_score + cal_credit + sample_credit, 2)


def _component_ev_robustness(ev_raw, ev_lower_bound: float, edge_raw) -> float:
    """EV robustness（0-20）：point EV（12）+ lower bound（5）+ 价格敏感度（3）。

    EV lower bound ≤ 0 → 下界信用仅 1 分（三星硬门槛另行拦截）。
    高分歧（edge 8-15）→ 价格敏感度下降；>15 → 仅 0.5。
    非有限输入（NaN/inf，数据异常）→ 0 分（fail-safe，不得拿正向信用）。
    """
    ev = _finite_abs(ev_raw)
    edge = _finite_abs(edge_raw)
    if ev is None or edge is None:
        return 0.0
    ev_score = _clamp((ev - 0.02) / 0.10, 0.0, 1.0) * 12.0
    lower_credit = 5.0 if ev_lower_bound > 0 else 1.0
    if edge < 8:
        sens = 3.0
    elif edge < 15:
        sens = 1.5
    else:
        sens = 0.5
    return round(ev_score + lower_credit + sens, 2)


def _component_market_quality(quote_quality: Optional[dict],
                              quote_timestamp: Optional[str],
                              now: Optional[datetime],
                              stale_minutes: int,
                              dispersion: Optional[float]) -> float:
    """Market quality（0-20）：tier（6）+ 支持书商（6）+ 新鲜度（4）+ 离散度（4）。

    outlier/isolated → 0 分（且三星硬门槛拦截）。
    """
    qq = quote_quality or {}
    if qq.get("outlier") or qq.get("isolated"):
        return 0.0
    tier = qq.get("tier")
    tier_score = {1: 6.0, 2: 5.0, 3: 3.0, 4: 1.0}.get(tier, 0.0)
    support = int(_safe_float(qq.get("support_n"), default=0))
    support_score = 6.0 if support >= 3 else (4.0 if support >= 2 else
                                              (2.0 if support >= 1 else 0.0))
    # 新鲜度（4）
    fresh = 4.0
    if quote_timestamp and now:
        try:
            age_min = (now - datetime.strptime(quote_timestamp[:19],
                                               "%Y-%m-%d %H:%M:%S")).total_seconds() / 60
            if age_min > stale_minutes:
                fresh = 0.0
            elif age_min > stale_minutes * 0.6:
                fresh = 2.0
        except ValueError:
            fresh = 0.0
    # 离散度（4）：pp 越小共识越强
    disp = _safe_float(dispersion, default=0.0)
    disp_score = 4.0 if disp < 2.0 else (2.5 if disp < 5.0 else 1.0)
    return round(tier_score + support_score + fresh + disp_score, 2)


def _component_model_stability(decision: dict, contract_prob: Optional[dict]) -> float:
    """Model stability（0-15）。不确定性已在此消化：UNKNOWN/UNSTABLE → 0，
    绝不因 uncertainty 增加而加分（Test 6 保证）。"""
    st = _stability_for(decision, contract_prob)
    if st["status"] != "STABLE":
        return 0.0
    return 15.0 if st["score"] >= 1.0 else 8.0


def _component_competition_reliability(comp_status: Optional[str], comp_n: int) -> float:
    """Competition reliability（0-10）：数据驱动（validation 状态 + OOS 样本），
    无任何品牌 bonus。"""
    status_credit = {"VALIDATED": 6.0, "WEAK_VALIDATION": 3.0,
                     "INSUFFICIENT_SAMPLE": 1.0}.get(comp_status, 0.0)
    n_credit = 4.0 if comp_n >= 500 else (2.0 if comp_n >= 100 else 0.0)
    return round(status_credit + n_credit, 2)


def _component_edge_plausibility(edge_raw) -> float:
    """Edge plausibility（0-10）：区间映射——大 edge 不再自动高分。

    0~2pp 弱(2) / 2~5 正常(6) / 5~8 强(9) / 8~10 谨慎(7) /
    10~15 扣分(4) / >15 强烈冲突(0)。非有限输入 → 0（fail-safe）。
    """
    e = _finite_abs(edge_raw)
    if e is None:
        return 0.0
    if e >= 15:
        return 0.0
    if e >= 10:
        return 4.0
    if e >= 8:
        return 7.0
    if e >= 5:
        return 9.0
    if e >= 2:
        return 6.0
    return 2.0


def three_star_hard_gates(decision: dict, comp_status: Optional[str], comp_n: int,
                          quote_quality: Optional[dict],
                          quote_timestamp: Optional[str],
                          now: Optional[datetime], stale_minutes: int,
                          ev_lower_bound: float, stability: dict,
                          edge_pp: float) -> dict:
    """三星硬门槛（全部通过才允许 ★★★）。返回 {gate: {passed, detail}}。"""
    qq = quote_quality or {}
    gates = {
        "decision_executable": {
            "passed": decision.get("is_executable") is True
                      and decision.get("decision") == "CANDIDATE",
            "detail": f"is_executable={decision.get('is_executable')}"},
        "competition_validated": {
            "passed": comp_status == "VALIDATED",
            "detail": f"competition_validation_status={comp_status}"},
        "model_validated": {
            "passed": (comp_n or 0) >= 100,
            "detail": f"competition_validation_n={comp_n}"},
        "quote_fresh": {
            "passed": True,
            "detail": f"quote_timestamp={quote_timestamp}"},
        "quote_not_isolated": {
            "passed": not qq.get("isolated"),
            "detail": f"isolated={qq.get('isolated')}"},
        "quote_not_outlier": {
            "passed": not qq.get("outlier"),
            "detail": f"outlier={qq.get('outlier')}"},
        "bookmaker_support": {
            "passed": int(_safe_float(qq.get("support_n"), default=0)) >= 2,
            "detail": f"support_n={qq.get('support_n')}"},
        "ev_lower_bound_positive": {
            "passed": ev_lower_bound > 0,
            "detail": f"ev_lower_bound={round(ev_lower_bound, 4)}"},
        "stability_ok": {
            "passed": stability["status"] == "STABLE",
            "detail": f"stability={stability['status']}"},
        "divergence_safe": {
            "passed": (lambda e: e is not None and e <= 15.0)(
                _finite_abs(edge_pp)),
            "detail": f"edge_pp={edge_pp}"},
        "data_fresh": {
            "passed": comp_status != "STALE",
            "detail": f"competition_validation_status={comp_status}"},
    }
    # quote_fresh 补充真实判定
    if gates["quote_fresh"]["passed"] and quote_timestamp and now:
        try:
            age_min = (now - datetime.strptime(quote_timestamp[:19],
                                               "%Y-%m-%d %H:%M:%S")).total_seconds() / 60
            gates["quote_fresh"]["passed"] = age_min <= stale_minutes
            gates["quote_fresh"]["detail"] = f"age_min={age_min:.0f} <= {stale_minutes}"
        except ValueError:
            gates["quote_fresh"]["passed"] = False
            gates["quote_fresh"]["detail"] = "quote_timestamp 解析失败"
    return gates


def compute_ranking(decision: dict, ana: Optional[dict], cfg: dict,
                    contract_prob: Optional[dict] = None,
                    quote_quality: Optional[dict] = None,
                    now: Optional[datetime] = None) -> dict:
    """Stage 7B 量化评分（无 research 输入）。

    输入：decision 记录（Stage 7A 产物）+ analysis + 配置 + 合同概率/报价质量
    （来自 Stage 5 value 记录，单一事实来源）。返回 ranking 记录。
    """
    now = now or datetime.now()
    stale_minutes = int(cfg.get("stale_quote_minutes", 60))
    ev_raw = decision.get("ev")
    edge_raw = decision.get("edge_pp")
    ev = _safe_float(ev_raw)
    edge_pp = _safe_float(edge_raw)
    comp_status = decision.get("competition_validation_status")
    comp_n = int(_safe_float(decision.get("competition_validation_n"), default=0))
    # quote_quality 优先取 value 记录（Stage 5 单一来源），回退 decision 自身
    quote_quality = quote_quality or decision.get("quote_quality")

    # diagnostics（永不参与 score）
    sp = _selection_prob(decision, contract_prob)
    unc_penalty = _uncertainty_penalty(comp_status, comp_n)
    ev_lower_bound = round(max(0.0, ev - unc_penalty), 4)
    stability = _stability_for(decision, contract_prob)
    ana_market = (ana or {}).get("market") or {}
    dispersion = (ana_market.get("current_market") or {}).get("dispersion")
    quote_snap = decision.get("quote_snapshot") or {}
    quote_ts = quote_snap.get("timestamp")

    # score_components（显式 allowlist）
    components = {
        "calibrated_probability_reliability":
            _component_calibrated_probability(sp, comp_status, comp_n),
        "ev_robustness":
            _component_ev_robustness(ev_raw, ev_lower_bound, edge_raw),
        "market_quality":
            _component_market_quality(quote_quality, quote_ts, now,
                                      stale_minutes, dispersion),
        "model_stability":
            _component_model_stability(decision, contract_prob),
        "competition_reliability":
            _component_competition_reliability(comp_status, comp_n),
        "edge_plausibility":
            _component_edge_plausibility(edge_raw),
    }
    # 唯一总分公式：显式 allowlist 求和（禁止 sum(components.values())）
    base_score = round(sum(components[k] for k in SCORE_COMPONENTS), 1)
    base_score = round(_clamp(base_score, 0.0, 100.0), 1)

    # 三星硬门槛
    gates = three_star_hard_gates(decision, comp_status, comp_n, quote_quality,
                                  quote_ts, now, stale_minutes, ev_lower_bound,
                                  stability, edge_raw)
    all_gates_pass = all(g["passed"] for g in gates.values())

    # base_stars：分数映射 + 硬门槛截断（三星失败 → 最高二星）
    stars_by_score = 3 if base_score >= 75 else (2 if base_score >= 60 else
                                                 (1 if base_score >= 45 else 0))
    base_stars = stars_by_score if (stars_by_score < 3 or all_gates_pass) \
        else 2

    diagnostics = {
        "selection_prob": round(sp, 4) if sp is not None else None,
        "ev": round(ev, 4),
        "edge_pp": round(edge_pp, 4),
        "ev_lower_bound": ev_lower_bound,
        "uncertainty_penalty": unc_penalty,
        "competition_validation_status": comp_status,
        "competition_validation_n": comp_n,
        "stability": stability,
        "quote_quality": quote_quality or {},
        "market_dispersion_pp": dispersion,
        "hard_gates_all_pass": all_gates_pass,
    }
    decision_reason = list(decision.get("reasons") or [])
    if not all_gates_pass:
        decision_reason.append(
            "三星硬门槛未全通过：" + ",".join(
                g for g, v in gates.items() if not v["passed"]))

    return {
        "match_id": decision.get("match_id"),
        "market_type": decision.get("market_type"),
        "selection": decision.get("selection"),
        "line": decision.get("line"),
        "decision": decision.get("decision"),
        "is_executable": decision.get("is_executable") is True,
        "run_id": decision.get("run_id"),
        "base_score": base_score,
        "base_stars": base_stars,
        "score_components": components,
        "diagnostics": diagnostics,
        "hard_gates": gates,
        "decision_reason": decision_reason,
    }
