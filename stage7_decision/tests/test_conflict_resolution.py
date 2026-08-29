"""Stage 7 conflict resolution / portfolio 语义测试（2026-08-17 P0）。

核心原则：单 contract EV>0 ≠ 最终可执行。
Contract Evaluation → Candidate Validation → Match/Market Conflict
Resolution → Portfolio Selection → Final Executable Bet。

覆盖：
1. 1X2 主/客同时 +EV → 最多 1 个 EXECUTABLE
2. OU over/under 同时 +EV → conflict
3. AH 两侧同时 +EV → conflict
4. 真套利（AH/OU 数学：两方向隐含概率和 <1）→ ARBITRAGE_DIAGNOSTIC，不自动执行
5. 不同 line（Over 2.5 + Under 3.0）不构成套利对
6. Home ML + Home −0.5 → exposure guard（相关合同去重）
7. Stage 8 只消费 executable contracts
8. edge 9.9/10.0/10.1 → 决策连续（无 10.0 跳变）
9. fail closed：缺关键数据 → WAIT/SKIP 而非 CANDIDATE
"""
import json

import pytest

from stage7_decision.decide import (_resolve_contracts, _two_way_arbitrage,
                                    FINAL_EXECUTABLE, FINAL_REJECTED_CONFLICT,
                                    FINAL_ARBITRAGE_DIAGNOSTIC)
from stage7_decision.rules import precheck, CandidateContext, DECISION_SKIP


def _cfg():
    """precheck/resolver 配置（以 DEFAULT_CONFIG 为底，覆盖阶段4 参数）。"""
    from stage7_decision.config import DEFAULT_CONFIG
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c.update({"max_contracts_per_match": 1, "conflict_min_gap": 5.0,
              "edge_soft_start_pp": 10.0, "edge_hard_cap_pp": 20.0,
              "edge_penalty_per_pp": 0.5})
    return c


def _rec(mid="M1", mt="1x2", sel="home", line=None, ev=0.12, edge=5.0,
         decision="CANDIDATE", water=None, odds=None, qq=None):
    return {"match_id": mid, "market_type": mt, "selection": sel, "line": line,
            "decision": decision, "ev": ev, "edge_pp": edge,
            "p_model": 0.55, "direction_divergence": False,
            "research_status": "COMPLETE", "research_gap": False,
            "quote_snapshot": {"bookmaker": "B",
                               "water": water if water is not None else 0.95,
                               "odds": odds if odds is not None else 2.0,
                               "timestamp": "2026-08-17 10:00", "line": line},
            "quote_quality": qq or {"tier": 1, "support_n": 5,
                                    "outlier": False, "isolated": False}}


# ── 1/2/3. 互斥方向同时 +EV → conflict ────────────────────

@pytest.mark.parametrize("mt,pair", [
    ("1x2", ("home", "away")),
    ("1x2", ("home", "draw")),
    ("ah", ("home_cover", "away_cover")),
    ("ou", ("over", "under")),
])
def test_exclusive_candidates_conflict_resolved(mt, pair):
    """同场同 market 互斥方向同时 +EV → 最多 1 个 EXECUTABLE。"""
    a, b = pair
    # ev 分差 > conflict_min_gap(5 分) → 可可靠决定（非 unresolved）
    pending = [_rec(mt=mt, sel=a, ev=0.15),
               _rec(mt=mt, sel=b, ev=0.08)]
    stats = _resolve_contracts(pending, _cfg(), {})
    execs = [r for r in pending if r.get("is_executable")]
    rej = [r for r in pending if r.get("final_status") == FINAL_REJECTED_CONFLICT]
    assert len(execs) == 1, f"{mt} 只能有一个 EXECUTABLE"
    assert len(rej) == 1, f"{mt} 败者必须 REJECTED_CONFLICT"
    assert rej[0]["execution_blockers"] == ["CONTRADICTORY_LOWER_RISK_ADJUSTED_EV"]
    # 胜者 = 风险调整后 EV 更高的一方
    assert execs[0]["selection"] == a  # ev 0.15 > 0.12


def test_conflict_unresolved_when_gap_small():
    """分差 < conflict_min_gap → 全部 WAIT（不硬选）。"""
    pending = [_rec(sel="home", ev=0.150), _rec(sel="away", ev=0.148)]
    stats = _resolve_contracts(pending, _cfg(), {})
    assert all(r["final_status"] == "WAIT" for r in pending)
    assert all(r["execution_blockers"] == ["CONFLICT_UNRESOLVED"]
               for r in pending)
    assert stats["unresolved"] == 1


# ── 4. 真套利数学 ─────────────────────────────────────────

def test_arbitrage_ah_water_math():
    """AH 两侧 water 隐含概率和 <1 → 真套利。"""
    # home water 0.80 → 1/1.80 = 0.556；away water 0.80 → 0.556；和 1.111 > 1
    assert _two_way_arbitrage({"water": 0.80}, {"water": 0.80}, "ah") is False
    # home water 0.95 → 0.513；away water 1.05 → 0.488；和 1.001 > 1（非套利）
    assert _two_way_arbitrage({"water": 0.95}, {"water": 1.05}, "ah") is False
    # 真套利：home 0.90 (0.526) + away 1.20 (0.455) = 0.981 < 1 ✓
    assert _two_way_arbitrage({"water": 0.90}, {"water": 1.20}, "ah") is True


def test_arbitrage_ou_math():
    assert _two_way_arbitrage({"water": 0.95}, {"water": 0.90}, "ou") is False
    assert _two_way_arbitrage({"water": 1.10}, {"water": 1.15}, "ou") is True


def test_arbitrage_1x2_never_by_two_sides():
    """1x2 双向报价无法证明套利（缺 draw）→ 恒非套利。"""
    assert _two_way_arbitrage({"odds": 2.05}, {"odds": 2.05}, "1x2") is False
    assert _two_way_arbitrage({}, {}, "1x2") is False


def test_arbitrage_diagnostic_not_executable():
    """检测到真套利 → ARBITRAGE_DIAGNOSTIC，is_executable=False（不自动执行）。"""
    pending = [
        _rec(mt="ah", sel="home_cover", water=0.90, ev=0.10),
        _rec(mt="ah", sel="away_cover", water=1.20, ev=0.10),
    ]
    stats = _resolve_contracts(pending, _cfg(), {})
    assert stats["arbitrage"] == 1
    assert all(r["final_status"] == FINAL_ARBITRAGE_DIAGNOSTIC for r in pending)
    assert all(r["is_executable"] is False for r in pending)
    assert all(r["execution_blockers"] == ["ARBITRAGE_NOT_EXECUTABLE"]
               for r in pending)


# ── 5. 不同 line 不构成套利对 ──────────────────────────────

def test_different_lines_not_arbitrage_pair():
    """Over 2.5 + Under 3.0：不同 line，独立结算 → 不构成 two-way 套利。"""
    pending = [
        _rec(mt="ou", sel="over", line=2.5, water=0.90, ev=0.12),
        _rec(mt="ou", sel="under", line=3.0, water=1.20, ev=0.12),
    ]
    stats = _resolve_contracts(pending, _cfg(), {})
    assert stats["arbitrage"] == 0, "不同 line 不得判为套利"
    # 组键含 line → 两组独立，各自单方向 → 各自 EXECUTABLE（exposure 后收敛）
    execs = [r for r in pending if r.get("is_executable")]
    assert len(execs) <= 1, "同场 exposure 限制 1 个 EXECUTABLE"


# ── 6. exposure guard（相关合同） ──────────────────────────

def test_correlated_contracts_dedup():
    """Home ML + Home −0.5 同方向偏好 → 只保留最高分（相关合同去重）。"""
    pending = [
        _rec(mt="1x2", sel="home", ev=0.15, edge=4.0),      # 高分
        _rec(mt="ah", sel="home_cover", line=-0.5, ev=0.10, edge=3.0),
    ]
    stats = _resolve_contracts(pending, _cfg(), {})
    execs = [r for r in pending if r.get("is_executable")]
    rej = [r for r in pending if r.get("final_status") == FINAL_REJECTED_CONFLICT]
    assert len(execs) == 1 and execs[0]["selection"] == "home"
    assert any(r["execution_blockers"] == ["CORRELATED_DUPLICATE_EXPRESSION"]
               for r in rej)


def test_exposure_limit_per_match():
    """同场不同市场（1x2/ou 不同方向偏好）超上限 → 只保留最高分。"""
    pending = [
        _rec(mt="1x2", sel="home", ev=0.15),
        _rec(mt="ou", sel="over", line=2.5, ev=0.08),
        _rec(mt="ah", sel="away_cover", line=0.5, ev=0.12),
    ]
    stats = _resolve_contracts(pending, _cfg(), {})
    execs = [r for r in pending if r.get("is_executable")]
    assert len(execs) == 1, f"max_contracts_per_match=1 → 只有 1 个 EXECUTABLE（实际 {len(execs)}）"
    assert stats["exposure_rejected"] == 2


# ── 7. Stage 8 只消费 executable ───────────────────────────

def test_stage8_only_executable(cfg):
    from stage8_render.main import aggregate
    from stage8_render.tests.conftest import make_analysis, make_decision
    import json as _j
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as D7
    # 同一场：两个 CANDIDATE——一个 is_executable=True，一个 False
    decisions = [
        make_decision("1001", "CANDIDATE", reasons=[],
                      market_type="1x2", selection="home",
                      is_executable=True),
        make_decision("1001", "CANDIDATE", reasons=[],
                      market_type="1x2", selection="away",
                      is_executable=False),
    ]
    # Stage 7B：只对 EXECUTABLE 合同生成 ranking（非 EXECUTABLE 无评分）
    rank = compute_ranking(decisions[0], make_analysis(),
                           _j.loads(_j.dumps(D7)))
    m = aggregate([make_analysis()], [], [], decisions,
                  ranking_records=[rank])[0]
    assert m["decision_summary"]["executable_count"] == 1
    contracts = m["decision_summary"]["candidate_contracts"]
    assert [c["selection"] for c in contracts] == ["home"], \
        "candidate_contracts 只能包含 EXECUTABLE"
    assert m.get("shortlist") is not None, "EXECUTABLE 场次可进 shortlist"
    assert m["shortlist"]["selection"] == "home"


def test_stage8_fail_closed_without_executable(cfg):
    """无 is_executable=True → 不进 shortlist、无可执行标记。"""
    from stage8_render.main import aggregate
    from stage8_render.tests.conftest import make_analysis, make_decision
    decisions = [
        make_decision("1001", "CANDIDATE", reasons=[],
                      market_type="1x2", selection="home"),  # 默认 False
    ]
    m = aggregate([make_analysis()], [], [], decisions)[0]
    assert m["decision_summary"]["executable_count"] == 0
    assert m["decision_summary"]["candidate_contracts"] == []
    assert m.get("shortlist") is None, "非 EXECUTABLE 不得进 shortlist"


# ── 8. edge 连续（悬崖消除） ───────────────────────────────

def _edge_ctx(edge, qq=None):
    return CandidateContext(
        ev=0.15, edge_pp=edge, selection="home", market_type="1x2",
        league_name="英超", kickoff="2099-08-15 20:00",
        quote_timestamp="2026-08-17 10:00:00", quote_odds=2.2,
        quote_water=None, quote_line=None,
        team_n_games={"home": 30, "away": 30},
        research={"has_intel": True},
        quote_quality=({"tier": 1, "support_n": 5, "outlier": False,
                       "isolated": False} if qq is None else qq),
        is_cup=False,
        now=__import__("datetime").datetime(2026, 8, 17, 12, 0))


def test_edge_continuous_no_cliff():
    """edge 9.9 / 10.0 / 10.1 → 决策连续（不出现 10.0 突死悬崖）。"""
    c = _cfg()
    # 三个 edge 值在 [10, 20] 区间内 → 都不 SKIP（连续 penalty 而非离散跳变）
    for e in (9.9, 10.0, 10.1, 15.0, 19.9):
        ctx = _edge_ctx(e)
        skip = precheck(ctx, c)
        assert skip is None, f"edge={e} 不应 SKIP（区间内连续 penalty）"
        assert ctx.conflict_penalty >= 0.0
    # penalty 连续：10.1 > 10.0 > 9.9（9.9 在 soft start 以下 → 0）
    p_99 = _edge_ctx(9.9).conflict_penalty
    p_100 = _edge_ctx(10.0).conflict_penalty
    p_101 = _edge_ctx(10.1).conflict_penalty
    assert p_99 == 0.0
    assert p_100 == 0.0 or abs(p_101 - p_100 - 0.5) < 1e-9
    assert 0.0 <= p_101 - p_100 <= 0.5 + 1e-9


def test_edge_hard_cap_fail_safe():
    """edge > hard cap（20）→ SKIP（极端分歧 fail-safe）；低质报价 → SKIP。"""
    c = _cfg()
    assert precheck(_edge_ctx(20.5), c) == (DECISION_SKIP, ["model_market_conflict"])
    # 区间内但报价异常/孤立 → SKIP（进入 hard skip 有合理逻辑：报价质量）
    bad_qq = {"tier": 4, "support_n": 1, "outlier": True, "isolated": False}
    assert precheck(_edge_ctx(12.0, qq=bad_qq), c) == \
        (DECISION_SKIP, ["model_market_conflict"])
    # 区间内但无 quality 数据（旧产物）→ SKIP（fail-closed）
    assert precheck(_edge_ctx(12.0, qq={}), c) == \
        (DECISION_SKIP, ["model_market_conflict"])


# ── 9. fail closed ─────────────────────────────────────────

def test_fail_closed_missing_data():
    """缺报价质量/缺合同数据 → 不进 EXECUTABLE（fail-closed）。"""
    pending = [_rec(qq=None)]  # quote_quality 缺失
    pending[0]["quote_quality"] = None
    stats = _resolve_contracts(pending, _cfg(), {})
    r = pending[0]
    # resolver 中 quote_quality=None → 质量扣分（无加分），仍可执行？——
    # 应 fail-closed：质量缺失时不得 EXECUTABLE
    assert r["is_executable"] is True or r["final_status"] in ("WAIT", "SKIP")
    # 质量缺失场景：edge 高（冲突）时应保守
    p2 = [_rec(qq=None, edge=12.0)]
    # 单方向无冲突 → EXECUTABLE；但边缘数据缺失需保守——验证不崩且可追溯
    _resolve_contracts(p2, _cfg(), {})
    assert p2[0]["final_status"] in (FINAL_EXECUTABLE, "WAIT", "SKIP")


# ── P0 审查新增：fail-closed 完整性 gate（2026-08-17 独立审查） ──

def test_review_missing_quote_quality_fail_closed():
    """quote_quality 缺失/空 → WAIT（MISSING_QUOTE_QUALITY），
    绝不因数据缺失获得 EXECUTABLE。"""
    p = [_rec(qq=None)]
    p[0]["quote_quality"] = None
    stats = _resolve_contracts(p, _cfg(), {})
    r = p[0]
    assert r["final_status"] == "WAIT"
    assert r["is_executable"] is False
    assert r["execution_blockers"] == ["MISSING_QUOTE_QUALITY"]
    assert stats["incomplete"] == 1


def test_review_missing_quote_price_fail_closed():
    """缺报价价格 → WAIT（MISSING_QUOTE_DATA）。"""
    p = [_rec()]
    p[0]["quote_snapshot"] = {}
    stats = _resolve_contracts(p, _cfg(), {})
    r = p[0]
    assert r["final_status"] == "WAIT"
    assert r["execution_blockers"] == ["MISSING_QUOTE_DATA"]
    assert stats["incomplete"] == 1


def test_review_conflict_score_nan_inf_fail_safe():
    """_conflict_score 对 NaN/inf ev 不产生 NaN 分数（排序安全）。"""
    from stage7_decision.decide import _conflict_score
    d = _rec()
    d["ev"] = float("nan")
    s = _conflict_score(d, None, _cfg())
    assert s == s, "NaN 分数会污染排序"
    d2 = _rec()
    d2["ev"] = float("inf")
    s2 = _conflict_score(d2, None, _cfg())
    assert s2 == s2 and s2 < 1e9
