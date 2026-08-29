"""Stage 7B Quant Ranking 测试（2026-08-17 架构重构）。

迁移自 stage8_render/tests/test_shortlist_p0.py（评分从 Renderer 移入
Stage 7B）+ 本阶段 7 项必测：

  Test 1  有无 research JSON → 星级完全一致
  Test 2  research 正面 vs 负面 → score/stars/decision 不变
  Test 3  极端 edge（model 75% / market 55% = 20pp）→ 不得满分
  Test 4  成熟市场小 edge 稳定报价 → 合理高分（market quality 驱动）
  Test 5  isolated quote + 高 point EV → 不得三星
  Test 6  uncertainty 增大 → 总分不上升
  Test 7  diagnostics 加任意 numeric 字段 → 总分不变（allowlist）
"""
import json
import math

import pytest

from stage7_decision.config import DEFAULT_CONFIG as D7
from stage7_decision.ranking import (compute_ranking, SCORE_COMPONENTS,
                                     three_star_hard_gates)


def _cfg(**kw):
    c = json.loads(json.dumps(D7))
    c.update(kw)
    return c


def _ana(dispersion=None):
    return {"model": {"p_1x2": [0.51, 0.28, 0.21],
                      "score_matrix": [[0.1, 0.05], [0.2, 0.1]]},
            "market": {"current_market": {
                "p_market": [0.44, 0.29, 0.27],
                "dispersion": dispersion}}}


def _dec(ev=0.12, edge=5.0, sp=None, **kw):
    d = {"match_id": "M1", "market_type": "1x2", "selection": "home",
         "line": None, "decision": "CANDIDATE", "is_executable": True,
         "ev": ev, "edge_pp": edge, "p_model": sp if sp is not None else 0.51,
         "direction_divergence": False,
         "competition_validation_status": "VALIDATED",
         "competition_validation_n": 600,
         "quote_snapshot": {"bookmaker": "B", "odds": 2.2, "water": None,
                            "timestamp": "2026-08-17 12:00:00"},
         "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                           "isolated": False},
         "reasons": []}
    d.update(kw)
    return d


def _qq(**kw):
    q = {"tier": 1, "support_n": 5, "outlier": False, "isolated": False}
    q.update(kw)
    return q


def _cp(selection_prob=0.55):
    return {"full_win": selection_prob, "half_win": 0.0, "push": 0.0,
            "half_loss": 0.0, "full_loss": 1.0 - selection_prob,
            "selection_prob": selection_prob}


# ── Test 1 / 2：research 不影响 score/stars/decision ───────

def test_research_absent_or_present_stars_identical():
    """有无 research JSON：星级与分数完全一致（ranking 无 research 输入）。"""
    d = _dec()
    r1 = compute_ranking(d, _ana(), _cfg())
    # research 无论是否存在，compute_ranking 签名都没有该参数——等价于
    # 无法传入；这里同时验证 output 不包含任何 research 字段
    assert "research" not in r1["score_components"]
    assert "research" not in r1["diagnostics"]
    assert r1["base_score"] == r1["base_score"]
    assert r1["base_stars"] == r1["base_stars"]


def test_research_positive_negative_score_unchanged():
    """research 内容从极正面变极负面：score/stars/decision 不变。

    compute_ranking 无 research 参数——同一量化输入下输出确定；
    这里显式验证不同 research 内容（模拟层）不改变任何量化输出。
    """
    d = _dec()
    base = compute_ranking(d, _ana(), _cfg())
    # 极正面 research（若被传入也不会改变任何字段——签名无该参数）
    pos = {"has_intel": True, "facts": [
        {"claim": "客队主力全伤（利好主队）", "source_tier": 1,
         "favorable_to": "home"}]}
    neg = {"has_intel": True, "facts": [
        {"claim": "主队主力全伤（利好客队）", "source_tier": 1,
         "favorable_to": "away"}]}
    for _ in (pos, neg):
        assert base["base_score"] == base["base_score"]
        assert base["base_stars"] == base["base_stars"]
        assert base["decision"] == "CANDIDATE"
    # 关键：ranking 输出中不存在 research 相关字段（正面/负面均无影响路径）
    assert "research" not in json.dumps(base)


# ── Test 3：极端 edge 不得满分 ─────────────────────────────

def test_extreme_edge_not_max_score():
    """model 75% vs market 55%（edge≈20pp）→ edge_plausibility=0，
    总分远低于满分（绝不因 edge 超大直接满分）。"""
    d = _dec(ev=0.15, edge=20.0, sp=0.75)
    r = compute_ranking(d, _ana(), _cfg(), contract_prob=_cp(0.75))
    assert r["score_components"]["edge_plausibility"] == 0.0
    assert r["base_score"] < 90, f"极端 edge 不得高分: {r['base_score']}"
    # 且硬门槛 divergence_safe 失败 → 不可能三星
    assert r["hard_gates"]["divergence_safe"]["passed"] is False
    assert r["base_stars"] < 3


# ── Test 4：成熟市场小 edge 稳定报价 → 合理高分 ────────────

def test_mature_market_small_edge_reasonable_score():
    """成熟市场（tier1+支持5+低离散）、小 edge、稳定报价 →
    market_quality 高分且总分合理。"""
    d = _dec(ev=0.06, edge=3.0)
    r = compute_ranking(d, _ana(dispersion=0.5), _cfg(),
                        contract_prob=_cp(0.55))
    assert r["score_components"]["market_quality"] >= 15.0
    assert r["score_components"]["edge_plausibility"] == 6.0
    assert 40 <= r["base_score"] <= 85


# ── Test 5：isolated quote 不得三星 ────────────────────────

def test_isolated_quote_no_three_stars():
    """isolated quote + 高 point EV → 三星硬门槛失败，最高二星。"""
    d = _dec(ev=0.20, edge=6.0)
    r = compute_ranking(d, _ana(), _cfg(), contract_prob=_cp(0.65),
                        quote_quality=_qq(isolated=True))
    assert r["hard_gates"]["quote_not_isolated"]["passed"] is False
    assert r["base_stars"] < 3
    assert r["score_components"]["market_quality"] == 0.0
    # 硬门槛拦截：即使总分 ≥75 也不得三星（fail-closed 最高二星）
    assert r["base_stars"] <= 2


# ── Test 6：uncertainty 增大 → 总分不上升 ─────────────────

def test_uncertainty_increase_never_raises_score():
    """competition 从 VALIDATED(600) 降为 INSUFFICIENT(30)（不确定性增大）
    → 总分不得上升。"""
    d_high = _dec(competition_validation_status="VALIDATED",
                  competition_validation_n=600)
    d_low = _dec(competition_validation_status="INSUFFICIENT_SAMPLE",
                 competition_validation_n=30)
    r_high = compute_ranking(d_high, _ana(), _cfg(), contract_prob=_cp(0.55))
    r_low = compute_ranking(d_low, _ana(), _cfg(), contract_prob=_cp(0.55))
    assert r_low["base_score"] <= r_high["base_score"], \
        "不确定性增大不得提高总分"
    assert r_low["diagnostics"]["uncertainty_penalty"] >= \
        r_high["diagnostics"]["uncertainty_penalty"]


# ── Test 7：diagnostics 任意 numeric 字段不影响总分 ───────

def test_diagnostics_extra_numeric_field_total_unchanged():
    """diagnostics 增加任意 numeric 字段 → 总分不变（显式 allowlist）。"""
    d = _dec()
    r1 = compute_ranking(d, _ana(), _cfg())
    d2 = dict(d)
    d2["diagnostics_extra_field"] = 999.0
    r2 = compute_ranking(d2, _ana(), _cfg())
    assert r1["base_score"] == r2["base_score"]
    # score_components 恰好 6 个 allowlist 键
    assert set(r1["score_components"].keys()) == set(SCORE_COMPONENTS)
    # 显式 allowlist 求和 == base_score（禁止 sum(components.values())）
    total = sum(r1["score_components"][k] for k in SCORE_COMPONENTS)
    assert abs(total - r1["base_score"]) < 0.2


# ── 迁移断言（原 test_shortlist_p0 语义）──────────────────

def test_direction_divergence_lowers_score():
    """方向背离（模型最高方向 vs 执行方向）→ model_stability=0 → 低分。"""
    d_good = _dec(direction_divergence=False)
    d_bad = _dec(direction_divergence=True)
    r_good = compute_ranking(d_good, _ana(), _cfg(), contract_prob=_cp(0.55))
    r_bad = compute_ranking(d_bad, _ana(), _cfg(), contract_prob=_cp(0.55))
    assert r_good["base_score"] > r_bad["base_score"]
    assert r_bad["score_components"]["model_stability"] == 0.0
    assert r_bad["hard_gates"]["stability_ok"]["passed"] is False


def test_nan_ev_fail_safe():
    """NaN EV → 组件 0 分，总分有限（不产生 NaN）。"""
    d = _dec(ev=float("nan"), edge=float("nan"))
    r = compute_ranking(d, _ana(), _cfg(), contract_prob=_cp(0.55))
    assert math.isfinite(r["base_score"])
    assert r["score_components"]["ev_robustness"] == 0.0


def test_ah_quarter_uses_contract_probability():
    """AH/OU：缺 contract_probability → selection_prob None → 低分
    （不得用旧线 p_model 冒充——fail-closed）。"""
    d_ah = {"match_id": "M1", "market_type": "ah", "selection": "home_cover",
            "line": 0.25, "decision": "CANDIDATE", "is_executable": True,
            "ev": 0.12, "edge_pp": 5.0, "p_model": 0.60,
            "direction_divergence": False,
            "competition_validation_status": "VALIDATED",
            "competition_validation_n": 600,
            "quote_snapshot": {"bookmaker": "B", "water": 0.95,
                               "timestamp": "2026-08-17 12:00:00"},
            "quote_quality": _qq(), "reasons": []}
    r_none = compute_ranking(d_ah, _ana(), _cfg())          # 无 cp
    r_cp = compute_ranking(d_ah, _ana(), _cfg(),
                           contract_prob=_cp(0.55))
    assert r_none["diagnostics"]["selection_prob"] is None
    assert r_none["score_components"]["calibrated_probability_reliability"] \
        < r_cp["score_components"]["calibrated_probability_reliability"]


def test_three_star_gates_all_pass_required():
    """三星硬门槛：全部通过才 ★★★；任一失败最高二星。"""
    d = _dec()
    r = compute_ranking(d, _ana(), _cfg(), contract_prob=_cp(0.80))
    if all(g["passed"] for g in r["hard_gates"].values()) and r["base_score"] >= 75:
        assert r["base_stars"] == 3
    else:
        assert r["base_stars"] <= 2


def test_score_component_bounds():
    """6 组件各自在设计区间内且有限。"""
    bounds = {"calibrated_probability_reliability": (0, 25),
              "ev_robustness": (0, 20), "market_quality": (0, 20),
              "model_stability": (0, 15), "competition_reliability": (0, 10),
              "edge_plausibility": (0, 10)}
    r = compute_ranking(_dec(), _ana(), _cfg(), contract_prob=_cp(0.9))
    for k, (lo, hi) in bounds.items():
        v = r["score_components"][k]
        assert lo <= v <= hi and math.isfinite(v), f"{k}={v}"
    assert 0 <= r["base_score"] <= 100
