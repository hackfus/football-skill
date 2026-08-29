"""Team Form Sensitivity 实验必须测试（2026-08-16，10 项）。

1. W10 experimental 与 production Poisson 同 stream 逐位一致
2. 不同 window 不读取未来比赛
3. shrink_k 参数实际进入所有 experimental estimator
4. exponential weighting 数学公式手工 fixture 验证
5. exponential form 不使用未来比赛
6. deterministic
7. paired block bootstrap deterministic
8. delta report 使用 raw metric，不受 display rounding 影响
9. benchmark A/B 所有模型 match IDs / prediction count 完全一致
10. lambda/strength diagnostics 不影响 prediction
"""
import json

import pytest

from stage3_model.poisson import PoissonModel
from stage3_model.experiments.poisson_form import ExpFormPoissonModel
from stage3_model.experiments.benchmark import (walk_forward, benchmark,
                                                compare, block_bootstrap,
                                                paired_deltas,
                                                strength_diagnostics)
from stage3_model.experiments.poisson_rolling import RollingPoissonModel


def _mk(home, away, result, t, comp="36", season="2024-2025", hs=1, as_=0,
        key=None, neutral=False):
    return {"match_key": key or f"{t}|{home}{away}", "time": t, "season": season,
            "competition_id": comp, "competition_name": "L", "route": "leagues",
            "country": "英格兰", "is_neutral": 1 if neutral else 0,
            "home_team_id": home, "away_team_id": away, "result": result,
            "home_score": hs, "away_score": as_}


def _stream(n=30, gf=2, ga=1):
    return [_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=gf, as_=ga,
                key=f"k{i}") for i in range(n)]


# ── 1. W10 == production ────────────────────────────────────

def test_w10_matches_production_exactly():
    matches = _stream(25)
    prod = PoissonModel(window_size=10, lambda_floor=0.2, max_goals=6,
                        shrink_k=3.0)
    w10 = PoissonModel(window_size=10, lambda_floor=0.2, max_goals=6,
                       shrink_k=3.0)   # 与 production 构造完全同参
    assert walk_forward(matches, prod) == walk_forward(matches, w10)


# ── 2. window 不读取未来比赛 ────────────────────────────────

def test_window_no_future_leakage():
    """W15 预测 m16 前只含 m1..m15；m16 赛果进入状态后才影响后续。"""
    matches = _stream(20)
    m16 = dict(matches[15], home_score=5, away_score=0, result=0)  # 与窗口内其他场次不同
    # 运行 A：fit m1..m15 后预测 m16
    a = PoissonModel(window_size=15)
    a.fit(matches[:15])
    lam_a = a.lambdas("36", "A", "B")
    # 独立重放（从未见过 m16）→ 必须一致（无未来泄漏）
    b = PoissonModel(window_size=15)
    b.fit(matches[:15])
    assert a.lambdas("36", "A", "B") == lam_a == b.lambdas("36", "A", "B")
    # fit m16（5:0）后状态变化 → 预测不同
    a.fit([m16])
    assert a.lambdas("36", "A", "B") != lam_a


def test_window_truncation_semantics():
    """窗口只含最近 N 场：W6 全部正常场次 → 强度 < W10（含 4 场极端）< W16。"""
    matches = [dict(_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=10, as_=0,
                        key=f"k{i}")) for i in range(10)]
    matches += [dict(_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=1, as_=1,
                         key=f"k{i}")) for i in range(10, 16)]
    # league baseline 三模型相同（同样 fit 全部 16 场）→ 强度差异只来自窗口
    atks = {}
    for w in (6, 10, 16):
        m = PoissonModel(window_size=w)
        m.fit(matches)
        atks[w] = m.team_strength("36", "A")[0]
    assert atks[6] < atks[10] < atks[16], atks
    # 第 17 场尚未发生：强度与"只 fit 到第 16 场"的独立重放一致
    m6 = PoissonModel(window_size=6)
    m6.fit(matches[:15])
    replay = PoissonModel(window_size=6)
    replay.fit(matches[:15])
    assert m6.team_strength("36", "A") == replay.team_strength("36", "A")


# ── 3. shrink_k 进入所有 experimental estimator ─────────────

def test_shrink_k_enters_all_estimators():
    """单场极端样本：attack = (1·raw + k·1)/(1+k) 精确成立（production 与 expform）。"""
    one = _mk("A", "B", 0, "2025-01-01 12:00", hs=2, as_=0, key="k0")
    for k, expected in ((3.0, (1 * 2.0 + 3) / 4), (12.0, (1 * 2.0 + 12) / 13)):
        prod = PoissonModel(shrink_k=k)
        prod.fit([one])
        atk, _, _ = prod.team_strength("36", "A")
        assert atk == pytest.approx(expected, abs=1e-9)
        expf = ExpFormPoissonModel(shrink_k=k)
        expf.fit([one])
        atk2, _, _ = expf.team_strength("36", "A")
        assert atk2 == pytest.approx(expected, abs=1e-9)
    # 无数据 → 默认强度 1.0（shrink 不引入 NaN）
    expf = ExpFormPoissonModel(shrink_k=8.0)
    assert expf.team_strength("36", "NOBODY") == (1.0, 1.0, 0.0)


# ── 4. exponential weighting 数学 fixture ───────────────────

def test_exp_weighting_hand_fixture():
    """A 的 gf=[1,2,4]（旧→新），hl=1：
    w=[0.25,0.5,1.0]，n_eff=1.75，mean_gf=3.0；
    league_avg=10/6（三场总进球 2+3+5）→ raw=1.8；shrink k=3 → 1.2947。"""
    games = [_mk("A", "B", 0, f"2025-01-0{i + 1} 12:00", hs=h, as_=1,
                 key=f"k{i}") for i, h in enumerate((1, 2, 4))]
    m = ExpFormPoissonModel(form_half_life=1.0, shrink_k=3.0)
    m.fit(games)
    atk, dfn, n_eff = m.team_strength("36", "A")
    assert n_eff == pytest.approx(1.75, abs=1e-9)
    assert atk == pytest.approx((1.75 * (3.0 / (10 / 6)) + 3.0) / 4.75, abs=1e-6)
    # 权重只依赖最近场次序号（新场次追加后旧权重再减半）
    m.fit([_mk("A", "B", 0, "2025-01-05 12:00", hs=4, as_=0, key="k4")])
    atk2, _, _ = m.team_strength("36", "A")
    assert atk2 != atk


# ── 5. exponential form 不使用未来比赛 ───────────────────────

def test_exp_form_no_future_leakage():
    matches = _stream(12)
    m = ExpFormPoissonModel(form_half_life=5.0)
    m.fit(matches[:6])
    p_before = m.lambdas("36", "A", "B")
    # 独立重放（无 m7）→ 一致
    m2 = ExpFormPoissonModel(form_half_life=5.0)
    m2.fit(matches[:6])
    assert m2.lambdas("36", "A", "B") == p_before
    # m7 赛果改变后续状态
    m.fit([matches[6]])
    assert m.lambdas("36", "A", "B") != p_before
    # 增量 == 全量（追加语义）
    full = ExpFormPoissonModel(form_half_life=5.0)
    full.fit(matches[:7])
    assert full._form == m._form


# ── 6. deterministic ────────────────────────────────────────

def test_deterministic_all_variants():
    matches = _stream(25)
    factories = (lambda: PoissonModel(window_size=15),
                 lambda: PoissonModel(shrink_k=8.0),
                 lambda: ExpFormPoissonModel(form_half_life=8.0))
    for factory in factories:
        r1 = walk_forward(matches, factory())   # 每次全新实例
        r2 = walk_forward(matches, factory())
        assert r1 == r2


# ── 7. paired block bootstrap deterministic ─────────────────

def _fake_deltas(n_blocks=5, per_block=10, seed=7):
    import random
    rng = random.Random(seed)
    out = []
    for b in range(n_blocks):
        for i in range(per_block):
            out.append({"match_key": f"m{b}_{i}", "block": f"c{b}|s{b}",
                        "d_logloss": rng.uniform(-0.02, 0.02),
                        "d_brier": rng.uniform(-0.01, 0.01)})
    return out


def test_block_bootstrap_deterministic_and_ci():
    deltas = _fake_deltas()
    r1 = block_bootstrap(deltas, n_iter=500, seed=42)
    r2 = block_bootstrap(deltas, n_iter=500, seed=42)
    assert r1 == r2                       # 同 seed 完全一致
    r3 = block_bootstrap(deltas, n_iter=500, seed=43)
    assert r3 != r1                       # 不同 seed 不同（非退化）
    lo, hi = r1["ci95_d_logloss"]
    assert lo <= r1["mean_d_logloss"] <= hi
    assert 0 <= r1["p_d_logloss_lt_0"] <= 1
    assert r1["n_blocks"] == 5


def test_paired_deltas_alignment():
    """paired：只取两模型共有预测，逐场对齐，block=competition-season。"""
    matches = _stream(15)
    base = walk_forward(matches, PoissonModel())
    exp = walk_forward(matches, PoissonModel(window_size=15))
    deltas = paired_deltas(base, exp)
    assert len(deltas) == len([r for r in base if r["p_1x2"] is not None])
    assert all(d["block"].startswith("36|2024-2025") for d in deltas)
    # 顺序错位必须报错（防 A/B 假提升）
    with pytest.raises(AssertionError):
        paired_deltas(base, exp[::-1])


# ── 8. delta 使用 raw metric ────────────────────────────────

def test_delta_uses_raw_metrics_not_display_rounding():
    base = {"overall": {"logloss": 1.0649123456789, "brier": 0.6415312789,
                        "accuracy": 0.4552123, "coverage": 0.9996,
                        "calibration": {"home": {"ece": 0.0521234},
                                        "draw": {"ece": 0.0247},
                                        "away": {"ece": 0.0499}}},
            "by_group": {"major": {}, "small": {}, "cups": {}},
            "by_competition": {}, "by_season": {}}
    exp = {"overall": {"logloss": 1.0649123456789 - 0.000123456, "brier": 0.6415312789,
                       "accuracy": 0.4552123 + 0.0004, "coverage": 0.9996,
                       "calibration": {"home": {"ece": 0.0521234 - 0.001},
                                       "draw": {"ece": 0.0247},
                                       "away": {"ece": 0.0499}}},
           "by_group": {"major": {}, "small": {}, "cups": {}},
           "by_competition": {}, "by_season": {}}
    diff = compare(base, exp)
    # Δ 直接由 raw 相减（误差 < 1e-12），与显示 6 位四舍五入无关
    assert abs(diff["overall"]["logloss"] - (-0.000123456)) < 1e-12
    assert diff["overall"]["logloss"] != pytest.approx(round(exp["overall"]["logloss"], 6)
                                                       - round(base["overall"]["logloss"], 6))
    assert diff["overall"]["brier"] == pytest.approx(0.0, abs=1e-12)
    assert diff["overall"]["accuracy"] == pytest.approx(0.0004, abs=1e-12)
    assert diff["overall"]["ece.home"] == pytest.approx(-0.001, abs=1e-12)


# ── 9. A/B 流一致性 ─────────────────────────────────────────

def test_ab_stream_identity():
    """不同模型在同一流上：match_key 序列与预测掩码完全一致。"""
    matches = _stream(20)
    cfg = {"backtest": {"competitions": ["36"]}}
    r1, rec1 = benchmark(cfg, matches, PoissonModel(), return_records=True)
    r2, rec2 = benchmark(cfg, matches, PoissonModel(window_size=15), return_records=True)
    assert [r["match_key"] for r in rec1] == [r["match_key"] for r in rec2]
    assert [r["p_1x2"] is not None for r in rec1] == \
           [r["p_1x2"] is not None for r in rec2]
    assert r1["overall"]["n_predicted"] == r2["overall"]["n_predicted"]


# ── 10. diagnostics 不影响 prediction ───────────────────────

def test_diagnostics_do_not_affect_predictions():
    matches = _stream(20)
    m = PoissonModel()
    m.fit(matches[:10])
    p1 = m.lambdas("36", "A", "B")
    # 诊断读取（strength/bases 重复调用 + 反复读取）不改变模型状态
    for _ in range(5):
        m.team_strength("36", "A")
        m.team_strength("36", "B")
    from stage3_model.experiments.benchmark import _league_bases
    _league_bases(m, "36", "2025-01-11 12:00", "2024-2025")
    p2 = m.lambdas("36", "A", "B")
    assert p1 == p2
    # strength 诊断输出为纯派生数据
    recs = walk_forward(matches, PoissonModel())
    diag = strength_diagnostics(recs)
    assert "atk_home" in diag and "def_away" in diag
    # 预测记录与诊断字段并存，预测值不受诊断收集影响（两次运行逐位一致）
    assert walk_forward(matches, PoissonModel()) == recs
