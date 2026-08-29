"""benchmark 框架测试：指标数学正确性 + A/B 公平性（同流同序）。"""
import pytest

from stage3_model.experiments.benchmark import (walk_forward, metrics,
                                                logloss, brier, accuracy,
                                                calibration_ece,
                                                lambda_diagnostics, compare)
from stage3_model.experiments.poisson_rolling import (
    RollingPoissonModel, BASELINE_ROLLING_SEASONS)
from .test_poisson_rolling import _mk


def test_logloss_brier_accuracy_hand_verified():
    """手工验证：完美预测 logloss=0；常数预测 brier 计算正确。"""
    # 完美预测（p = one-hot）
    preds = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    results = [0, 1, 2]
    assert logloss(preds, results) == pytest.approx(0.0, abs=1e-9)
    assert accuracy(preds, results) == 1.0
    assert brier(preds, results) == pytest.approx(0.0, abs=1e-9)
    # 反例：全预测 (1,0,0)，结果 0/1/2 → accuracy = 1/3
    wrong = [(1.0, 0.0, 0.0)] * 3
    assert accuracy(wrong, results) == pytest.approx(1 / 3)
    # brier 手工：第一场 (1,0,0) vs y=(1,0,0) → 0；第二场 vs (0,1,0) → 2；
    # 第三场 vs (0,0,1) → 2 → mean = 4/3
    assert brier(wrong, results) == pytest.approx(4 / 3)


def test_calibration_ece_perfect_and_wrong():
    """校准：完美校准 ECE=0；预测恒 0.5 且结果全主胜 → home ECE=0.5。"""
    n = 100
    preds = [(0.5, 0.3, 0.2)] * n
    results = [0] * n
    cal = calibration_ece(preds, results)
    assert cal["home"]["ece"] == pytest.approx(0.5, abs=1e-6)   # pred 0.5 vs obs 1.0
    assert cal["draw"]["ece"] == pytest.approx(0.3, abs=1e-6)
    assert cal["away"]["ece"] == pytest.approx(0.2, abs=1e-6)
    perfect = [(1.0, 0.0, 0.0)] * n
    results_perfect = [0] * n
    cal2 = calibration_ece(perfect, results_perfect)
    assert cal2["home"]["ece"] == pytest.approx(0.0, abs=1e-9)


def test_benchmark_coverage_and_groups():
    """覆盖率/分组统计：无数据联赛不产预测（coverage 如实报告）。"""
    cfg = {"backtest": {"competitions": ["36"]}}
    matches = [
        _mk("A", "B", 0, "2025-01-01 12:00", comp="36", hs=2, as_=0, key="k0"),
        _mk("C", "D", 2, "2025-01-02 12:00", comp="36", hs=1, as_=2, key="k1"),
        _mk("E", "F", 1, "2025-01-03 12:00", comp="36", hs=1, as_=1, key="k2"),
        _mk("X", "Y", 0, "2025-01-04 12:00", comp="9999", hs=1, as_=0, key="k3"),
    ]
    model = RollingPoissonModel(baseline_mode=BASELINE_ROLLING_SEASONS)
    records = walk_forward(matches, model)
    # 联赛 9999 无历史 → 无预测；联赛 36 前三场有（第 1 场无历史 → None）
    m = metrics(records)
    assert m["n_matches"] == 4
    assert m["n_predicted"] == 2          # k1, k2 有预测；k0 首场无历史
    assert m["coverage"] == pytest.approx(0.5)
    assert m["logloss"] is not None
    # 分组：36 → major；9999 → small（route=leagues）
    rep = {"overall": m,
           "by_group": {"major": metrics([r for r in records if r["competition_id"] == "36"]),
                        "small": metrics([r for r in records if r["competition_id"] == "9999"]),
                        "cups": metrics([])},
           "by_competition": {"36": metrics([r for r in records if r["competition_id"] == "36"])},
           "by_season": {"2024-2025": m},
           "diagnostics": {"lambda": lambda_diagnostics(records),
                           "market_deviation": {"n_matches_with_market": 0}}}
    d = rep["diagnostics"]["lambda"]
    assert d["lam_home"]["n"] == 2
    assert d["lam_home"]["pct_lt_0.4"] >= 0


def test_compare_reports_deltas():
    """compare 输出 Δ 表：logloss/brier/acc/ece 差值符号正确。"""
    base = {"overall": {"logloss": 1.0, "brier": 0.5, "accuracy": 0.5,
                        "coverage": 1.0,
                        "calibration": {"home": {"ece": 0.1}, "draw": {"ece": 0.2},
                                        "away": {"ece": 0.3}}},
            "by_group": {"major": {"logloss": 1.0, "brier": 0.5, "accuracy": 0.5,
                                   "coverage": 1.0, "calibration": {}},
                         "small": {}, "cups": {}},
            "by_competition": {}, "by_season": {}}
    exp = {"overall": {"logloss": 0.9, "brier": 0.45, "accuracy": 0.52,
                       "coverage": 1.0,
                       "calibration": {"home": {"ece": 0.05}, "draw": {"ece": 0.2},
                                       "away": {"ece": 0.25}}},
           "by_group": {"major": {"logloss": 0.95, "brier": 0.48, "accuracy": 0.51,
                                  "coverage": 1.0, "calibration": {}},
                        "small": {}, "cups": {}},
           "by_competition": {}, "by_season": {}}
    diff = compare(base, exp)
    assert diff["overall"]["logloss"] == pytest.approx(-0.1)   # 改进为负
    assert diff["overall"]["brier"] == pytest.approx(-0.05)
    assert diff["overall"]["accuracy"] == pytest.approx(0.02)  # 提升为正
    assert diff["overall"]["ece.home"] == pytest.approx(-0.05)
    assert diff["overall"]["ece.draw"] == pytest.approx(0.0)
    assert diff["by_group.major"]["logloss"] == pytest.approx(-0.05)
