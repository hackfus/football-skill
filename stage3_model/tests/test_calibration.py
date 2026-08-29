"""1X2 多分类校准 / Brier / forecast-vs-betting-edge 分离测试（2026-08-17）。

覆盖（本阶段要求）：
  Test 1：完美预测 → ECE≈0、Brier≈0
  Test 2：完全错误预测 → Brier 显著恶化、校准显著恶化
  Test 3：均匀预测（0.333/0.333/0.334）大样本均衡数据 → 校准合理
  Test 4：旧 bug 回归——(p_actual, 1) 构造使所有 bin mean_actual=1；
          新实现（per-outcome 二元展开）不得复现
  Test 5：forecast_model_validated 与 betting_edge_validated 分离
          （无历史赔率 → forecast true / betting false）
  Brier multiclass：sum_k (p_k − y_k)²，三类全参与
  STALE：训练数据过旧 → 赛事状态 STALE → 决策层 WAIT
"""
import math

import pytest

from stage3_model.validate import (multiclass_calibration, run_validation,
                                   reliability_bins, ece, brier_binary,
                                   OUTCOME_NAMES)
from stage3_model.competition_diagnostics import model_validation_status
from stage3_model.tests.conftest import make_league_matches


# ── Test 1：完美预测 ───────────────────────────────────────

def test_perfect_prediction_ece_and_brier_zero():
    """HOME/DRAW/AWAY 各自预测 1.0 且命中 → ECE≈0、Brier≈0。"""
    preds = [((1.0, 0.0, 0.0), 0), ((0.0, 1.0, 0.0), 1), ((0.0, 0.0, 1.0), 2)]
    mc = multiclass_calibration(preds)
    assert mc["brier_multiclass"] < 1e-12
    assert mc["aggregate"]["ece"] < 1e-12
    for name in OUTCOME_NAMES:
        assert mc["by_outcome"][name]["ece"] < 1e-12
        assert mc["by_outcome"][name]["brier"] < 1e-12


# ── Test 2：完全错误预测 ───────────────────────────────────

def test_completely_wrong_prediction_brier_worsens():
    """高概率预测错误类别 → Brier 显著恶化、校准显著恶化。"""
    perfect = [((1.0, 0.0, 0.0), 0), ((0.0, 1.0, 0.0), 1), ((0.0, 0.0, 1.0), 2)]
    wrong = [((1.0, 0.0, 0.0), 2), ((0.0, 1.0, 0.0), 0), ((0.0, 0.0, 1.0), 1)]
    b_perfect = multiclass_calibration(perfect)["brier_multiclass"]
    b_wrong = multiclass_calibration(wrong)["brier_multiclass"]
    assert b_wrong > 1.5      # 全错时每样本 Brier ≈ 2
    assert b_wrong > b_perfect * 100
    # 校准恶化：错误预测的 home 类（预测 1.0 但实际 0 次命中）
    mc_wrong = multiclass_calibration(wrong)
    assert mc_wrong["by_outcome"]["home"]["ece"] > 0.5


# ── Test 3：均匀预测 ───────────────────────────────────────

def test_uniform_prediction_calibration_reasonable():
    """0.333/0.333/0.334 大样本均衡数据 → 每类 ECE 小（接近校准）。"""
    n = 3000
    preds = [((0.333, 0.333, 0.334), i % 3) for i in range(n)]
    mc = multiclass_calibration(preds)
    for name in OUTCOME_NAMES:
        assert mc["by_outcome"][name]["ece"] < 0.02, \
            f"{name} ECE={mc['by_outcome'][name]['ece']}"
    assert mc["aggregate"]["ece"] < 0.02
    # 均匀预测的 Brier ≈ 均衡基准：每样本 1 - 1/3 ≈ 0.667
    assert abs(mc["brier_multiclass"] - (1.0 - 1.0 / 3.0)) < 0.02


# ── Test 4：旧 bug 回归（mean_actual 全部=1）───────────────

def test_legacy_target1_bug_does_not_recur():
    """旧实现 (p_actual, 1) 使所有 bin mean_actual=1（ECE 失真）。

    证明：(1) (p_actual,1) 构造确实产生 mean_actual=1 的异常；
    (2) 新实现 multiclass_calibration 的输出不产生该异常，且与
    合法 per-outcome 样本一致。
    """
    preds = [((0.7, 0.2, 0.1), 0), ((0.6, 0.3, 0.1), 2), ((0.5, 0.3, 0.2), 1)]
    # (1) 旧 bug 特征：target 恒 1 → mean_actual 全部≈1
    legacy = [(p[r], 1) for p, r in preds]
    legacy_bins = reliability_bins(legacy)
    assert legacy_bins, "旧构造应有分箱"
    assert all(b["mean_actual"] == 1.0 for b in legacy_bins), \
        "旧 (p_actual,1) 构造必须呈现 mean_actual=1"
    # (2) 新实现不得复现
    mc = multiclass_calibration(preds)
    for name in OUTCOME_NAMES:
        bins = mc["by_outcome"][name]["bins"]
        assert bins, f"{name} 应有分箱"
        assert not all(b["mean_actual"] > 0.99 for b in bins), \
            f"{name} mean_actual 全部≈1 = 旧 bug 复现"
    agg_bins = mc["aggregate"]["bins"]
    assert not all(b["mean_actual"] > 0.99 for b in agg_bins)


def test_legacy_target1_ece_distorted_versus_fixed():
    """旧口径 ECE（|mean_pred − 1| 加权）与正确 aggregate ECE 明显不同。"""
    preds = [((0.7, 0.2, 0.1), 0), ((0.6, 0.3, 0.1), 2), ((0.5, 0.3, 0.2), 1)]
    legacy = [(p[r], 1) for p, r in preds]
    legacy_ece = ece(legacy)
    fixed_ece = multiclass_calibration(preds)["aggregate"]["ece"]
    assert legacy_ece > fixed_ece + 0.1, \
        f"旧口径 ECE={legacy_ece} 应显著大于正确口径 ECE={fixed_ece}"


# ── Brier multiclass 公式（三类全参与）─────────────────────

def test_brier_multiclass_all_classes_participate():
    """sum_k (p_k − y_k)²：只算实际结果对应概率会漏掉其余两类惩罚项。"""
    preds = [((0.5, 0.5, 0.0), 0)]
    mc = multiclass_calibration(preds)
    proper = mc["brier_multiclass"]
    # 正确值：(0.5-1)² + (0.5-0)² + (0-0)² = 0.25 + 0.25 = 0.5
    assert abs(proper - 0.5) < 1e-12
    # 旧口径（只算实际结果对应概率）：(1-0.5)² = 0.25 —— 明显低估
    legacy_only = brier_binary([(0.5, 1)])
    assert legacy_only == 0.25
    assert proper > legacy_only


# ── Test 5：forecast vs betting edge 分离 ──────────────────

def test_forecast_and_betting_edge_separation(cfg):
    """无历史赔率：forecast_model_validated=true（样本足且优于 baseline）、
    betting_edge_validated=false、betting_edge_status=NO_VERIFIED_MARKET_EDGE。"""
    cfg["validate"]["min_sample"] = 10   # 合成 fixture holdout=30 场/赛季
    matches = make_league_matches(n_seasons=4, seed=1)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    s = result["summary"]
    # 合成联赛模型应优于频率 baseline（n 充足）
    assert s["forecast_model_validated"] is True, s["model_validation"]["1x2"]["status"]
    assert s["betting_edge_validated"] is False
    assert s["betting_edge_status"] == "NO_VERIFIED_MARKET_EDGE"
    # 旧字段兼容保留
    assert s["market_edge"]["status"] == "NO_VERIFIED_MARKET_EDGE"
    assert s["betting_strategy_validation"]["status"] == "NOT_VERIFIED"


def test_forecast_unvalidated_when_insufficient_sample(cfg):
    """小样本（n < min_sample）→ forecast_model_validated=false（不得虚报）。"""
    matches = make_league_matches(n_seasons=1, seed=1)   # 无 holdout → 直接 no_holdout
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    s = result["summary"]
    assert s["forecast_model_validated"] is False
    assert s["betting_edge_validated"] is False


# ── STALE：训练数据过旧 → 状态降级 → 决策层 WAIT ──────────

def test_competition_stale_when_training_data_old(cfg):
    """训练数据超过 stale_after_days → 赛事状态 STALE（VALIDATED 不成立）。"""
    cfg["validate"]["min_sample"] = 10   # 先满足 VALIDATED 门槛再测 STALE 降级
    matches = make_league_matches(n_seasons=4, seed=1)
    # 把时间整体推回 90 天前 → stale_days ≈ 90 > 30
    import datetime
    for m in matches:
        t = datetime.datetime.strptime(m["time"], "%Y-%m-%d %H:%M")
        m["time"] = (t - datetime.timedelta(days=90)).strftime("%Y-%m-%d %H:%M")
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    comp_stats = result["summary"]["by_competition"]
    assert comp_stats, "应有赛事统计"
    for cid, info in comp_stats.items():
        assert info["status"] == "STALE", \
            f"{cid}: 旧数据应 STALE，实际 {info['status']}"
        assert info["freshness"]["stale_days"] >= 90
        assert info["freshness"]["source_data_freshness"] == "UNKNOWN"


def test_stale_competition_waits_at_decision(cfg):
    """rules 层：STALE 赛事 → WAIT（fail-closed，不产生候选）。"""
    from stage7_decision.rules import precheck, CandidateContext, DECISION_WAIT
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json
    from datetime import datetime, timedelta
    c7 = json.loads(json.dumps(D7))
    now = datetime.now()
    ctx = CandidateContext(ev=0.12, edge_pp=5.0, selection="home",
                           market_type="1x2", league_name="英超",
                           kickoff=(now + timedelta(hours=6)).strftime("%Y-%m-%d %H:%M"),
                           quote_timestamp=(now - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
                           quote_odds=2.2, quote_water=0.95, quote_line=None,
                           team_n_games={"home": 30, "away": 30},
                           quote_quality={"tier": 1, "support_n": 5,
                                          "outlier": False, "isolated": False},
                           research_status="NOT_REQUIRED",
                           competition_validation_status="STALE")
    d, reasons = precheck(ctx, c7)
    assert d == DECISION_WAIT
    assert any("competition" in r for r in reasons)


# ── 数据新鲜度字段（七）────────────────────────────────────

def test_data_freshness_fields(cfg):
    """summary.data_freshness：source_data_freshness=UNKNOWN；区分本地新结果。"""
    matches = make_league_matches(n_seasons=4, seed=1)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    df = result["summary"]["data_freshness"]
    assert df["source_data_freshness"] == "UNKNOWN"
    assert "local_training_db_has_new_results" in df
    assert "training_data_latest" in df


# ── 边界：NaN/inf / 缺失结果 / 非规范概率 ─────────────────

def test_nan_probability_does_not_crash():
    """NaN/inf 概率（数据异常）→ 跳过，不崩溃、不参与统计（fail-safe）。"""
    import math
    from stage3_model.validate import reliability_bins
    mc = multiclass_calibration([((float('nan'), 0.5, 0.5), 0),
                                 ((0.6, 0.3, 0.1), 0)])
    # 非有限样本被过滤：aggregate 样本 = 1 场 × 3 类
    assert sum(b["n"] for b in mc["aggregate"]["bins"]) == 3
    # reliability_bins 防御性跳过
    assert reliability_bins([(float('nan'), 1)]) == []
    assert reliability_bins([(float('inf'), 1), (0.5, 1)])  # 不崩溃


def test_missing_result_skipped():
    """result=None（缺失结果）→ 该样本不进入校准统计。"""
    mc = multiclass_calibration([((0.5, 0.3, 0.2), None),
                                 ((0.6, 0.3, 0.1), 0)])
    assert sum(b["n"] for b in mc["aggregate"]["bins"]) == 3


def test_non_normalized_probs_independent():
    """概率和≠1（非规范三元组）→ 每类独立校准，不静默归一。"""
    mc = multiclass_calibration([((0.9, 0.9, 0.9), 0)])
    # home 类样本 (0.9, 1) → mean_actual=1, mean_pred=0.9
    home_bin = mc["by_outcome"]["home"]["bins"][0]
    assert abs(home_bin["mean_pred"] - 0.9) < 1e-9
    assert home_bin["mean_actual"] == 1.0
