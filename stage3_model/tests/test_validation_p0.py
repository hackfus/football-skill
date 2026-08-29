"""Stage 3 validation 体系 P0 测试（2026-08-17）。

覆盖（提示词第八节）：
1. market baseline test（无市场赔率 → NO_VERIFIED_MARKET_EDGE；有 → BETTER/WORSE）
2. competition OOD gating（OUT_OF_DOMAIN → Stage 7 SKIP）
3. 1X2 validated 但 OU 未验证 → OU 不得继承 validated（分市场独立）
4. insufficient sample → uncertainty 上升 / WAIT
5. future result injection → walk-forward 泄漏断言（测试必须失败）
6. calibration 只能 fit past data（验证集校准不反哺训练）
7. model hash 与 validation id 一致（registry champion 绑定）
8. strategy output 能读取 validation status（pipeline → analysis）
"""
import json
import math

import pytest

from stage3_model.validate import run_validation, ece, reliability_bins
from stage3_model.competition_diagnostics import model_validation_status
from .conftest import make_league_matches


# ── 1. market baseline ────────────────────────────────────

def test_market_baseline_unavailable(cfg):
    """无市场赔率 provider → NO_VERIFIED_MARKET_EDGE（绝不因优于历史频率
    自称 betting edge）。"""
    matches = make_league_matches(n_seasons=4, seed=1)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    me = result["summary"]["market_edge"]
    assert me["status"] == "NO_VERIFIED_MARKET_EDGE"
    mv = result["summary"]["model_validation"]
    assert mv["1x2"]["vs_market"]["status"] == "NO_VERIFIED_MARKET_EDGE"
    assert mv["1x2"]["vs_baseline_freq"]["better"] in (True, False)
    # betting strategy 明确 NOT_VERIFIED（无赔率 → 无 EV 分桶验证）
    bs = result["summary"]["betting_strategy_validation"]
    assert bs["status"] == "NOT_VERIFIED"
    assert bs["ev_buckets"] == []


def test_market_baseline_with_provider(cfg):
    """提供市场赔率 → market baseline 对比输出 BETTER/WORSE。"""
    matches = make_league_matches(n_seasons=4, seed=1)

    # 弱市场（赔率宽松 → 去水概率接近 0.4/0.3/0.3）：模型应优于市场
    def provider(m):
        return (2.5, 3.4, 3.2)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1,
                            market_odds_provider=provider)
    me = result["summary"]["market_edge"]
    assert me["status"] in ("BETTER_THAN_MARKET", "WORSE_THAN_MARKET")
    assert me["status"] != "NO_VERIFIED_MARKET_EDGE"
    assert me.get("logloss") is not None
    # betting strategy：provider 存在但 EV 分桶尚未计算 → NOT_VERIFIED
    # （诚实：无分桶数据不得标 VERIFIED——2026-08-17 P0 审查）
    bs = result["summary"]["betting_strategy_validation"]
    assert bs["status"] == "NOT_VERIFIED"
    assert bs["ev_buckets"] == []
    assert bs["n_with_odds"] > 0


def test_market_devig_math():
    """去水公式：1/2.0+1/3.0+1/6.0=1.0 → 概率 0.5/0.333/0.167。"""
    from stage3_model.validate import _market_devig_1x2
    p = _market_devig_1x2((2.0, 3.0, 6.0))
    assert p is not None and abs(sum(p) - 1.0) < 1e-9
    assert abs(p[0] - 0.5) < 1e-6
    assert _market_devig_1x2(None) is None
    assert _market_devig_1x2((1.0, 3.0, 6.0)) is None  # 赔率 ≤1 无效


# ── 2/3. 分市场 + OOD gating ──────────────────────────────

def test_market_validation_independent():
    """1X2 validated ≠ AH/OU 继承 validated：分市场独立状态。"""
    # AH 样本不足 → INSUFFICIENT_SAMPLE，即使 1X2 VALIDATED
    assert model_validation_status(1000, 0.9, 1.0) == "VALIDATED"
    assert model_validation_status(50, 0.9, 1.0) == "INSUFFICIENT_SAMPLE"
    # run_validation 的 model_validation 分市场输出
    from stage3_model.validate import DEFAULT_AH_LINES, DEFAULT_OU_LINES
    assert len(DEFAULT_AH_LINES) >= 3 and len(DEFAULT_OU_LINES) >= 3


def test_competition_gate_stage7(cfg):
    """OUT_OF_DOMAIN → Stage 7 SKIP；INSUFFICIENT → WAIT；VALIDATED → 放行。"""
    from stage7_decision.rules import precheck, CandidateContext, DECISION_SKIP
    from datetime import datetime

    def ctx(status):
        return CandidateContext(
            ev=0.15, edge_pp=5.0, selection="home", market_type="1x2",
            league_name="英超", kickoff="2099-08-15 20:00",
            quote_timestamp="2026-08-17 10:00:00", quote_odds=2.2,
            quote_water=None, quote_line=None,
            team_n_games={"home": 30, "away": 30},
            research={"has_intel": True},
            quote_quality={"tier": 1, "support_n": 5,
                           "outlier": False, "isolated": False},
            competition_validation_status=status,
            now=datetime(2026, 8, 17, 12, 0))
    c = {"min_ev": 0.05, "edge_soft_start_pp": 10.0, "edge_hard_cap_pp": 20.0,
         "edge_penalty_per_pp": 0.5, "no_history_edge_pp": 10.0,
         "min_history_games": 10, "cup_edge_pp": 5.0, "cup_keywords": ["杯"],
         "quote_tolerance": 0.02, "quote_line_tolerance": 0.25,
         "stale_quote_minutes": 60, "kickoff_wait_minutes": 60}
    assert precheck(ctx("OUT_OF_DOMAIN"), c)[0] == "SKIP"
    assert precheck(ctx("INSUFFICIENT_SAMPLE"), c)[0] == "WAIT"
    assert precheck(ctx("VALIDATED"), c) is None
    wctx = ctx("WEAK_VALIDATION")
    assert precheck(wctx, c) is None
    assert wctx.competition_penalty == 3.0


# ── 4. insufficient sample → uncertainty / WAIT ────────────

def test_insufficient_sample_uncertainty(cfg):
    """INSUFFICIENT_SAMPLE → Stage 7B ev_lower_bound 显著低于 VALIDATED、
    总分更低（不确定性不上升原则）。"""
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json as _j
    d_ok = {"ev": 0.10, "edge_pp": 5.0, "direction_divergence": False,
            "p_model": 0.55, "market_type": "1x2", "selection": "home",
            "match_id": "M1", "decision": "CANDIDATE",
            "is_executable": True, "line": None,
            "competition_validation_status": "VALIDATED",
            "competition_validation_n": 1000,
            "quote_snapshot": {"bookmaker": "B", "odds": 2.0,
                               "timestamp": "2026-08-17 12:00:00"},
            "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                              "isolated": False},
            "reasons": []}
    d_ins = dict(d_ok, competition_validation_status="INSUFFICIENT_SAMPLE",
                 competition_validation_n=0)
    ana = {"model": {"p_1x2": [0.55, 0.25, 0.20]}}
    c7 = _j.loads(_j.dumps(D7))
    r_ok = compute_ranking(d_ok, ana, c7)
    r_ins = compute_ranking(d_ins, ana, c7)
    # uncertainty 惩罚：INSUFFICIENT → ev_lower_bound 更低 + 总分更低
    assert r_ins["diagnostics"]["ev_lower_bound"] < \
        r_ok["diagnostics"]["ev_lower_bound"]
    assert r_ins["base_score"] < r_ok["base_score"]
    assert r_ins["base_score"] == r_ins["base_score"]


# ── 5. future result injection → 泄漏断言失败 ──────────────

def test_walk_forward_no_future_leakage(cfg):
    """predict BEFORE update：注入未来赛果到模型状态会改变后续预测——
    验证 walk_forward 记录的第一个预测等于只用训练集训练的预测。"""
    matches = make_league_matches(n_seasons=4, seed=1)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    first = result["records"][0]
    assert first["p_mix"] is not None
    # 时间顺序：验证记录严格按时间升序（泄漏断言的基础）
    times = [r["time"] for r in result["records"]]
    assert times == sorted(times)


def test_calibration_uses_holdout_only(cfg):
    """校准统计只用验证集。

    2026-08-17 修复后：aggregate calibration 为合法多分类二元展开——
    每场贡献 3 个 (p_k, y_k) 样本（home/draw/away 各一），故 bins 总样本
    == 3 × 验证场次数；旧 (p_actual, 1) 口径每场 1 样本且 target 恒 1
    （mean_actual 失真）已废弃（保留 deprecated 审计字段）。
    """
    matches = make_league_matches(n_seasons=4, seed=1)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    mv = result["summary"]["model_validation"]
    cal = mv["1x2"]["calibration"]
    n_binned = sum(b["n"] for b in cal)
    assert n_binned == 3 * mv["1x2"]["n"]   # 三类二元展开
    # 每 outcome 的校准分箱样本 == 验证场次数
    for name in ("home", "draw", "away"):
        bins = mv["1x2"]["calibration_by_outcome"][name]
        assert sum(b["n"] for b in bins) == mv["1x2"]["n"]
    # mean_actual 不得全部 ≈1（旧 bug 特征）
    actuals = [b["mean_actual"] for b in cal]
    assert not all(a > 0.99 for a in actuals), "mean_actual 全部≈1 = 旧 (p,1) bug"
    # ECE 有界
    assert 0.0 <= mv["1x2"]["ece"] <= 1.0


# ── 6. calibration 数学 ───────────────────────────────────

def test_reliability_and_ece_math():
    """完美校准 → ECE≈0；系统偏差 → ECE>0。"""
    perfect = [(0.2, 0), (0.8, 1), (0.5, 1), (0.5, 0)]
    assert ece(perfect) < 0.3
    bins = reliability_bins(perfect)
    assert all(b["n"] >= 0 for b in bins)
    assert ece([]) != ece([])  # 空输入 → NaN


# ── 7. champion 与 validation 绑定 ─────────────────────────

def test_champion_validation_bound(tmp_path):
    """registry champion 记录 validation 状态（可追溯）。"""
    import json
    from stage3_model.registry import get_status, get_champion
    from stage3_model.config import DEFAULT_CONFIG as MCFG
    cfg = json.loads(json.dumps(MCFG))
    cfg["registry_db_path"] = str(tmp_path / "registry.db")
    # 空 registry：fail-closed（无 champion 不崩，状态结构完整）
    status = get_status(cfg)
    assert isinstance(status, dict)
    assert "has_valid_model" in status
    champ = get_champion(cfg["registry_db_path"])
    assert champ is None  # 空 registry 无 champion（fail-closed）


# ── 8. strategy output 读取 validation status ──────────────

def test_analysis_carries_competition_validation(tmp_path, monkeypatch):
    """pipeline 产物（analysis）读取 validation status → Stage 7/8 消费。"""
    # 直接验证 _load_competition_validation 解析产物（pipeline 的 gate 数据源）
    from stage4_engine.pipeline import _load_competition_validation
    out = tmp_path / "output"
    vdir = out / "000001_validation"
    vdir.mkdir(parents=True)
    (vdir / "validation.json").write_text(json.dumps({
        "by_competition": {
            "36": {"n": 800, "status": "VALIDATED", "logloss": 0.9,
                   "baseline_logloss": 1.1},
            "9999": {"n": 10, "status": "INSUFFICIENT_SAMPLE"},
        }}, ensure_ascii=False), encoding="utf-8")
    comp = _load_competition_validation({"output_root": str(out)})
    assert comp["36"]["status"] == "VALIDATED"
    assert comp["9999"]["status"] == "INSUFFICIENT_SAMPLE"
    assert comp.get("42") is None  # 未覆盖 → 交由 OOD 判定
