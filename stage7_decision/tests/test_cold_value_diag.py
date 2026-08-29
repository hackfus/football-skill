"""冷门/背离执行诊断回归测试（2026-08-16 第三阶段，问题2）。

背景：用户报告"模型明显偏主胜却执行客胜"（拉齐奥 vs 曼托瓦 3008774、
芝加哥火焰 vs 波特兰 2908695 等）。审计结论：EV 数学（p×odds−1）无误
（拉齐奥客胜 0.1395×10.5−1=+46.4%），本质是模型与市场在尾部概率上的
分歧被高赔率放大，执行方向与模型最高置信方向背离。

本测试锁定 _cold_value_diag 的语义（**纯诊断标注，不参与任何 gate 判定**，
Stage 5/7/8 风控阈值不变）：
  - model_top_direction：模型 1x2 最高概率方向（p_1x2 argmax）
  - direction_divergence：执行方向 ≠ 模型最高方向（1x2/让球可比；
    大小球与 1x2 方向不可比 → 恒 False）
  - long_shot：1x2 欧赔 ≥ LONG_SHOT_PRICE（隐含 ≤25%）
  - breakeven_prob：盈亏平衡概率 1/price（让球/大小球 water 换算欧赔
    口径 1+water）；prob_margin_pp：p_model − breakeven（EV 敏感性）
"""
import json

import pytest

from project_config import LONG_SHOT_PRICE
from stage7_decision.decide import _cold_value_diag, decide
from .conftest import (make_candidate, make_analysis, make_research,
                       make_football_db, NOW)


def _ana_with_p1x2(p1x2, match_id="1001"):
    ana = make_analysis(match_id)
    ana["model"] = {"p_1x2": p1x2}
    return ana


def test_lazio_style_divergent_long_shot():
    """拉齐奥 vs 曼托瓦：主胜 72% 但执行客胜 10.5 欧赔。

    EV = 0.1395×10.5−1 = +0.464 数学正确；诊断必须显式标注
    divergence + long_shot + breakeven 0.0952 + 裕度 4.43pp。
    """
    cand = make_candidate(match_id="3008774", selection="away", quote_odds=10.5,
                          ev=0.4643)
    cand["p_model"] = 0.1395
    ana = _ana_with_p1x2([0.7207, 0.1398, 0.1395], "3008774")
    d = _cold_value_diag(cand, ana, cand["executable_quote"])
    assert d["model_top_direction"] == "home"
    assert d["model_top_prob"] == pytest.approx(0.7207)
    assert d["direction_divergence"] is True
    assert d["long_shot"] is True
    assert d["breakeven_prob"] == pytest.approx(1 / 10.5, abs=1e-4)
    assert d["prob_margin_pp"] == pytest.approx(
        (0.1395 - 1 / 10.5) * 100, abs=0.01)


def test_ah_water_breakeven_decimal_conversion():
    """让球 water 0.95 → 欧赔口径 1.95 → breakeven 0.5128。"""
    cand = make_candidate(match_id="3008774", selection="away_cover",
                          market_type="ah", quote_odds=None, quote_water=0.95,
                          ev=0.1238)
    cand["p_model"] = 0.5763
    ana = _ana_with_p1x2([0.7207, 0.1398, 0.1395], "3008774")
    d = _cold_value_diag(cand, ana, cand["executable_quote"])
    assert d["direction_divergence"] is True      # 模型主胜，执行客让
    assert d["long_shot"] is False                # 非 1x2，无 long_shot 概念
    assert d["breakeven_prob"] == pytest.approx(1 / 1.95, abs=1e-4)
    assert d["prob_margin_pp"] == pytest.approx(
        (0.5763 - 1 / 1.95) * 100, abs=0.01)


def test_same_direction_no_divergence():
    """执行方向 = 模型最高方向 → divergence False。"""
    cand = make_candidate(match_id="1001", selection="home", quote_odds=1.35,
                          ev=0.10)
    cand["p_model"] = 0.72
    ana = _ana_with_p1x2([0.72, 0.14, 0.14])
    d = _cold_value_diag(cand, ana, cand["executable_quote"])
    assert d["direction_divergence"] is False
    assert d["long_shot"] is False
    assert d["breakeven_prob"] == pytest.approx(1 / 1.35, abs=1e-4)


def test_ou_never_divergent_from_1x2():
    """大小球方向与 1x2 方向不可比 → divergence 恒 False。"""
    cand = make_candidate(match_id="1001", selection="under", market_type="ou",
                          quote_odds=None, quote_water=0.97, ev=0.05)
    cand["p_model"] = 0.48
    ana = _ana_with_p1x2([0.72, 0.14, 0.14])
    d = _cold_value_diag(cand, ana, cand["executable_quote"])
    assert d["direction_divergence"] is False
    assert d["long_shot"] is False


def test_no_price_or_no_analysis_fail_open():
    """缺报价或缺分析 → 空诊断（None/False），不抛错、不误标。"""
    cand = make_candidate(match_id="1001", selection="away", quote_odds=None,
                          quote_water=None, ev=0.1)
    d = _cold_value_diag(cand, None, {})
    assert d["direction_divergence"] is False
    assert d["breakeven_prob"] is None
    assert d["prob_margin_pp"] is None
    cand2 = make_candidate(match_id="1001", selection="away", quote_odds=None,
                           quote_water=None)
    d2 = _cold_value_diag(cand2, _ana_with_p1x2([0.72, 0.14, 0.14]), {})
    assert d2["breakeven_prob"] is None


def test_long_shot_threshold_single_source():
    """LONG_SHOT_PRICE 单一来源且 = 4.0（隐含概率 ≤25%）。"""
    assert LONG_SHOT_PRICE == 4.0


def test_ledger_records_include_diagnostics(tmp_path, cfg):
    """端到端：decide() 写入 ledger 的每条记录都含冷门/背离诊断字段。"""
    cand = make_candidate(match_id="1001", selection="away", quote_odds=5.5,
                          ev=0.30)
    cand["p_model"] = 0.24
    vp = tmp_path / "value.jsonl"
    vp.write_text(json.dumps(cand, ensure_ascii=False) + "\n", encoding="utf-8")
    ap = tmp_path / "analysis.jsonl"
    ana = make_analysis("1001")
    ana["model"] = {"p_1x2": [0.60, 0.22, 0.18]}
    ap.write_text(json.dumps(ana, ensure_ascii=False) + "\n", encoding="utf-8")
    rp = tmp_path / "research.jsonl"
    rp.write_text(json.dumps(make_research("1001"), ensure_ascii=False) + "\n",
                  encoding="utf-8")
    make_football_db(cfg["football_db_path"], "1001", odds=5.5, water=0.95)
    out = tmp_path / "out"
    decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
           output_dir=out, now=NOW)
    ledger_rows = []
    with open(out / "ledger.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ledger_rows.append(json.loads(line))
    assert ledger_rows, "ledger 应有记录"
    for rec in ledger_rows:
        assert "direction_divergence" in rec
        assert "long_shot" in rec
        assert "breakeven_prob" in rec
        assert "prob_margin_pp" in rec
        assert "model_top_direction" in rec
    # 低裕度背离冷门（p 0.24 vs breakeven 1/5.5=0.1818 → 裕度 5.82pp < 8）
    # → 稳定性门槛 SKIP（用户策略：减少冷门、要稳定）
    rec = ledger_rows[0]
    assert rec["direction_divergence"] is True
    assert rec["long_shot"] is True
    assert rec["prob_margin_pp"] == pytest.approx((0.24 - 1 / 5.5) * 100, abs=0.05)
    assert rec["decision"] == "SKIP"
    assert "divergent_long_shot" in rec["reasons"]


# ── 冷门背离门槛规则（2026-08-16 用户策略"减少冷门、要稳定"） ────

from stage7_decision.rules import (CandidateContext, precheck, evaluate,
                                   DECISION_SKIP, DECISION_CANDIDATE,
                                   R_DIVERGENT_LONG_SHOT)


def _ctx(cfg, **kw):
    base = dict(ev=0.15, edge_pp=5.0, selection="away", market_type="1x2",
                league_name="英超", kickoff="2026-08-11 20:00",
                quote_timestamp="2026-08-11 11:00:00", quote_odds=10.5,
                quote_water=None, quote_line=None,
                team_n_games={"home": 12, "away": 12}, now=NOW)
    base.update(kw)
    return CandidateContext(**base)


def test_divergent_long_shot_skipped_below_margin(cfg):
    """拉齐奥场景：away 10.5 赔率、裕度 4.43pp < 8 → SKIP（稳定性门槛）。"""
    ctx = _ctx(cfg, selection="away", quote_odds=10.5, long_shot=True,
               direction_divergence=True, prob_margin_pp=4.43,
               quote_quality={"tier": 4, "outlier": False, "isolated": False})
    assert precheck(ctx, cfg) == (DECISION_SKIP, [R_DIVERGENT_LONG_SHOT])
    assert evaluate(ctx, cfg) == (DECISION_SKIP, [R_DIVERGENT_LONG_SHOT])


def test_divergent_long_shot_margin_none_skipped(cfg):
    """裕度缺失（旧产物/异常）→ 保守 SKIP（fail-closed）。"""
    ctx = _ctx(cfg, selection="away", quote_odds=8.0, long_shot=True,
               direction_divergence=True, prob_margin_pp=None)
    assert precheck(ctx, cfg) == (DECISION_SKIP, [R_DIVERGENT_LONG_SHOT])


def test_divergent_long_shot_passes_above_margin(cfg):
    """裕度 ≥8pp：模型对市场错误定价有充分信心 → 放行（保留深价值）。"""
    ctx = _ctx(cfg, selection="away", quote_odds=8.0, long_shot=True,
               direction_divergence=True, prob_margin_pp=12.0,
               quote_quality={"tier": 4, "outlier": False, "isolated": False})
    assert precheck(ctx, cfg) is None


def test_same_direction_long_shot_unaffected(cfg):
    """方向一致的高赔候选（模型最高方向就是它）→ 不受门槛影响。"""
    ctx = _ctx(cfg, selection="home", quote_odds=5.0, long_shot=True,
               direction_divergence=False, prob_margin_pp=3.0)
    assert precheck(ctx, cfg) is None


def test_diverge_non_longshot_unaffected(cfg):
    """背离但非高赔（draw 3.5）→ 维持原规则，不套冷门门槛。"""
    ctx = _ctx(cfg, selection="draw", quote_odds=3.5, long_shot=False,
               direction_divergence=True, prob_margin_pp=2.0)
    assert precheck(ctx, cfg) is None


def test_ah_ou_unaffected(cfg):
    """让球/大小球无 1x2 方向语义 → 不受门槛影响。"""
    ctx = _ctx(cfg, selection="away_cover", market_type="ah", quote_odds=None,
               quote_water=0.95, long_shot=False, direction_divergence=True,
               prob_margin_pp=2.0)
    assert precheck(ctx, cfg) is None
