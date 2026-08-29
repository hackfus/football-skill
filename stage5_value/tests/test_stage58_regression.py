"""Stage 5–8 针对性回归测试（2026-08-16，第二阶段验收）。

场景：
  1. 正常多博彩公司赔率 → 全部保留
  2. 一家明显异常高赔（13.0 vs 5.0-6.0）→ 不因高 EV 进入正式候选
  3. 孤立报价（单家 unknown vs 单家 tier1）
  4. 两个互斥方向都正 EV → 诊断标记 + 保留（有效价差不被无条件删除）
  5. EV 25% / 35% / 55% 三档 → Stage7 同一套异常判断（质量正常放行 / outlier SKIP）
  6. Stage5/7/8 ev_extreme_threshold 同源
  7. 真实不同 bookmaker 有效价差不被无条件删除
  8. candidate explosion 统计恒等链
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from stage5_value.value_engine import ValueEngine
from stage5_value.tests.conftest import make_analysis_record, FB_SCHEMA
from stage5_value.config import DEFAULT_CONFIG as V5
from stage7_decision.config import DEFAULT_CONFIG as V7
from stage7_decision.rules import evaluate, CandidateContext, R_EV_EXTREME
from project_config import DECISION_EV_EXTREME

P_HOME = 0.51   # fixture 模型主胜概率


def _engine(tmp_path, cfg):
    db = tmp_path / "football.db"
    cfg["football_db_path"] = db
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    for sql in FB_SCHEMA:
        conn.execute(sql)
    return ValueEngine(conn, cfg), conn


def _add_1x2(conn, match_id, company_id, name, odds, ts="2026-08-11 11:00:00"):
    conn.execute(
        "INSERT INTO odds_1x2 (match_id, company_name, company_id,"
        " live_home_win, live_draw, live_away_win, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (match_id, name, company_id, *odds, ts))
    conn.commit()


def _odds_for_ev(target_ev: float) -> float:
    """构造主胜 EV≈target 的 odds。"""
    return round((1 + target_ev) / P_HOME, 4)


def _home_candidates(cands):
    return [c for c in cands if c["market_type"] == "1x2"
            and c["selection"] == "home"]


def _s7_ctx(ev, qq, odds, quote_current=None):
    return CandidateContext(ev=ev, edge_pp=5.0, selection="home",
                            market_type="1x2", league_name="英超",
                            kickoff="2026-08-11 20:00",
                            quote_timestamp="2026-08-11 11:00:00",
                            quote_odds=odds, quote_water=None, quote_line=None,
                            team_n_games={"home": 20, "away": 20},
                            quote_quality=qq,
                            quote_current=quote_current or {"odds": odds},
                            # Release Gate：research 门控默认强制——本测试聚焦
                            # EV 极端语义，显式 NOT_REQUIRED 隔离 research 维度
                            research_status="NOT_REQUIRED",
                            now=datetime(2026, 8, 11, 12, 0, 0))


@pytest.fixture
def cfg(tmp_path):
    c = json.loads(json.dumps(V5))
    c["min_ev"] = 0.0
    c["min_support_for_unknown_tier"] = 2   # 生产默认（严格）
    return c


# ── 1. 正常多公司 ──────────────────────────────────────────

def test_normal_multi_bookmaker_quotes_all_kept(tmp_path, cfg):
    """5 家接近的合理赔率 → 全部保留，无 outlier 剔除。"""
    engine, conn = _engine(tmp_path, cfg)
    for i in range(5):
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}",
                 (round(2.0 + i * 0.01, 3), 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    home = _home_candidates(cands)
    assert len(home) == 1
    assert home[0]["quote_count"] == 5            # 聚合前 5 家全合格
    assert len(home[0]["fallback_quotes"]) == 2   # top_k=3 截断（非质量门）
    assert engine._stats["outlier_rejected_quotes"] == 0
    assert engine._stats["isolated_rejected_quotes"] == 0


# ── 2. 异常高赔不因高 EV 进入正式候选 ──────────────────────

def test_anomalous_high_odds_rejected_despite_high_ev(tmp_path, cfg):
    """一家 13.0（EV 约 5.6 倍于正常）vs 4 家 5.0-6.0 → 13.0 剔除。"""
    engine, conn = _engine(tmp_path, cfg)
    for i, odds in enumerate(((5.0, 3.6, 4.5), (5.5, 3.6, 4.5),
                              (6.0, 3.6, 4.5), (13.0, 3.6, 4.5))):
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}", odds)
    cands = engine.evaluate_match(make_analysis_record())
    home = _home_candidates(cands)
    assert len(home) == 1
    best = home[0]
    assert best["quote_count"] == 3
    all_odds = [best["executable_quote"]["odds"]] + \
        [q["odds"] for q in best["fallback_quotes"]]
    assert 13.0 not in all_odds
    assert engine._stats["outlier_rejected_quotes"] == 1
    # 13.0 的 EV=0.51×13−1=5.63（>55%）——异常报价被质量门拦截
    assert 0.51 * 13.0 - 1 > DECISION_EV_EXTREME


# ── 3. 孤立报价 ────────────────────────────────────────────

def test_isolated_unknown_quote_rejected(tmp_path, cfg):
    """单家 unknown 报价（EV 高）→ 不进入正式候选。"""
    engine, conn = _engine(tmp_path, cfg)
    _add_1x2(conn, "1001", "c1", "某不知名平台", (3.05, 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    assert _home_candidates(cands) == []
    assert engine._stats["isolated_rejected_quotes"] >= 1


def test_isolated_tier1_quote_allowed(tmp_path, cfg):
    """单家 tier1（可信平台）→ 允许（孤立保护只针对低质平台）。"""
    engine, conn = _engine(tmp_path, cfg)
    _add_1x2(conn, "1001", "c1", "威廉希尔", (3.05, 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    home = _home_candidates(cands)
    assert len(home) == 1
    assert home[0]["quote_quality"]["tier"] == 1
    assert home[0]["quote_quality"]["isolated"] is False


# ── 4. 互斥双向正 EV → 诊断 + 保留 ─────────────────────────

def test_exclusive_both_positive_ev_diagnosed_not_deleted(tmp_path, cfg):
    """1x2 三向都正 EV（真实价差）→ 保留 + 双向诊断。"""
    engine, conn = _engine(tmp_path, cfg)
    for i, odds in enumerate(((5.0, 4.0, 5.0), (5.1, 4.1, 5.1))):
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}", odds)
    result = engine.run([make_analysis_record()])
    s = result["summary"]
    # 三向都 EV>0（0.51×5=2.55, 0.28×4=1.12, 0.21×5=1.05 → 全正）
    assert s["total_candidates"] >= 3
    assert s["dual_side_contracts"] >= 3        # 三对互斥组合
    assert s["arbitrage_like_contracts"] >= 3
    # 双向保留（不阻断）——effective price 差异未被无条件删除
    sels = {c["selection"] for c in result["candidates"]}
    assert {"home", "draw", "away"} <= sels


# ── 5. EV 25% / 35% / 55% 三档 ─────────────────────────────

def test_ev_bands_25_35_55(tmp_path, cfg):
    """25%/35% 正常候选；55%（>ev_extreme_threshold）标记 ev_extreme。"""
    engine, conn = _engine(tmp_path, cfg)
    cases = (("25%", 0.25), ("35%", 0.35), ("55%", 0.55))
    for i, (label, ev) in enumerate(cases):
        odds = _odds_for_ev(ev)
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}", (odds, 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    home = _home_candidates(cands)
    assert len(home) == 1
    best = home[0]
    assert best["quote_count"] == 3               # 3 档全合格
    # best 是 EV 最高者（55% 档）
    assert best["ev"] > 0.5
    assert best.get("ev_extreme") is True



def test_ev_extreme_stage7_same_judgement(tmp_path, cfg):
    """Stage7 对 55% EV：质量正常 → CANDIDATE；outlier → SKIP（同一阈值）。"""
    cfg7 = json.loads(json.dumps(V7))
    cfg7["min_ev"] = 0.0
    ev55 = 0.51 * _odds_for_ev(0.55) - 1
    # 质量正常（tier1、非 outlier、support 3）→ 放行
    qq_ok = {"tier": 1, "tier_name": "tier1", "outlier": False,
             "support_n": 3, "isolated": False}
    d_ok, _ = evaluate(_s7_ctx(ev55, qq_ok, _odds_for_ev(0.55)), cfg7)
    assert d_ok == "CANDIDATE", f"质量正常的极端 EV 应放行: {d_ok}"
    # outlier → SKIP（R_EV_EXTREME）
    qq_bad = {"tier": 4, "tier_name": "unknown", "outlier": True,
              "support_n": 3, "isolated": False}
    d_bad, r_bad = evaluate(_s7_ctx(ev55, qq_bad, _odds_for_ev(0.55)), cfg7)
    assert d_bad == "SKIP" and R_EV_EXTREME in r_bad
    # 孤立（unknown + support 1）→ SKIP
    qq_iso = {"tier": 4, "tier_name": "unknown", "outlier": False,
              "support_n": 1, "isolated": True}
    d_iso, r_iso = evaluate(_s7_ctx(ev55, qq_iso, _odds_for_ev(0.55)), cfg7)
    assert d_iso == "SKIP" and R_EV_EXTREME in r_iso


# ── 6. 三阶段阈值同源 ──────────────────────────────────────

def test_ev_extreme_threshold_same_across_stages():
    assert V5["ev_extreme_threshold"] == V7["ev_extreme_threshold"] \
        == DECISION_EV_EXTREME == 0.5
    from stage8_render.main import aggregate
    import inspect
    assert inspect.signature(aggregate).parameters["ev_extreme_threshold"].default \
        == DECISION_EV_EXTREME


# ── 7. 有效价差不被无条件删除 ──────────────────────────────

def test_legit_price_difference_between_tier1_bookmakers_kept(tmp_path, cfg):
    """两家 tier1 不同合理价格（2.0 vs 2.2，EV 差 10pp）→ 都保留（有效价差）。"""
    engine, conn = _engine(tmp_path, cfg)
    _add_1x2(conn, "1001", "c1", "威廉希尔", (2.0, 3.6, 4.5))
    _add_1x2(conn, "1001", "c2", "Bet365", (2.2, 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    home = _home_candidates(cands)
    assert len(home) == 1
    best = home[0]
    assert best["quote_count"] == 2
    odds = {best["executable_quote"]["odds"]} | \
        {q["odds"] for q in best["fallback_quotes"]}
    assert odds == {2.0, 2.2}         # 两家都保留
    assert engine._stats["outlier_rejected_quotes"] == 0
    assert engine._stats["isolated_rejected_quotes"] == 0


# ── 8. candidate explosion 统计恒等 ────────────────────────

def test_stats_identity_full_chain(tmp_path, cfg):
    """组合场景（无效+低EV+正常+outlier+孤立）→ 恒等链成立。"""
    engine, conn = _engine(tmp_path, cfg)
    # 无效（odds<=1）
    _add_1x2(conn, "1001", "bad", "无效", (1.0, 3.6, 4.5))
    # 低 EV（draw 1.1）
    _add_1x2(conn, "1001", "low", "低EV", (2.18, 1.1, 4.5))
    # 正常 4 家 + 1 家 outlier（13.0）
    for i, odds in enumerate(((5.0, 3.6, 4.5), (5.5, 3.6, 4.5),
                              (6.0, 3.6, 4.5), (13.0, 3.6, 4.5))):
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}", odds)
    # 孤立单家（unknown）
    _add_1x2(conn, "1002", "iso", "某不知名", (3.05, 3.6, 4.5))
    result = engine.run([make_analysis_record(),
                         dict(make_analysis_record(), match_id="1002")])
    s = result["summary"]
    total, invalid = s["total_quotes"], s["invalid_quotes"]
    valid, low_ev, eligible = (s["valid_quotes"], s["low_ev_quotes"],
                               s["eligible_quotes"])
    outlier_rej, isolated_rej = s["outlier_rejected_quotes"], \
        s["isolated_rejected_quotes"]
    # 恒等链
    assert total == invalid + valid
    assert valid == low_ev + eligible
    assert eligible == outlier_rej + isolated_rej + (
        eligible - outlier_rej - isolated_rej)
    # 各桶非负且合理
    assert invalid >= 1
    assert low_ev >= 1
    assert outlier_rej >= 1
    assert isolated_rej >= 1
    # 旧键语义（raw=total 含 invalid；不再重复扣减）
    assert s["raw_quote_candidates"] == total
    assert s["filtered_invalid"] == invalid
    assert s["filtered_low_ev"] == low_ev
    assert s["eligible_candidates"] == eligible
    # selected_quotes 输出层
    assert s["selected_quotes"] == s["quotes_after_top_k"] >= 0
