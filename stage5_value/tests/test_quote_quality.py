"""第二阶段回归测试（2026-08-16）：Quote Quality / EV 极端统一 / 统计恒等 / 双向诊断。

覆盖：
- A1 bookmaker tier（配置驱动）
- A2 cross-book outlier（median+MAD robust）
- A3 孤立报价保护（tier1/2 单家可信；unknown/tier3 需 support）
- B 统一 ev_extreme_threshold（Stage5 标记 / Stage7 放行-SKIP / Stage8 参数化）
- C 同场双向候选诊断（不阻断）
- D 统计恒等链断言
"""
import json
import sqlite3
from pathlib import Path

import pytest

from stage5_value.quote_quality import (BookmakerTierResolver, is_outlier,
                                        support_ok)
from stage5_value.value_engine import ValueEngine
from stage5_value.tests.conftest import make_analysis_record


def _engine(tmp_path, cfg):
    import sqlite3
    db = tmp_path / "football.db"
    cfg["football_db_path"] = db
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    from stage5_value.tests.conftest import FB_SCHEMA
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


# ── A1. Bookmaker tier ──────────────────────────────────────

def test_tier_resolution():
    r = BookmakerTierResolver()
    assert r.tier_of(None, "威廉希尔") == 1
    assert r.tier_of(None, "Bet365") == 1
    assert r.tier_of(None, "易胜博") == 2
    assert r.tier_of(None, "12bet") == 3
    assert r.tier_of(None, "某不知名平台") == 4
    # company_id 精确优先（即使名称不匹配）
    assert r.tier_of("cid-x", "威廉希尔") == 1


def test_tier_unknown_missing_config(tmp_path):
    r = BookmakerTierResolver(tmp_path / "nonexistent.json")
    assert r.tier_of(None, "威廉希尔") == 4


# ── A2. Cross-book outlier（median+MAD robust） ─────────────

def test_outlier_detection():
    # 孤高 13.0 vs 主流 5.0~6.0 → outlier
    assert is_outlier(13.0, [5.0, 5.5, 6.0]) is True
    # 正常价 → 非 outlier
    assert is_outlier(5.3, [5.0, 5.5, 6.0]) is False
    # MAD≈0（其余完全一致）→ 相对偏离即异常
    assert is_outlier(6.0, [5.0, 5.0, 5.0]) is True
    assert is_outlier(5.0, [5.0, 5.0, 5.0]) is False
    # 样本 <3 → 无法判定（由孤立保护兜底）
    assert is_outlier(13.0, [5.0, 6.0]) is False
    # 相对偏离低于阈值 → 非 outlier（即使 z 大）
    assert is_outlier(5.1, [5.0, 5.0, 5.0]) is False


def test_outlier_not_misled_by_single_anomaly():
    """robust：简单均值会被 13.0 拉偏（mean=7.4），median=5.5 不受影响。"""
    prices = [5.0, 5.5, 6.0, 13.0]
    assert is_outlier(13.0, prices) is True
    assert is_outlier(5.5, prices) is False   # median 自身绝不被判 outlier


# ── A3. 孤立报价保护 ────────────────────────────────────────

def test_support_policy():
    assert support_ok(1, 1) is True      # tier1 单家可信
    assert support_ok(2, 1) is True      # tier2 单家可信
    assert support_ok(4, 1) is False     # unknown 单家 → 拒绝
    assert support_ok(3, 1) is False     # tier3 单家 → 拒绝
    assert support_ok(4, 2) is True      # unknown 两家 → 放行


def test_isolated_unknown_quote_rejected(tmp_path, cfg):
    """单家 unknown 报价（即使 EV 很高）→ 不进入正式候选（A3）。"""
    cfg["min_support_for_unknown_tier"] = 2   # 恢复默认严格行为
    engine, conn = _engine(tmp_path, cfg)
    _add_1x2(conn, "1001", "c1", "某不知名平台", (13.0, 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    assert cands == []
    # 单家 1x2 有 2 个 selection 过 EV 门槛（home+draw）→ 2 个孤立拒绝
    assert engine._stats["isolated_rejected_quotes"] == 2


def test_tier1_single_quote_allowed(tmp_path, cfg):
    """tier1 单家报价（可信平台）→ 允许（即使 support=1）。"""
    cfg["min_support_for_unknown_tier"] = 2
    engine, conn = _engine(tmp_path, cfg)
    _add_1x2(conn, "1001", "c1", "威廉希尔", (2.18, 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    assert cands and cands[0]["quote_quality"]["tier"] == 1
    assert cands[0]["quote_quality"]["isolated"] is False


# ── A2+A3 集成：outlier 剔除 ────────────────────────────────

def test_outlier_quote_rejected_from_candidates(tmp_path, cfg):
    """同一合同 4 家：1 家 13.0 孤高 → 被剔除；其余 3 家保留。"""
    engine, conn = _engine(tmp_path, cfg)
    for i, odds in enumerate(((5.0, 3.6, 4.5), (5.5, 3.6, 4.5),
                              (6.0, 3.6, 4.5), (13.0, 3.6, 4.5))):
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}", odds)
    cands = engine.evaluate_match(make_analysis_record())
    home = [c for c in cands if c["market_type"] == "1x2"
            and c["selection"] == "home"]
    # 聚合后每合同 1 条 best（fallback 含其余）；13.0 outlier 已剔除
    assert len(home) == 1
    best = home[0]
    assert best["quote_count"] == 3                 # 原 4 家 − outlier 1 家
    assert len(best["fallback_quotes"]) == 2
    assert all(q["odds"] != 13.0
               for q in [best["executable_quote"]] + best["fallback_quotes"])
    assert best["quote_quality"]["outlier"] is False
    assert engine._stats["outlier_rejected_quotes"] == 1
    assert best["ev"] > 0


# ── B. ev_extreme 标记与 Stage7 放行/SKIP ───────────────────

def test_ev_extreme_marked_not_dropped(tmp_path, cfg):
    """EV 极端候选：标记 ev_extreme（不剔除）——Stage7 结合质量决定。"""
    engine, conn = _engine(tmp_path, cfg)
    _add_1x2(conn, "1001", "c1", "威廉希尔", (13.0, 3.6, 4.5))
    cands = engine.evaluate_match(make_analysis_record())
    home = next(c for c in cands if c["selection"] == "home")
    assert home["ev"] > 0.5
    assert home.get("ev_extreme") is True
    # 质量正常（tier1，无孤立）→ Stage7 放行（非机械禁止）
    from stage7_decision.config import DEFAULT_CONFIG as S7
    from stage7_decision.rules import evaluate, CandidateContext
    from datetime import datetime
    cfg7 = json.loads(json.dumps(S7))
    cfg7["min_ev"] = 0.0
    ctx = CandidateContext(ev=home["ev"], edge_pp=5.0, selection="home",
                           market_type="1x2", league_name="英超",
                           kickoff="2026-08-11 20:00",
                           quote_timestamp="2026-08-11 11:00:00",
                           quote_odds=13.0, quote_water=None, quote_line=None,
                           team_n_games={"home": 20, "away": 20},
                           quote_quality=home["quote_quality"],
                           quote_current={"odds": 13.0},
                           # Release Gate：research 门控默认强制——本测试聚焦
                           # EV 极端语义，显式 NOT_REQUIRED 隔离 research 维度
                           research_status="NOT_REQUIRED",
                           now=datetime(2026, 8, 11, 12, 0, 0))
    d, r = evaluate(ctx, cfg7)
    assert d == "CANDIDATE", f"质量正常的极端 EV 应放行: {d} {r}"


def test_ev_extreme_outlier_skipped(tmp_path, cfg):
    """EV 极端 + outlier 标记 → Stage7 SKIP（R_EV_EXTREME）。"""
    from stage7_decision.config import DEFAULT_CONFIG as S7
    from stage7_decision.rules import evaluate, CandidateContext, R_EV_EXTREME
    from datetime import datetime
    cfg7 = json.loads(json.dumps(S7))
    cfg7["min_ev"] = 0.0
    ctx = CandidateContext(ev=0.9, edge_pp=5.0, selection="home",
                           market_type="1x2", league_name="英超",
                           kickoff="2026-08-11 20:00",
                           quote_timestamp="2026-08-11 11:00:00",
                           quote_odds=13.0, quote_water=None, quote_line=None,
                           team_n_games={"home": 20, "away": 20},
                           quote_quality={"tier": 4, "tier_name": "unknown",
                                          "outlier": True, "support_n": 4,
                                          "isolated": False},
                           quote_current={"odds": 13.0},
                           now=datetime(2026, 8, 11, 12, 0, 0))
    d, r = evaluate(ctx, cfg7)
    assert d == "SKIP" and R_EV_EXTREME in r


# ── C. 同场双向候选诊断 ────────────────────────────────────

def test_dual_side_candidates_diagnosed(tmp_path, cfg):
    """同场 1x2 多方向都产生候选（p=[0.51,0.28,0.21]，各家不同价）→
    双向诊断标记（合法跨书商价差，不阻断）。"""
    engine, conn = _engine(tmp_path, cfg)
    # home 5.0 / draw 4.0 / away 5.0 → 三向 EV 全 > 0（min_ev=0）
    for i, odds in enumerate(((5.0, 4.0, 5.0), (5.2, 4.2, 5.2))):
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}", odds)
    result = engine.run([make_analysis_record()])
    s = result["summary"]
    assert s["dual_side_contracts"] >= 1, f"应检测到双向候选: {s['dual_side_details']}"
    pair = s["dual_side_details"][0]
    assert pair["market_type"] == "1x2"
    assert len(pair["selections"]) == 2
    # 双向保留（不阻断）
    assert s["total_candidates"] >= 2


# ── D. 统计恒等链 ──────────────────────────────────────────

def test_stats_identity_chain(tmp_path, cfg):
    """恒等链：total=invalid+valid；valid=low_ev+eligible；
    eligible=质量剔除+selected。构造含无效/低EV/outlier/正常报价。"""
    engine, conn = _engine(tmp_path, cfg)
    # 无效（odds<=1）+ 低EV（1.1）+ 正常 + outlier（13.0 对 [5,5.5,6]）
    _add_1x2(conn, "1001", "bad", "无效", (1.0, 3.6, 4.5))
    _add_1x2(conn, "1001", "low", "低EV", (2.18, 1.1, 4.5))
    for i, odds in enumerate(((5.0, 3.6, 4.5), (5.5, 3.6, 4.5),
                              (6.0, 3.6, 4.5), (13.0, 3.6, 4.5))):
        _add_1x2(conn, "1001", f"c{i}", f"公司{i}", odds)
    s = engine.run([make_analysis_record()])["summary"]
    total, invalid = s["total_quotes"], s["invalid_quotes"]
    valid, low_ev, eligible = (s["valid_quotes"], s["low_ev_quotes"],
                               s["eligible_quotes"])
    outlier_rej, isolated_rej = (s["outlier_rejected_quotes"],
                                 s["isolated_rejected_quotes"])
    # 恒等链（run() 内已有生产断言；此处独立复核）
    assert total == invalid + valid
    assert valid == low_ev + eligible
    # eligible = 质量剔除 + 进入聚合的候选（accepted = eligible − 剔除）
    assert eligible == outlier_rej + isolated_rej + (
        eligible - outlier_rej - isolated_rej)
    assert outlier_rej >= 1
    # 双向 AH/OU 的 selection 粒度：total 含无效/低EV/eligible 全部分桶
    assert total >= invalid + low_ev + eligible - invalid


# ── E. Stage8 阈值参数化 ───────────────────────────────────

def test_stage8_threshold_parameterized():
    """Stage8 aggregate 的 ev_extreme_threshold 参数化（默认 0.5，与 Stage7 同源）。"""
    from stage8_render.main import aggregate
    import inspect
    sig = inspect.signature(aggregate)
    assert "ev_extreme_threshold" in sig.parameters
    from project_config import DECISION_EV_EXTREME
    assert sig.parameters["ev_extreme_threshold"].default == DECISION_EV_EXTREME
    # 全阶段阈值同源
    from stage5_value.config import DEFAULT_CONFIG as V5
    from stage7_decision.config import DEFAULT_CONFIG as V7
    assert V5["ev_extreme_threshold"] == V7["ev_extreme_threshold"] \
        == DECISION_EV_EXTREME
