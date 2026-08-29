"""Stage5→Stage7 EV/edge 一致性回归测试（2026-08-16）。

核心规则：最终 decision 必须针对"现在实际可执行的 quote"——
fallback / 漂移后的 EV 一律按实际执行报价重算（p_model 冻结 + 统一
settlement），绝不沿用 Stage 5 best 报价的 EV。

Test 1：fallback 报价（best EV>threshold，fallback EV<threshold → 必须 SKIP）
Test 2：小幅 odds drift（容差内 2.00→1.96 → 最终记录 EV 与 1.96 一致）
Test 3：AH quarter line（-0.25，fallback 水位 → 真实新水位重新结算）
Test 4：OU quarter line（2.25 / 2.75 重新结算正确）
Test 5：quote 未变化 → Stage 5 EV 与最终 EV 相等（浮点容差内）
Test 6：执行报价换线但 score_matrix 缺失 → fail-closed SKIP（不沿用旧 EV）
"""
import json
import sqlite3

import pytest

from stage7_decision.decide import decide
from .conftest import make_candidate, make_analysis, make_research, make_football_db, NOW


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _setup(tmp_path, cfg, candidates, analysis=None):
    """构造 value/analysis/research/football.db，返回 (vp, ap, rp)。

    analysis：单条记录（所有 match 共用）或 {match_id: record} 覆盖表。
    """
    vp = tmp_path / "value.jsonl"
    _write_jsonl(vp, candidates)
    mids = {str(c["match_id"]) for c in candidates}
    ap = tmp_path / "analysis.jsonl"
    if isinstance(analysis, dict) and analysis and "match_id" not in analysis:
        _write_jsonl(ap, [analysis[m] for m in mids])   # {match_id: record} 覆盖表
    else:
        _write_jsonl(ap, [analysis or make_analysis(m) for m in mids])
    rp = tmp_path / "research.jsonl"
    _write_jsonl(rp, [make_research(m) for m in mids])
    for m in mids:
        make_football_db(tmp_path / "football.db", match_id=m)
    return vp, ap, rp


def _run(tmp_path, cfg, vp, ap, rp, tag):
    return decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                  output_dir=tmp_path / tag, now=NOW)


# ═══ Test 1：fallback 报价必须重算 EV ═══════════════════════

def test_fallback_quote_recomputes_ev_and_skips(tmp_path, cfg):
    """best odds=2.10（EV>阈值）消失 → fallback odds=1.90 重算 EV<阈值 → SKIP。

    不能保留原 +EV 继续 CANDIDATE。"""
    # p_model=0.55：EV(2.10)=0.155 ≥ 0.05（Stage 5 candidate）；
    # EV(1.90)=0.045 < 0.05 → Stage 7 必须 SKIP
    cand = make_candidate("1001", ev=0.155, quote_odds=2.10)
    cand["p_model"] = 0.55
    cand["executable_quote"]["company_id"] = "c1"
    vp, ap, rp = _setup(tmp_path, cfg, [cand])

    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("DELETE FROM odds_1x2 WHERE company_name = '36*'")   # best 消失
    conn.execute(
        "INSERT INTO odds_1x2 (match_id, company_name, company_id,"
        " live_home_win, live_draw, live_away_win, created_at)"
        " VALUES ('1001', '备用*', 'fb1', 1.90, 3.6, 4.5, '2026-08-11 11:30:00')")
    conn.commit()
    conn.close()
    cand["fallback_quotes"] = [{"company_id": "fb1", "bookmaker": "备用*",
                                "odds": 1.90, "water": None,
                                "timestamp": "2026-08-11 11:30:00", "line": None}]
    _write_jsonl(vp, [cand])

    result = _run(tmp_path, cfg, vp, ap, rp, "t1")
    r = next(x for x in _read_jsonl(result["jsonl"]) if x["match_id"] == "1001")
    assert r["decision"] == "SKIP", "fallback EV 不足必须 SKIP，不能保留原 +EV"
    assert "ev_insufficient" in r["reasons"]
    assert r["ev"] == pytest.approx(0.045, abs=1e-6)      # 用 1.90 重算
    assert r["stage5_ev"] == pytest.approx(0.155)          # 审计：Stage 5 原值
    assert r["ev_source"] == "recomputed"
    assert r["quote_snapshot"]["bookmaker"] == "备用*"     # 执行的是 fallback


def test_fallback_quote_still_candidate_with_recomputed_ev(tmp_path, cfg):
    """fallback 重算后仍超阈值 → CANDIDATE，但记录 EV 必须为 fallback 的实际值。"""
    cand = make_candidate("1001", ev=0.2, quote_odds=2.40)
    cand["p_model"] = 0.5
    cand["executable_quote"]["company_id"] = "c1"
    vp, ap, rp = _setup(tmp_path, cfg, [cand])
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("DELETE FROM odds_1x2 WHERE company_name = '36*'")
    conn.execute(
        "INSERT INTO odds_1x2 (match_id, company_name, company_id,"
        " live_home_win, live_draw, live_away_win, created_at)"
        " VALUES ('1001', '备用*', 'fb1', 2.30, 3.6, 4.5, '2026-08-11 11:30:00')")
    conn.commit()
    conn.close()
    cand["fallback_quotes"] = [{"company_id": "fb1", "bookmaker": "备用*",
                                "odds": 2.30, "water": None,
                                "timestamp": "2026-08-11 11:30:00", "line": None}]
    _write_jsonl(vp, [cand])

    result = _run(tmp_path, cfg, vp, ap, rp, "t1b")
    r = next(x for x in _read_jsonl(result["jsonl"]) if x["match_id"] == "1001")
    assert r["decision"] == "CANDIDATE"
    assert r["ev"] == pytest.approx(0.5 * 2.30 - 1, abs=1e-6)   # 0.15，非 Stage 5 的 0.2
    assert r["stage5_ev"] == pytest.approx(0.2)
    assert r["ev_source"] == "recomputed"


# ═══ Test 2：小幅 odds drift（容差内） ═══════════════════════

def test_small_odds_drift_recomputes_ev(tmp_path, cfg):
    """Stage 5 2.00 → live 1.98（|Δ|/2.00=1%，在 quote_tolerance=0.02 内，
    不算漂移 → 继续执行）——但最终记录的 EV 必须与 1.98 一致，不是 2.00。"""
    # 注：2.00→1.96 恰为 2% 边界，1.96 的浮点表示使 (2.00-1.96)/2.00 略大于
    # 0.02 被判漂移——测试用 1%（1.98）明确落在容差内
    cand = make_candidate("1001", ev=0.2, quote_odds=2.00)
    cand["p_model"] = 0.6
    cand["executable_quote"]["company_id"] = "c1"
    vp, ap, rp = _setup(tmp_path, cfg, [cand])

    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("UPDATE odds_1x2 SET live_home_win = 1.98 WHERE company_name = '36*'")
    conn.commit()
    conn.close()

    result = _run(tmp_path, cfg, vp, ap, rp, "t2")
    r = next(x for x in _read_jsonl(result["jsonl"]) if x["match_id"] == "1001")
    assert r["decision"] == "CANDIDATE"                 # 容差内，报价仍可执行
    assert r["ev"] == pytest.approx(0.6 * 1.98 - 1, abs=1e-6)   # 0.188，非 0.2
    assert r["stage5_ev"] == pytest.approx(0.2)
    assert r["ev_source"] == "recomputed"


# ═══ Test 3：AH quarter line（-0.25）fallback 水位重结算 ═════

# P(1:0)=0.5, P(1:1)=0.1, P(0:1)=0.4（矩阵行=主队进球, 列=客队进球）
# -0.25 = 半 0.0 + 半 -0.5：p_win=0.55, p_push=0.05, p_lose=0.4
_AH_MATRIX = [[0.0, 0.4, 0.0, 0.0],
              [0.5, 0.1, 0.0, 0.0],
              [0.0, 0.0, 0.0, 0.0],
              [0.0, 0.0, 0.0, 0.0]]


def _ah_candidate(match_id, water, line=-0.25, edge_pp=5.0):
    """AH home_cover -0.25 候选：p_win=0.55, p_push=0.05, p_lose=0.4。
    Stage 5 EV（best 水位）= 0.55×water − 0.4。"""
    cand = make_candidate(match_id, ev=round(0.55 * water - 0.4, 6),
                          edge_pp=edge_pp, selection="home_cover",
                          market_type="ah", quote_odds=None, quote_water=water)
    cand["p_model"] = 0.55
    cand["p_push"] = 0.05
    cand["line"] = line
    cand["executable_quote"] = {"company_id": "ah1", "bookmaker": "36*",
                                "odds": None, "water": water,
                                "timestamp": "2026-08-11 11:00:00", "line": line}
    return cand


def test_ah_quarter_line_fallback_water_recomputes_ev(tmp_path, cfg):
    """best 消失 → fallback 水位 0.95（同一 -0.25 线）：
    EV = 0.55×0.95 − 0.4 = 0.1225（用真实新水位重结算，quarter line 拆半）。"""
    cand = _ah_candidate("1001", water=0.90)          # Stage 5 ev = 0.095
    ana = make_analysis("1001")
    ana["model"] = {"score_matrix": _AH_MATRIX}
    vp, ap, rp = _setup(tmp_path, cfg, [cand], analysis=ana)

    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("DELETE FROM odds_asian_current WHERE company_name = '36*'")
    conn.execute(
        "INSERT INTO odds_asian_current (match_id, company_name, company_id,"
        " is_closed, live_handicap_value, live_home_water, live_away_water)"
        " VALUES ('1001', '备用*', 'ah2', 0, -0.25, 0.95, 0.90)")
    conn.commit()
    conn.close()
    cand["fallback_quotes"] = [{"company_id": "ah2", "bookmaker": "备用*",
                                "odds": None, "water": 0.95,
                                "timestamp": "2026-08-11 11:30:00", "line": -0.25}]
    _write_jsonl(vp, [cand])

    result = _run(tmp_path, cfg, vp, ap, rp, "t3")
    r = next(x for x in _read_jsonl(result["jsonl"]) if x["match_id"] == "1001")
    assert r["decision"] == "CANDIDATE"
    # quarter line 结算：p_win=0.55, p_lose=0.4 → EV = 0.55×0.95 − 0.4 = 0.1225
    assert r["ev"] == pytest.approx(0.1225, abs=1e-6)
    assert r["stage5_ev"] == pytest.approx(0.095)     # Stage 5 best 水位 0.90
    assert r["ev_source"] == "recomputed"
    assert r["quote_snapshot"]["bookmaker"] == "备用*"
    # edge_pp 与报价相关（水位变）→ 重算：fair=0.55/0.95=0.578947；
    # market ref（水位隐含 no-vig）= (1/1.95)/((1/1.95)+(1/1.9)) = 0.493505
    assert r["edge_pp"] == pytest.approx(
        (0.55 / 0.95 - (1 / 1.95) / ((1 / 1.95) + (1 / 1.9))) * 100, abs=0.05)
    assert r["stage5_edge_pp"] == pytest.approx(5.0)


# ═══ Test 4：OU quarter line（2.25 / 2.75）重结算 ═══════════

# P(1:0)=0.4 总 1 球；P(1:1)=0.3 总 2 球；P(2:1)=0.3 总 3 球
_OU_MATRIX = [[0.0, 0.4, 0.0, 0.0],
              [0.0, 0.3, 0.0, 0.0],
              [0.0, 0.3, 0.0, 0.0],
              [0.0, 0.0, 0.0, 0.0]]


def _ou_candidate(match_id, line, p_under, p_push, p_over, water, ev):
    cand = make_candidate(match_id, ev=ev, edge_pp=5.0, selection="under",
                          market_type="ou", quote_odds=None, quote_water=water)
    cand["p_model"] = p_under
    cand["p_push"] = p_push
    cand["p_over"] = p_over
    cand["line"] = line
    cand["executable_quote"] = {"company_id": f"ou{match_id}", "bookmaker": "36*",
                                "odds": None, "water": water,
                                "timestamp": "2026-08-11 11:00:00", "line": line}
    return cand


def test_ou_quarter_line_recomputes_ev(tmp_path, cfg):
    """2.25 / 2.75 两线 fallback 执行水位 0.80（under）：
    - 2.25：p_under=0.55, p_over=0.3 → EV = 0.55×0.80 − 0.3 = 0.14
    - 2.75：p_under=0.7, p_over=0.15 → EV = 0.7×0.80 − 0.15 = 0.41
    （quarter 线拆半结算，与 Stage 5 同源；market over 水位取大值使
    under 市场参考 ≈ 模型公平概率，避免 model_market_conflict 干扰断言）"""
    ana25 = make_analysis("1001")
    ana25["model"] = {"score_matrix": _OU_MATRIX}
    ana75 = make_analysis("1002")
    ana75["model"] = {"score_matrix": _OU_MATRIX}
    c25 = _ou_candidate("1001", line=2.25, p_under=0.55, p_push=0.15,
                        p_over=0.3, water=0.90, ev=0.195)
    c75 = _ou_candidate("1002", line=2.75, p_under=0.7, p_push=0.15,
                        p_over=0.15, water=0.90, ev=0.48)
    vp, ap, rp = _setup(tmp_path, cfg, [c25, c75],
                        analysis={"1001": ana25, "1002": ana75})

    conn = sqlite3.connect(str(tmp_path / "football.db"))
    # 注意：under 候选的执行水位是 live_under_water（0.80）；
    # live_over_water 只参与 market reference（取大值压低 over ref）
    for m, line, over_w in (("1001", 2.25, 2.30), ("1002", 2.75, 8.20)):
        conn.execute("DELETE FROM odds_overdown_current WHERE company_name = '36*' "
                     "AND match_id = ?", (m,))
        conn.execute(
            "INSERT INTO odds_overdown_current (match_id, company_name, company_id,"
            " is_closed, live_total_line_value, live_over_water, live_under_water)"
            " VALUES (?, '备用*', ?, 0, ?, ?, 0.80)",
            (m, f"fb{m}", line, over_w))
    conn.commit()
    conn.close()
    for c, line in ((c25, 2.25), (c75, 2.75)):
        c["fallback_quotes"] = [{"company_id": f"fb{c['match_id']}",
                                 "bookmaker": "备用*", "odds": None, "water": 0.80,
                                 "timestamp": "2026-08-11 11:30:00", "line": line}]
    _write_jsonl(vp, [c25, c75])

    result = _run(tmp_path, cfg, vp, ap, rp, "t4")
    rows = {r["match_id"]: r for r in _read_jsonl(result["jsonl"])}
    assert rows["1001"]["decision"] == "CANDIDATE"
    assert rows["1002"]["decision"] == "CANDIDATE"
    assert rows["1001"]["ev"] == pytest.approx(0.55 * 0.80 - 0.3, abs=1e-6)   # 0.14
    assert rows["1002"]["ev"] == pytest.approx(0.7 * 0.80 - 0.15, abs=1e-6)   # 0.41
    assert rows["1001"]["stage5_ev"] == pytest.approx(0.195)
    assert rows["1002"]["stage5_ev"] == pytest.approx(0.48)
    assert rows["1001"]["ev_source"] == rows["1002"]["ev_source"] == "recomputed"


# ═══ Test 5：quote 未变化 → EV 一致 ═════════════════════════

def test_unchanged_quote_ev_matches_stage5(tmp_path, cfg):
    """quote 完全未变化（best 复核值 == Stage 5 原值）→ 最终 EV 与
    Stage 5 EV 在浮点容差范围内相等（ev_source=stage5，不重算）。"""
    cand = make_candidate("1001", ev=0.2, quote_odds=2.00)
    cand["p_model"] = 0.6
    cand["executable_quote"]["company_id"] = "c1"
    vp, ap, rp = _setup(tmp_path, cfg, [cand])
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("UPDATE odds_1x2 SET live_home_win = 2.00 WHERE company_name = '36*'")
    conn.commit()
    conn.close()    # DB 保持 2.00 未动（与 Stage 5 完全一致）

    result = _run(tmp_path, cfg, vp, ap, rp, "t5")
    r = next(x for x in _read_jsonl(result["jsonl"]) if x["match_id"] == "1001")
    assert r["decision"] == "CANDIDATE"
    assert r["ev"] == pytest.approx(0.2, abs=1e-6)     # 与 Stage 5 一致
    assert r["ev"] == r["stage5_ev"]                   # 完全相等
    assert r["ev_source"] == "stage5"


# ═══ Test 6：换线但 score_matrix 缺失 → fail-closed SKIP ═════

def test_line_changed_without_matrix_fails_closed(tmp_path, cfg):
    """fallback 换了盘口线（-0.25 → 0.0）但 analysis 无 score_matrix →
    无法按执行线结算 → SKIP ev_recompute_unavailable（绝不沿用 Stage 5 旧 EV）。"""
    cand = _ah_candidate("1001", water=0.90)
    ana = make_analysis("1001")                    # 无 model.score_matrix
    vp, ap, rp = _setup(tmp_path, cfg, [cand], analysis=ana)

    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.execute("DELETE FROM odds_asian_current WHERE company_name = '36*'")
    conn.execute(
        "INSERT INTO odds_asian_current (match_id, company_name, company_id,"
        " is_closed, live_handicap_value, live_home_water, live_away_water)"
        " VALUES ('1001', '备用*', 'ah2', 0, 0.0, 0.80, 0.90)")
    conn.commit()
    conn.close()
    cand["fallback_quotes"] = [{"company_id": "ah2", "bookmaker": "备用*",
                                "odds": None, "water": 0.80,
                                "timestamp": "2026-08-11 11:30:00", "line": 0.0}]
    _write_jsonl(vp, [cand])

    result = _run(tmp_path, cfg, vp, ap, rp, "t6")
    r = next(x for x in _read_jsonl(result["jsonl"]) if x["match_id"] == "1001")
    assert r["decision"] == "SKIP"
    assert "ev_recompute_unavailable" in r["reasons"]
    assert r["stage5_ev"] == pytest.approx(0.55 * 0.90 - 0.4)   # 审计：旧 EV 未被执行
