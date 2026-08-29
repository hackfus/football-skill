"""Stage 8 纯展示层测试（2026-08-18 架构重构）。

Renderer 只能读取量化唯一真相源（base_score/base_stars/score_components/
research_annotation），禁止重算；HTML 与 JSON 必须一致。

覆盖（本阶段 10 项）：
  Test 1  三星 + research completed → ★★★ + 联网：已完成
  Test 2  三星 + research failed → ★★★ + 联网：搜索失败（评级不随联网变）
  Test 3  三星 + research NOT_REQUIRED → 监控 warning（异常）
  Test 4  二星 priority + completed → 展示正确
  Test 5  二星 non-priority + not required → 展示正确
  Test 6  SKIP + not required → 不展示；SKIP 被联网 → 监控 error
  Test 7  JSON → HTML stars 一致性
  Test 8  JSON → HTML odds 一致性
  Test 9  Renderer 不得调用 scoring 函数（AST 检查）
  Test 10 修改 research 内容不得改变显示星级
"""
import ast
import json
import pathlib

import pytest

from stage8_render.renderer import render_index, render_detail
from stage8_render.main import aggregate
from .conftest import make_analysis, make_decision
from stage7_decision.ranking import compute_ranking
from stage7_decision.config import DEFAULT_CONFIG as D7


def _cfg():
    c = json.loads(json.dumps(D7))
    c["shortlist_min_score"] = 0
    return c


def _mk(mid, stars, ev=0.12, edge=5.0, p=0.55, research_status="COMPLETE",
        decision="CANDIDATE", is_exec=True, league="英超", cid="36"):
    """构造 analysis + decision + ranking（真实函数调用）。"""
    ana = make_analysis(mid)
    ana["league_name"] = league
    ana["sclass_id"] = cid
    d = make_decision(mid, decision, reasons=[], market_type="1x2",
                      selection="home", is_executable=is_exec)
    d["ev"] = ev
    d["edge_pp"] = edge
    d["p_model"] = p
    d["direction_divergence"] = False
    d["competition_validation_status"] = "VALIDATED"
    d["competition_validation_n"] = 600
    d["research_status"] = research_status
    d["quote_snapshot"] = {"bookmaker": "36*", "odds": 2.2,
                           "timestamp": "2026-08-18 10:00:00", "line": None}
    d["quote_quality"] = {"tier": 1, "support_n": 5, "outlier": False,
                          "isolated": False}
    rank = compute_ranking(d, ana, json.loads(json.dumps(D7)))
    # 覆盖星级（构造场景）
    rank["base_stars"] = stars
    rank["base_score"] = 80.0 if stars >= 3 else (65.0 if stars == 2 else 50.0)
    return ana, d, rank


def _render(matches):
    return render_index(matches, _cfg())


# ── Test 1/2：三星 + research 状态 → 评级不变、情报独立展示 ──

def test_three_star_research_completed():
    ana, d, rank = _mk("M1", 3, research_status="COMPLETE")
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    page = _render([m])
    assert "★★★" in page
    assert "联网：已完成" in page


def test_three_star_research_failed():
    ana, d, rank = _mk("M1", 3, research_status="FAILED")
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    page = _render([m])
    assert "★★★" in page                       # 评级不被联网失败改变
    assert "联网：搜索失败" in page
    assert "综合联网后评级" not in page          # 禁止联网后评级措辞


def test_two_star_priority_completed():
    ana, d, rank = _mk("M1", 2, research_status="COMPLETE", league="英超")
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    page = _render([m])
    assert "★★" in page and "★★★" not in page
    assert "联网：已完成" in page


def test_two_star_non_priority_not_required():
    ana, d, rank = _mk("M1", 2, research_status="NOT_REQUIRED",
                       league="瑞典丙", cid="1436")
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    page = _render([m])
    assert "★★" in page
    assert "联网：无需联网" in page


def test_skip_not_required_no_card():
    ana, d, rank = _mk("M1", 0, research_status="NOT_REQUIRED",
                       decision="SKIP", is_exec=False)
    rank["is_executable"] = False
    rank["decision"] = "SKIP"
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    page = _render([m])
    assert 'class="bet-row' not in page          # SKIP 不进精选面板


# ── Test 3/6：异常监控 ────────────────────────────────────

def test_three_star_not_required_monitor_warning(tmp_path):
    from stage8_render.main import _monitor_summary
    ana, d, rank = _mk("M1", 3, research_status="NOT_REQUIRED")
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    mon = _monitor_summary([m], None, None, {})
    assert any("★★★" in w and "NOT_REQUIRED" in w for w in mon["warnings"])


def test_skip_researched_monitor_error(tmp_path):
    from stage8_render.main import _monitor_summary
    ana, d, rank = _mk("M1", 0, research_status="COMPLETE",
                       decision="SKIP", is_exec=False)
    rank["is_executable"] = False
    rank["decision"] = "SKIP"
    d["research_status"] = "COMPLETE"
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    mon = _monitor_summary([m], None, None, {})
    assert any("SKIP" in e and "联网" in e for e in mon["errors"])


def test_research_run_mismatch_warning(tmp_path):
    """orphan annotation（match_id 不在本 run decision）→ warning。"""
    from stage8_render.main import _monitor_summary
    ana, d, rank = _mk("M1", 2, research_status="COMPLETE")
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    rp = tmp_path / "research.jsonl"
    rp.write_text(json.dumps({"match_id": "OTHER_RUN_MATCH",
                              "status": "COMPLETE"}) + "\n", encoding="utf-8")
    mon = _monitor_summary([m], rp, None, {})
    assert mon["stats"]["research_run_mismatch"] == 1
    assert any("串 run" in w for w in mon["warnings"])


# ── Test 7/8：JSON → HTML 一致性 ──────────────────────────

def test_json_html_stars_consistency():
    ana, d, rank = _mk("M1", 3)
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    assert m["shortlist"]["base_stars"] == 3
    page = _render([m])
    assert "★★★" in page                        # JSON=3 → HTML 三星


def test_json_html_odds_consistency():
    ana, d, rank = _mk("M1", 2)
    d["quote_snapshot"] = {"bookmaker": "36*", "odds": 3.1,
                           "timestamp": "2026-08-18 10:00:00", "line": None}
    rank = compute_ranking(d, ana, json.loads(json.dumps(D7)))
    rank["base_stars"] = 2
    m = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    odds_json = m["shortlist"]["price"]
    assert abs(odds_json - 3.1) < 1e-9
    page = _render([m])
    assert "@3.1" in page                        # JSON odds=3.1 → HTML @3.1


# ── Test 9：Renderer 不得调用 scoring 函数 ────────────────

def test_renderer_has_no_scoring_calls():
    """AST 检查：renderer/main 不导入、不调用任何评分函数。"""
    for f in ("renderer.py", "main.py"):
        path = pathlib.Path(__file__).parent.parent / f
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = (fn.attr if isinstance(fn, ast.Attribute)
                        else (fn.id if isinstance(fn, ast.Name) else ""))
                assert name not in ("shortlist_score", "compute_ranking",
                                    "shortlist_stars"), \
                    f"{f}: renderer 调用了评分函数 {name}"
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "ranking" not in (node.module or ""), \
                    f"{f}: renderer 导入 ranking（评分模块）"


# ── Test 10：research 内容不影响显示星级 ──────────────────

def test_research_content_does_not_change_displayed_stars():
    ana, d, rank = _mk("M1", 3, research_status="COMPLETE")
    m1 = aggregate([ana], [], [], [d], ranking_records=[rank])[0]
    # research 内容极负面（模拟 annotation 差异）→ 星级不变
    d2 = dict(d)
    d2["research_status"] = "FAILED"
    m2 = aggregate([ana], [], [], [d2], ranking_records=[rank])[0]
    assert m1["shortlist"]["base_stars"] == m2["shortlist"]["base_stars"] == 3
    assert _render([m1]).count("★★★") == _render([m2]).count("★★★")


# ── 排序：stars → score → market_quality ──────────────────

def test_panel_sort_stars_then_score():
    """排序：base_stars DESC → base_score DESC（★★★ 必在 ★★ 前）。"""
    import re
    items = []
    for i, (stars, score) in enumerate([(1, 90.0), (3, 70.0), (2, 95.0)]):
        ana, d, rank = _mk(f"M{i}", stars, ev=0.12 + i * 0.01)
        rank["base_score"] = score
        items.append(aggregate([ana], [], [], [d], ranking_records=[rank])[0])
    page = _render(items)
    sl = page[page.index("betslip"):]
    order = re.findall(r'class="bet-row[^"]*" href="detail_(M\d)\.html"', sl)
    assert order == ["M1", "M2", "M0"], f"面板顺序错误: {order}"


# ── 2026-08-18：AH/OU implied probability 修复（water ≠ odds） ──

def test_implied_probability_ah_uses_water_semantics():
    """AH/OU 卡片 implied = 1/(1+water)；1x2 = 1/odds。"""
    # 1x2：odds=3.5 → 隐含 29%
    ana1, d1, r1 = _mk("I1", 2)
    d1["quote_snapshot"] = {"bookmaker": "B", "odds": 3.5,
                            "timestamp": "2026-08-18 10:00:00", "line": None}
    r1 = compute_ranking(d1, ana1, json.loads(json.dumps(D7)))
    r1["base_stars"] = 2
    m1 = aggregate([ana1], [], [], [d1], ranking_records=[r1])[0]
    p1 = render_index([m1], _cfg())
    assert "隐含" in p1 and "29%" in p1
    # AH：water=0.82 → implied = 1/(1.82) = 55%
    ana2 = make_analysis("I2")
    d2 = make_decision("I2", "CANDIDATE", reasons=[], market_type="ah",
                       selection="home_cover", is_executable=True)
    d2["ev"] = 0.15; d2["edge_pp"] = 10.0; d2["p_model"] = 0.55
    d2["direction_divergence"] = False
    d2["competition_validation_status"] = "VALIDATED"
    d2["competition_validation_n"] = 600
    d2["research_status"] = "COMPLETE"
    d2["quote_snapshot"] = {"bookmaker": "B", "water": 0.82,
                            "timestamp": "2026-08-18 10:00:00", "line": 0.5}
    d2["quote_quality"] = {"tier": 1, "support_n": 5, "outlier": False,
                           "isolated": False}
    r2 = compute_ranking(d2, ana2, json.loads(json.dumps(D7)))
    r2["base_stars"] = 2
    m2 = aggregate([ana2], [], [], [d2], ranking_records=[r2])[0]
    p2 = render_index([m2], _cfg())
    assert "隐含" in p2 and "55%" in p2
    assert "122%" not in p2  # 旧 bug 语义（1/0.82）
