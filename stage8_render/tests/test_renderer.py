"""Renderer（Football Intelligence Terminal）测试：转义、组件、无业务逻辑。"""
from pathlib import Path

import pytest

from stage8_render import renderer
from stage8_render.renderer import (render_index, render_detail, esc,
                                    risk_chips, mm_component,
                                    recommendations)
from stage8_render.main import aggregate
from .conftest import (make_analysis, make_value, make_research,
                       make_decision)


def _agg(matches_ana, values=(), researches=(), decisions=(), rankings=()):
    return aggregate(list(matches_ana), list(values), list(researches),
                     list(decisions), ranking_records=list(rankings))


# ── HTML 转义（注入安全） ──────────────────────────────────

def test_escape_injection():
    assert esc('<script>alert(1)</script>') == \
        '&lt;script&gt;alert(1)&lt;/script&gt;'
    assert esc('a & b < c') == 'a &amp; b &lt; c'
    assert esc(None) == ''


def test_index_escapes_team_names(cfg):
    ana = make_analysis(home='<img src=x onerror=alert(1)>', away='客队&<B>')
    page = render_index(_agg([ana]), cfg)
    assert '<img src=x' not in page
    assert '&lt;img src=x' in page
    assert '客队&amp;&lt;B&gt;' in page


def test_detail_escapes_research_claim(cfg):
    rs = make_research()
    rs["facts"] = [{"claim": '<script>evil()</script>', "source": "x",
                    "source_type": "unknown", "source_level": "unknown",
                    "verified": False}]
    m = _agg([make_analysis()], researches=[rs])[0]
    page = render_detail(m)
    assert '<script>evil' not in page
    assert '&lt;script&gt;evil' in page


# ── 首页：Daily Match Intelligence Radar ───────────────────

def test_index_valid_html(cfg):
    page = render_index(_agg([make_analysis()]), cfg)
    assert page.startswith("<!DOCTYPE html>")
    assert "charset='utf-8'" in page
    assert "主队A" in page and "客队B" in page
    assert 'class="vs">vs</span>' in page   # vs 为子元素


def test_index_kpi_dashboard(cfg):
    matches = _agg([make_analysis("1001"), make_analysis("1002"),
                    make_analysis("1003")],
                   values=[make_value("1001")],
                   decisions=[make_decision("1001", "CANDIDATE", []),
                              make_decision("1002", "WAIT"),
                              make_decision("1003", "SKIP")])
    page = render_index(matches, cfg)
    assert 'class="kpi main"' in page                    # 候选主数字
    assert "正 EV" in page
    assert "高风险" in page
    # 决策统计数字
    assert 'class="value num">1<' in page                # Candidate=1


def test_index_filter_bar(cfg):
    page = render_index(_agg([make_analysis()]), cfg)
    assert 'id="q"' in page                              # 搜索
    assert 'data-filter="all"' in page
    assert 'data-filter="candidate"' in page
    assert 'data-filter="ev"' in page
    assert 'data-filter="risk"' in page


def test_index_decision_badges_and_data_attrs(cfg):
    matches = _agg(
        [make_analysis("1001"), make_analysis("1002"), make_analysis("1003")],
        values=[make_value("1001")],
        decisions=[make_decision("1001", "CANDIDATE", []),
                   make_decision("1002", "WAIT"),
                   make_decision("1003", "SKIP")])
    page = render_index(matches, cfg)
    assert 'decision CANDIDATE' in page
    assert 'decision WAIT' in page
    assert 'decision SKIP' in page
    # data-* 过滤属性
    assert 'data-decision="CANDIDATE"' in page
    assert 'data-ev="1"' in page
    assert 'data-risk="0"' in page
    # WAIT 原因人类可读（报价过旧）且原始 code 在 title
    assert '报价过旧' in page and 'title="stale_quote"' in page


def test_index_market_compact(cfg):
    """卡片右侧高密度信息：1X2 文字 + 让球 + 大小球 + BTTS。"""
    page = render_index(_agg([make_analysis()]), cfg)
    assert 'class="mc-row"' in page
    assert "1X2" in page
    assert "51.0%" in page or "51%" in page      # 模型主胜
    assert "44.0%" in page or "44%" in page      # 市场主胜
    assert "让球" in page
    assert "大小球" in page
    assert "双方进球" in page and "BTTS" in page


def test_index_empty(cfg):
    page = render_index([], cfg)
    assert "没有可渲染的比赛" in page


# ── 详情页：Decision Narrative ─────────────────────────────

def test_detail_components(cfg):
    m = _agg([make_analysis()], values=[make_value()],
             researches=[make_research()],
             decisions=[make_decision("1001", "WAIT")])[0]
    page = render_detail(m)
    assert "decision WAIT" in page
    assert "模型 vs 市场" in page
    assert "EV 聚焦" in page
    for title in ("模型情报", "市场情报", "EV 计算", "背景上下文", "情报调研", "决策依据"):
        assert title in page, f"缺 drawer: {title}"
    assert "主队前锋伤缺" in page              # research claim
    assert "36*" in page                       # EV 报价公司
    # 默认展开：Model/Market/EV/Decision 展开，Context/Research 收起
    assert '<details class="drawer open"' in page
    assert '<details class="drawer"' in page


def test_detail_research_gap_and_key_risks_badges(cfg):
    """情报缺失 / 关键伤情风险徽标（2026-08-13 决策语义：不阻塞但提示）。"""
    m = _agg([make_analysis()], values=[make_value()],
             decisions=[make_decision(
                 "1001", "CANDIDATE", reasons=[],
                 research_gap=True,
                 key_risks=[{"type": "injury", "detail": "主队前锋伤缺",
                             "confirmed": True}])])[0]
    page = render_detail(m)
    assert "情报缺失" in page
    assert "关键·injury" in page      # 有证据关键风险徽标
    assert "主队前锋伤缺" in page          # 风险明细列表
    # 首页卡片头同样标记
    idx = render_index([m], cfg)
    assert "情报缺失" in idx and "关键风险" in idx


def test_detail_unconfirmed_risk_weak_badge(cfg):
    """无证据的 agent 声称风险 → 弱化显示"待证实"（不误报关键风险）。"""
    m = _agg([make_analysis()], values=[make_value()],
             decisions=[make_decision(
                 "1001", "CANDIDATE", reasons=[], research_gap=False,
                 key_risks=[{"type": "lineup", "detail": "可能轮换",
                             "confirmed": False}])])[0]
    page = render_detail(m)
    assert "待证实·lineup" in page
    assert "（未证实）" in page


def test_detail_no_gap_no_badge(cfg):
    """有情报且无风险 → 不显示徽标。"""
    m = _agg([make_analysis()], values=[make_value()],
             decisions=[make_decision("1001", "CANDIDATE", reasons=[])])[0]
    page = render_detail(m)
    assert "情报缺失" not in page
    # 无 key_risks → 无危险徽标（JS 模板源码含该词，用 HTML 类断言）
    assert 'risk-chip danger' not in page


def test_detail_ev_spotlight(cfg):
    """best_ev 需匹配 CANDIDATE/WAIT 决策（修复 793% EV bug 后的行为）。"""
    m = _agg([make_analysis()], values=[make_value(ev=0.12)],
             decisions=[make_decision("1001", "WAIT")])[0]
    page = render_detail(m)
    assert "EV 聚焦" in page
    assert "+12.0%" in page                    # Best EV
    assert "主胜" in page                       # Selection 汉化
    assert "等待确认" in page                   # 来源标注


def test_detail_ev_spotlight_skipped_not_shown(cfg):
    """被 SKIP 的失真候选（EV 数百 %）不得展示为最佳 EV（793% bug 回归测试）。"""
    m = _agg([make_analysis()], values=[make_value(ev=7.93)],
             decisions=[make_decision("1001", "SKIP", ["model_market_conflict"])])[0]
    page = render_detail(m)
    assert "+793.0%" not in page
    assert "暂无正 EV" in page or "No actionable" in page


def test_detail_ev_spotlight_empty(cfg):
    m = _agg([make_analysis()])[0]
    page = render_detail(m)
    assert "No actionable positive EV" in page


def test_detail_values_presented_as_is(cfg):
    """数值原样呈现（不重算）：P_model 51.0%。"""
    m = _agg([make_analysis()], values=[make_value(ev=0.12)])[0]
    page = render_detail(m)
    assert "51.0% / 28.0% / 21.0%" in page


def test_detail_no_data_fallback(cfg):
    m = _agg([make_analysis()])[0]
    page = render_detail(m)
    assert "No actionable positive EV" in page
    assert "无情报数据" in page
    assert "无明显风险" in page


# ── Risk 人类可读系统 ──────────────────────────────────────

def test_risk_chips_human_readable():
    html = risk_chips(["model_market_conflict", "stale_quote", "unknown_code"])
    assert "模型 / 市场冲突" in html
    assert "报价过旧" in html
    assert 'title="model_market_conflict"' in html    # 原始 code 在 tooltip
    assert 'title="stale_quote"' in html
    assert "unknown_code" in html                     # 未映射 code 原样显示
    assert risk_chips([]) == ""


def test_decision_natural_language(cfg):
    """Decision 自然语言辅助。"""
    m = _agg([make_analysis()], decisions=[make_decision("1001", "CANDIDATE", [])])[0]
    page = render_detail(m)
    assert "值得关注" in page
    m2 = _agg([make_analysis()], decisions=[make_decision("1001", "SKIP", ["no_history"])])[0]
    page2 = render_detail(m2)
    assert "无参与价值" in page2


# ── 无业务逻辑断言 ─────────────────────────────────────────

def test_renderer_has_no_business_logic():
    """renderer 源码不得读数据库、不得做概率计算。"""
    src = Path(renderer.__file__).read_text(encoding="utf-8")
    for forbidden in ("sqlite3", "compute", "eval(",
                      "import math", "import statistics"):
        assert forbidden not in src, f"Renderer 违规: {forbidden}"


def test_renderer_no_engine_import():
    """renderer 不 import 任何阶段模块（纯渲染）。"""
    src = Path(renderer.__file__).read_text(encoding="utf-8")
    for stage in ("stage2_quality", "stage3_model", "stage4_engine",
                  "stage5_value", "stage6_research", "stage7_decision"):
        assert stage not in src, f"Renderer 违规 import: {stage}"


# ── P1#14：多 selection 原因不污染主 verdict ───────────────

def test_aggregate_verdict_reasons_not_polluted_by_other_selections():
    """1 条 CANDIDATE + 2 条 SKIP：
    verdict = CANDIDATE；reasons 不含 SKIP 的 ev_insufficient / conflict；
    all_reasons 保留全部（调试用）。"""
    from stage8_render.main import aggregate
    m = aggregate(
        [make_analysis()],
        [],
        [],
        [
            make_decision("1001", "CANDIDATE", reasons=[]),
            make_decision("1001", "SKIP", reasons=["ev_insufficient"],
                          market_type="ah", selection="home_cover"),
            make_decision("1001", "SKIP",
                          reasons=["model_market_conflict"],
                          market_type="ou", selection="over"),
        ])[0]
    ds = m["decision_summary"]
    assert ds["verdict"] == "CANDIDATE"
    assert ds["reasons"] == []                    # 不含 SKIP 原因
    assert "ev_insufficient" not in ds["reasons"]
    assert "model_market_conflict" not in ds["reasons"]
    assert "ev_insufficient" in ds["all_reasons"]  # 调试保留
    assert "model_market_conflict" in ds["all_reasons"]


def test_aggregate_verdict_reasons_waits():
    """最终 verdict = WAIT：reasons 只含 WAIT selection 的，不含 SKIP 的。"""
    from stage8_render.main import aggregate
    m = aggregate(
        [make_analysis()], [], [],
        [
            make_decision("1001", "WAIT", reasons=["stale_quote"]),
            make_decision("1001", "SKIP", reasons=["cup_distortion"],
                          market_type="ah", selection="home_cover"),
        ])[0]
    ds = m["decision_summary"]
    assert ds["verdict"] == "WAIT"
    assert ds["reasons"] == ["stale_quote"]
    assert "cup_distortion" not in ds["reasons"]
    assert "cup_distortion" in ds["all_reasons"]


def test_detail_shows_other_reasons_debug_only(cfg):
    """详情页：主判定原因 + 调试区展示其他方向原因。"""
    from stage8_render.main import aggregate
    m = aggregate(
        [make_analysis()], [], [],
        [
            make_decision("1001", "CANDIDATE", reasons=[]),
            make_decision("1001", "SKIP", reasons=["ev_insufficient"],
                          market_type="ah", selection="home_cover"),
        ])[0]
    page = render_detail(m)
    assert "其他方向的判定原因" in page
    assert "调试" in page
    # 首页卡片不显示调试原因（首页高风险不虚高）
    idx = render_index([m], cfg)
    assert "其他方向的判定原因" not in idx


# ── P1#15：非 CANDIDATE 不用"推荐"二字（模型倾向 ≠ 执行信号）──

def test_recommendations_not_executable_for_skip(cfg):
    """SKIP 比赛（无 CANDIDATE contract）：无任何 executable 条目。"""
    m = _agg([make_analysis()], values=[make_value()],
             decisions=[make_decision("1001", "SKIP",
                                      reasons=["model_market_conflict"])])[0]
    page = render_detail(m)
    assert "模型盘口倾向（非执行信号）" in page
    assert "执行候选 ✓" not in page
    # 数据侧：无 candidate_contracts → 全部 executable=False
    recs = recommendations(m["analysis"], m.get("view"),
                           executable_contracts=None)
    assert recs and all(r["executable"] is False for r in recs)


def test_recommendations_executable_for_candidate(cfg):
    """CANDIDATE contract（1x2 home）：仅匹配的条目 executable。"""
    m = _agg([make_analysis()], values=[make_value(selection="home")],
             decisions=[make_decision("1001", "CANDIDATE", reasons=[],
                                      market_type="1x2", selection="home",
                                      is_executable=True)])[0]
    page = render_detail(m)
    assert "执行候选（Stage 7 判定通过）" in page
    recs = recommendations(m["analysis"], m.get("view"),
                           executable_contracts=[
                               {"market_type": "1x2", "selection": "home",
                                "line": None}])
    assert recs
    exec_one = [r for r in recs if r["executable"]]
    assert len(exec_one) == 1 and exec_one[0]["selection"] == "home"


def test_index_skip_card_no_recommend_word(cfg):
    """首页卡片：SKIP 场次抽屉不用"推荐"字样。"""
    m = _agg([make_analysis()], values=[make_value()],
             decisions=[make_decision("1001", "SKIP",
                                      reasons=["cup_distortion"])])[0]
    page = render_index([m], cfg)
    assert "当前盘口推荐" not in page
    assert "模型盘口倾向" in page


def test_research_summary_shows_all_facts(cfg):
    """卡片情报摘要显示全部事实（不再截断为前 2 条）。"""
    from stage8_render.renderer import research_summary
    rs = {"has_intel": True, "facts": [
        {"claim": "事实一：主队前锋伤缺", "source": "官网", "source_type": "official",
         "source_level": "official", "verified": True},
        {"claim": "事实二：客队轮换", "source": "媒体", "source_type": "media",
         "source_level": "media", "verified": True},
        {"claim": "事实三：赛程压力", "source": "社交", "source_type": "social",
         "source_level": "social", "verified": False},
    ]}
    html = research_summary(rs)
    assert "事实一" in html and "事实二" in html and "事实三" in html  # 全部展示
    assert "共" not in html  # 无截断提示（全部显示时不再显示"共 N 条"）


# ── 2026-08-16：contract 级 executable（禁止 match verdict 打全场） ──

def _ana_with_ml(cfg):
    """analysis + view（含 market_lines 当前线）。"""
    ana = make_analysis()
    view = {"market_lines": {
        "ah": {"line": 0.5, "p_win": 0.55, "p_lose": 0.45},
        "ou": {"line": 2.5, "p_over": 0.6, "p_under": 0.4}}}
    return ana, view


def test_case1_only_ou_candidate_executable(cfg):
    """Case 1：1X2 客胜 SKIP、AH SKIP、OU Over CANDIDATE → 只有 OU 可执行。"""
    ana, view = _ana_with_ml(cfg)
    decisions = [
        make_decision("1001", "SKIP", reasons=["model_market_conflict"],
                      market_type="1x2", selection="away"),
        make_decision("1001", "SKIP", reasons=["model_market_conflict"],
                      market_type="ah", selection="away_cover", line=0.5),
        make_decision("1001", "CANDIDATE", reasons=[],
                      market_type="ou", selection="over", line=2.5,
                      is_executable=True),
    ]
    m = _agg([ana], decisions=decisions)[0]
    page = render_detail(m)
    # OU Over 是唯一执行候选；1X2/AH 不得出现"Stage 7 判定通过"
    recs = recommendations(ana, view, executable_contracts=[
        {"market_type": "ou", "selection": "over", "line": 2.5}])
    exec_sels = [(r["type"], r["selection"]) for r in recs if r["executable"]]
    assert exec_sels == [("大小球", "over")], exec_sels
    # 页面：执行候选标记只出现在 OU 条目（HTML 中无其他"执行候选 ✓"）
    assert page.count("执行候选 ✓（Stage 7 判定通过）") == 1


def test_case2_all_skip_no_executable(cfg):
    """Case 2：三市场全 SKIP → 无任何 executable。"""
    ana, view = _ana_with_ml(cfg)
    decisions = [
        make_decision("1001", "SKIP", reasons=["ev_insufficient"],
                      market_type="1x2", selection="home"),
        make_decision("1001", "SKIP", reasons=["ev_insufficient"],
                      market_type="ah", selection="home_cover", line=0.5),
        make_decision("1001", "SKIP", reasons=["ev_insufficient"],
                      market_type="ou", selection="under", line=2.5),
    ]
    m = _agg([ana], decisions=decisions)[0]
    page = render_detail(m)
    assert "执行候选 ✓" not in page
    assert "模型盘口倾向（非执行信号）" in page
    recs = recommendations(ana, view, executable_contracts=None)
    assert all(r["executable"] is False for r in recs)


def test_case3_only_true_candidate_selection(cfg):
    """Case 3：AH home_cover CANDIDATE、away_cover SKIP → 只标 home_cover。"""
    ana, view = _ana_with_ml(cfg)
    decisions = [
        make_decision("1001", "CANDIDATE", reasons=[],
                      market_type="ah", selection="home_cover", line=0.5),
        make_decision("1001", "SKIP", reasons=["model_market_conflict"],
                      market_type="ah", selection="away_cover", line=0.5),
    ]
    m = _agg([ana], decisions=decisions)[0]
    page = render_detail(m)
    recs = recommendations(ana, view, executable_contracts=[
        {"market_type": "ah", "selection": "home_cover", "line": 0.5}])
    exec_sel = [r["selection"] for r in recs if r["executable"]]
    # 模型倾向侧是 home_cover（p_win 0.55 > p_lose）→ 该条 executable；
    # away_cover 任何条目都不得 executable
    assert exec_sel == ["home_cover"], exec_sel
    assert all(r["selection"] != "away_cover" or not r["executable"] for r in recs)


def test_case4_model_max_not_replace_candidate(cfg):
    """Case 4：模型最高方向（home）非 CANDIDATE（draw CANDIDATE）→
    不标 home，补充显示 draw 并标 executable。"""
    ana = make_analysis()   # p_1x2 默认 home 最高
    view = {"market_lines": {}}
    decisions = [
        make_decision("1001", "CANDIDATE", reasons=[],
                      market_type="1x2", selection="draw"),
    ]
    m = _agg([ana], decisions=decisions)[0]
    recs = recommendations(ana, view, executable_contracts=[
        {"market_type": "1x2", "selection": "draw", "line": None}])
    exec_sel = [(r["selection"], r["executable"]) for r in recs
                if r["type"] == "1X2"]
    # 模型最高 home 不标；draw 补充条目 executable=True
    by_sel = dict(exec_sel)
    assert by_sel.get("home") is False, exec_sel
    assert by_sel.get("draw") is True, exec_sel


# ── 情报利好方向 + 冷门/背离执行（2026-08-16 第三阶段） ─────────

def test_fav_chip_renders(cfg):
    from stage8_render.renderer import fav_chip
    assert "利好主队" in fav_chip({"favorable_to": "home"})
    assert "利好客队" in fav_chip({"favorable_to": "away"})
    assert fav_chip({"favorable_to": "neutral"}) == ""
    assert fav_chip({}) == ""


def test_research_summary_shows_favorable(cfg):
    from stage8_render.renderer import research_summary
    rs = make_research()
    rs["has_intel"] = True
    rs["facts"][0]["favorable_to"] = "away"
    html = research_summary(rs)
    assert "利好客队" in html


def test_detail_shows_favorable_chip(cfg):
    rs = make_research()
    rs["facts"][0]["favorable_to"] = "home"
    m = _agg([make_analysis()], researches=[rs])[0]
    page = render_detail(m)
    assert "利好主队" in page


def test_divergence_note_text(cfg):
    from stage8_render.renderer import _divergence_note
    diag = {"direction_divergence": True, "long_shot": True,
            "model_top_direction": "home", "model_top_prob": 0.7207,
            "breakeven_prob": 0.0952, "prob_margin_pp": 4.43}
    html = _divergence_note(diag)
    assert "冷门背离" in html
    assert "模型主方向为主胜（72.1%）" in html
    assert "盈亏平衡需 9.5%" in html
    assert "裕度 +4.4pp" in html
    assert _divergence_note({}) == ""
    assert _divergence_note({"direction_divergence": False,
                             "long_shot": False}) == ""


def test_executable_divergent_contract_explained(cfg):
    """执行候选背离模型主方向 → recs_html 解释原因（问题2 展示）。"""
    from stage8_render.renderer import recs_html
    ana = make_analysis()
    ana["model"]["p_1x2"] = [0.72, 0.14, 0.14]
    contracts = [{"market_type": "1x2", "selection": "away", "line": None,
                  "direction_divergence": True, "long_shot": True,
                  "model_top_direction": "home", "model_top_prob": 0.7207,
                  "breakeven_prob": 0.0952, "prob_margin_pp": 4.43,
                  "ev": 0.4643, "p_model": 0.1395}]
    html = recs_html(ana, {}, executable_contracts=contracts)
    assert "执行候选 ✓" in html
    assert "冷门背离执行" in html


def test_executable_same_direction_no_note(cfg):
    """执行方向 = 模型主方向 → 无背离解释（不误标）。"""
    from stage8_render.renderer import recs_html
    ana = make_analysis()   # p_1x2 home 最高
    contracts = [{"market_type": "1x2", "selection": "home", "line": None,
                  "direction_divergence": False, "long_shot": False,
                  "model_top_direction": "home", "model_top_prob": 0.51,
                  "breakeven_prob": 0.45, "prob_margin_pp": 6.0,
                  "ev": 0.12, "p_model": 0.51}]
    html = recs_html(ana, {}, executable_contracts=contracts)
    assert "执行候选 ✓" in html
    assert "背离" not in html


# ── 精选下注清单（2026-08-16 定位转变：挑选有把握的比赛直接下注） ──

def test_shortlist_score_ranks(cfg):
    """2026-08-17 架构重构：shortlist 来自 Stage 7B Quant Ranking 记录——
    Renderer 只展示，不评分；research 记录不影响 shortlist（纯量化）。"""
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json as _j
    ana = make_analysis()   # p_1x2 [0.51, 0.28, 0.21]
    d_good = {"ev": 0.12, "edge_pp": 7.0, "direction_divergence": False,
              "p_model": 0.51, "market_type": "1x2", "selection": "home",
              "match_id": "1001", "decision": "CANDIDATE",
              "is_executable": True, "line": None,
              "competition_validation_status": "VALIDATED",
              "competition_validation_n": 600,
              "quote_snapshot": {"bookmaker": "B", "odds": 2.2,
                                 "timestamp": "2026-08-11 11:00:00"},
              "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                                "isolated": False},
              "reasons": []}
    d_bad = dict(d_good, direction_divergence=True)
    r_good = compute_ranking(d_good, ana, _j.loads(_j.dumps(D7)))
    r_bad = compute_ranking(d_bad, ana, _j.loads(_j.dumps(D7)))
    assert r_good["base_score"] > r_bad["base_score"], "方向一致必须高于背离"
    # Renderer：research 无论正负，shortlist 完全一致（ranking 无 research 输入）
    m_nores = _agg([ana], decisions=[d_good], rankings=[r_good])[0]
    m_res = _agg([ana], decisions=[d_good], rankings=[r_good],
                 researches=[{"match_id": "1001", "has_intel": True,
                              "facts": [{"claim": "利好主队", "source_tier": 1,
                                         "favorable_to": "home"}]}])[0]
    assert m_nores["shortlist"]["base_score"] == m_res["shortlist"]["base_score"]
    assert m_nores["shortlist"]["base_stars"] == m_res["shortlist"]["base_stars"]
    # 星级/组件不可变：与 ranking 记录一致
    assert m_nores["shortlist"]["base_score"] == r_good["base_score"]
    assert m_nores["shortlist"]["base_stars"] == r_good["base_stars"]
    assert set(m_nores["shortlist"]["score_components"]) == {
        "calibrated_probability_reliability", "ev_robustness", "market_quality",
        "model_stability", "competition_reliability", "edge_plausibility"}


def _cand_decision(selection="home", div=False, ev=0.12, edge=7.0):
    """高分 EXECUTABLE decision（shortlist 所需字段齐全）。

    2026-08-17 P0：Stage 8 只消费 is_executable=True（fail-closed）。
    """
    d = make_decision("1001", "CANDIDATE", reasons=[], market_type="1x2",
                      selection=selection, is_executable=True)
    d["direction_divergence"] = div
    d["ev"] = ev
    d["edge_pp"] = edge
    d["p_model"] = 0.51
    d["quote_snapshot"] = {"bookmaker": "36*", "odds": 2.2,
                           "timestamp": "2026-08-11 11:00:00", "line": None}
    return d


def test_index_shortlist_block(cfg):
    """首页渲染精选下注清单区块（动态数量 + 星级 + 方向赔率）。"""
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json as _j
    cfg["shortlist_min_score"] = 0   # 质量线放开 → 卡片必出现
    decisions = [_cand_decision()]
    rankings = [compute_ranking(decisions[0], make_analysis(),
                                _j.loads(_j.dumps(D7)))]
    m = _agg([make_analysis()], decisions=decisions, rankings=rankings)[0]
    assert m.get("shortlist") is not None, "aggregate 应映射精选条目"
    page = render_index([m], cfg)
    assert "精选下注面板" in page
    assert "bet-row" in page
    assert "★★" in page or "★" in page
    assert "EV" in page


def test_shortlist_dynamic_count_by_quality(cfg):
    """动态数量：质量线过滤——高分入选、低分不入选（数量随质量浮动）。"""
    from stage8_render.main import aggregate
    cfg["shortlist_min_score"] = 60
    cfg["shortlist_max_size"] = 20

    def dec(mid, div=False, conf=0.51, ev=0.12):
        d = make_decision(mid, "CANDIDATE", reasons=[], market_type="1x2",
                          selection="home", is_executable=True)
        d["direction_divergence"] = div
        d["ev"] = ev
        d["edge_pp"] = 7.0
        d["p_model"] = conf
        d["quote_snapshot"] = {"bookmaker": "36*", "odds": 2.2,
                               "timestamp": "2026-08-11 11:00:00", "line": None}
        return d

    # 高分场：合同概率 62%、EV 18%、方向一致（Stage 7B 评分 → ≥60）
    hi = make_analysis("1001")
    hi["model"]["p_1x2"] = [0.62, 0.20, 0.18]
    # 低分场：背离 + 低置信（→ <60）
    low = make_analysis("1002")
    low["model"]["p_1x2"] = [0.35, 0.32, 0.33]
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json as _j
    _c7 = _j.loads(_j.dumps(D7))
    matches = _agg([hi, low],
                   decisions=[dec("1001", conf=0.62, ev=0.18),
                              dec("1002", div=True, conf=0.35)],
                   rankings=[compute_ranking(dec("1001", conf=0.62, ev=0.18),
                                             hi, _c7),
                             compute_ranking(dec("1002", div=True, conf=0.35),
                                             low, _c7)])
    # 与渲染同口径：score ≥ 质量线才算入选（1002 低分 → 不入选）
    sl = sorted([m for m in matches
                 if (m.get("shortlist") or {}).get("score", -1) >= cfg["shortlist_min_score"]],
                key=lambda m: m["shortlist"]["score"], reverse=True)
    assert [m["match_id"] for m in sl] == ["1001"],         f"只有达标场入选: {[m['match_id'] for m in sl]}"
    assert all(m["shortlist"]["score"] >= 60 for m in sl)


def test_shortlist_empty_state(cfg):
    """无达标精选 → 空态文案（宁缺毋滥，不硬凑数量）。"""
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json as _j
    cfg["shortlist_min_score"] = 99      # 无人能达标
    decisions = [_cand_decision()]
    rankings = [compute_ranking(decisions[0], make_analysis(),
                                _j.loads(_j.dumps(D7)))]
    m = _agg([make_analysis()], decisions=decisions, rankings=rankings)[0]
    assert m.get("shortlist") is not None   # aggregate 仍映射（渲染层过滤）
    page = render_index([m], cfg)
    assert "精选下注面板" in page
    assert "宁缺毋滥" in page
    assert 'class="bet-row ' not in page


def test_shortlist_max_size_cap(cfg):
    """上限保护：质量线内数量超 max_size 时截断（防爆炸）。"""
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json as _j
    from stage8_render.main import aggregate
    cfg["shortlist_min_score"] = 0
    cfg["shortlist_max_size"] = 2
    _c7 = _j.loads(_j.dumps(D7))
    def dec_for(mid):
        d = _cand_decision()
        d["match_id"] = mid
        return d
    ana1 = make_analysis("1001"); ana1["model"]["p_1x2"] = [0.62, 0.20, 0.18]
    ana2 = make_analysis("1002"); ana2["model"]["p_1x2"] = [0.62, 0.20, 0.18]
    ana3 = make_analysis("1003"); ana3["model"]["p_1x2"] = [0.62, 0.20, 0.18]
    d1, d2, d3 = dec_for("1001"), dec_for("1002"), dec_for("1003")
    matches = _agg([ana1, ana2, ana3],
                   decisions=[d1, d2, d3],
                   rankings=[compute_ranking(d1, ana1, _c7),
                             compute_ranking(d2, ana2, _c7),
                             compute_ranking(d3, ana3, _c7)])
    page = render_index(matches, cfg)
    assert page.count('class="bet-row ') == 2


# ── Release Gate P1 修复回归：verdict 反映最终决策状态（D4） ──

def _mk_resolved_dec(decision, final_status, is_executable=False):
    from stage8_render.tests.conftest import make_decision
    d = make_decision("1001", decision=decision, is_executable=is_executable)
    d["final_status"] = final_status
    return d


def test_aggregate_verdict_resolved_out_not_candidate():
    """D4：冲突解析出局的记录（decision 仍是 CANDIDATE）不得虚报为候选。
    全场 REJECTED_CONFLICT / ARBITRAGE_DIAGNOSTIC → verdict 不得是 CANDIDATE。"""
    from stage8_render.main import aggregate
    m = aggregate(
        [make_analysis()], [], [],
        [_mk_resolved_dec("CANDIDATE", "REJECTED_CONFLICT"),
         _mk_resolved_dec("CANDIDATE", "REJECTED_CONFLICT")])[0]
    assert m["decision_summary"]["verdict"] != "CANDIDATE"


def test_aggregate_verdict_executable_is_candidate():
    """D4：有可执行合同的场次 → verdict 仍为 CANDIDATE（真实候选）。"""
    from stage8_render.main import aggregate
    m = aggregate(
        [make_analysis()], [], [],
        [_mk_resolved_dec("CANDIDATE", "EXECUTABLE", is_executable=True),
         _mk_resolved_dec("CANDIDATE", "REJECTED_CONFLICT")])[0]
    assert m["decision_summary"]["verdict"] == "CANDIDATE"


def test_aggregate_verdict_conflict_unresolved_is_wait():
    """D4：冲突未决（final_status=CONFLICT_UNRESOLVED）→ WAIT 而非候选。"""
    from stage8_render.main import aggregate
    m = aggregate(
        [make_analysis()], [], [],
        [_mk_resolved_dec("CANDIDATE", "CONFLICT_UNRESOLVED")])[0]
    assert m["decision_summary"]["verdict"] == "WAIT"
