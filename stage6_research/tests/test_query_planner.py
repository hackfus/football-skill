"""Multi-language Query Planner 测试（2026-08-16）：语言/预算/去重/防泄密。"""
import sqlite3

from stage6_research.query_planner import (
    QueryPlanner, PlannedQuery, _is_cup_competition)
from stage6_research.team_entity import EntityResolver
from stage6_research.competition_locale import CompetitionLocaleResolver


def _entity(tmp_path, tid, chinese, country=None, static=None):
    db = tmp_path / "tr.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    import json
    conn.execute("CREATE TABLE IF NOT EXISTS teams (team_id TEXT, names TEXT, last_seen TEXT)")
    conn.execute("INSERT OR REPLACE INTO teams VALUES (?, ?, 'x')",
                 (tid, json.dumps([chinese], ensure_ascii=False)))
    conn.commit()
    if static:
        p = tmp_path / "a.json"
        p.write_text(json.dumps({tid: static}, ensure_ascii=False), encoding="utf-8")
        return EntityResolver(conn, aliases_path=p).resolve(tid, chinese)
    return EntityResolver(conn, aliases_path=None).resolve(tid, chinese)


def _locale(lang):
    """构造 LocaleProfile（lang 为语言列表）。"""
    return CompetitionLocaleResolver("data/competition_locales.json").resolve(
        league_name={"ja": "日职", "pt": "巴甲", "es": "阿甲", "ko": "韩K",
                     "tr": "土超", "ar": "沙特联", "en": "英超"}[lang[0]])


def _planner():
    return QueryPlanner("data/research_terms.json")


def test_japanese_queries(tmp_path):
    """A. 日职 → 日文 query（怪我/予想スタメン 等）。"""
    home = _entity(tmp_path, "188", "浦和红钻", static={
        "country": "日本", "aliases": {"local": ["浦和レッズ"],
                                       "english": ["Urawa Red Diamonds"]}})
    away = _entity(tmp_path, "741", "FC首尔", static={
        "country": "韩国", "aliases": {"local": ["FC서울"],
                                       "english": ["FC Seoul"]}})
    plan = _planner().plan(home, away, _locale(["ja", "en"]), level="DEEP")
    queries = [q.query for q in plan]
    assert any("浦和レッズ 怪我" == q or q.startswith("浦和レッズ") for q in queries)
    assert any("予想スタメン" in q for q in queries)
    # 首个语言（ja）优先：P1 中存在 ja query
    p1_langs = {q.language for q in plan if q.pass_no == "P1"}
    assert "ja" in p1_langs


def test_brazil_portuguese(tmp_path):
    """B. 巴甲 → 葡语 query。"""
    home = _entity(tmp_path, "1", "弗拉门戈", static={
        "country": "巴西", "aliases": {"local": ["Flamengo"],
                                       "english": ["Flamengo"]}})
    away = _entity(tmp_path, "2", "帕尔梅拉斯", static={
        "country": "巴西", "aliases": {"local": ["Palmeiras"],
                                       "english": ["Palmeiras"]}})
    plan = _planner().plan(home, away, _locale(["pt"]), level="DEEP")
    assert any("lesão" in q.query for q in plan)
    assert any("escalação provável" in q.query for q in plan)


def test_argentina_spanish(tmp_path):
    """C. 阿甲 → 西语 query。"""
    home = _entity(tmp_path, "1", "博卡", static={
        "country": "阿根廷", "aliases": {"local": ["Boca Juniors"]}})
    away = _entity(tmp_path, "2", "河床", static={
        "country": "阿根廷", "aliases": {"local": ["River Plate"]}})
    plan = _planner().plan(home, away, _locale(["es"]), level="DEEP")
    assert any("lesión" in q.query for q in plan)
    assert any("once probable" in q.query for q in plan)


def test_korea_korean(tmp_path):
    """D. 韩K → 韩语 query。"""
    home = _entity(tmp_path, "484", "全北现代", static={
        "country": "韩国", "aliases": {"local": ["전북 현대 모터스"]}})
    away = _entity(tmp_path, "741", "FC首尔", static={
        "country": "韩国", "aliases": {"local": ["FC서울"]}})
    plan = _planner().plan(home, away, _locale(["ko", "en"]), level="DEEP")
    assert any("부상" in q.query for q in plan)
    assert any("예상 선발" in q.query for q in plan)


def test_turkey_turkish(tmp_path):
    """E. 土超 → 土耳其语 query。"""
    home = _entity(tmp_path, "1", "加拉塔萨雷", static={
        "country": "土耳其", "aliases": {"local": ["Galatasaray"]}})
    away = _entity(tmp_path, "2", "费内巴切", static={
        "country": "土耳其", "aliases": {"local": ["Fenerbahçe"]}})
    plan = _planner().plan(home, away, _locale(["tr"]), level="DEEP")
    assert any("sakatlık" in q.query for q in plan)
    assert any("muhtemel 11" in q.query for q in plan)


def test_saudi_arabic(tmp_path):
    """F. 沙特联 → 阿拉伯语 query。"""
    home = _entity(tmp_path, "1", "利雅得新月", static={
        "country": "沙特阿拉伯", "aliases": {"local": ["الهلال"]}})
    away = _entity(tmp_path, "2", "利雅得胜利", static={
        "country": "沙特阿拉伯", "aliases": {"local": ["النصر"]}})
    plan = _planner().plan(home, away, _locale(["ar", "en"]), level="DEEP")
    assert any("إصابة" in q.query for q in plan)
    assert any("التشكيلة المتوقعة" in q.query for q in plan)


def test_england_english(tmp_path):
    """G. 英超 → 英文 query。"""
    home = _entity(tmp_path, "1", "阿森纳", static={
        "country": "英格兰", "aliases": {"local": ["Arsenal"],
                                         "english": ["Arsenal"]}})
    away = _entity(tmp_path, "2", "切尔西", static={
        "country": "英格兰", "aliases": {"local": ["Chelsea"],
                                         "english": ["Chelsea"]}})
    plan = _planner().plan(home, away, _locale(["en"]), level="DEEP")
    assert any("injury" in q.query for q in plan)
    assert any("predicted lineup" in q.query for q in plan)


def test_intercontinental_team_languages(tmp_path):
    """H. 欧冠：日本 vs 西班牙球队 → 双方当地语言(ja+es) + 英文。"""
    home = _entity(tmp_path, "188", "浦和红钻", static={
        "country": "日本", "aliases": {"local": ["浦和レッズ"],
                                       "english": ["Urawa Red Diamonds"]}})
    away = _entity(tmp_path, "3", "皇马", static={
        "country": "西班牙", "aliases": {"local": ["Real Madrid"],
                                         "english": ["Real Madrid"]}})
    from stage6_research.competition_locale import LocaleProfile
    locale = LocaleProfile(competition_key="uefa_champions_league",
                           region="Europe", languages=["en", "ja", "es"],
                           market="en-GB", intercontinental=True)
    plan = _planner().plan(home, away, locale, level="DEEP")
    langs = {q.language for q in plan}
    assert "ja" in langs and "es" in langs and "en" in langs
    assert any("浦和レッズ" in q.query for q in plan)
    assert any("Real Madrid" in q.query for q in plan)


def test_budget_limits(tmp_path):
    """I/J/K. LIGHT/STANDARD/DEEP 不超预算。"""
    home = _entity(tmp_path, "1", "队A", static={"aliases": {"local": ["AAA"],
                                                              "english": ["AAA"]}})
    away = _entity(tmp_path, "2", "队B", static={"aliases": {"local": ["BBB"],
                                                              "english": ["BBB"]}})
    planner = _planner()
    for level, cap in (("LIGHT", 4), ("STANDARD", 8), ("DEEP", 15)):
        plan = planner.plan(home, away, _locale(["en"]), level=level)
        assert len(plan) <= cap, f"{level}: {len(plan)} > {cap}"
        assert len(plan) > 0, f"{level} 空计划"


def test_query_dedup(tmp_path):
    """L. 同一 query（不同 alias 归一）只执行一次。"""
    home = _entity(tmp_path, "1", "队A", static={
        "aliases": {"local": ["Same Name"], "english": ["Same Name"]}})
    away = _entity(tmp_path, "2", "队B", static={
        "aliases": {"local": ["Same Name"], "english": ["Same Name"]}})
    plan = _planner().plan(home, away, _locale(["en"]), level="DEEP")
    queries = [q.query for q in plan]
    assert len(queries) == len(set(queries)), "存在重复 query"
    assert queries.count("Same Name injury") <= 1


def test_planner_has_no_betting_input():
    """M. planner 输入签名不含 EV/投注方向（防 confirmation bias 代码级约束）。"""
    import inspect
    sig = inspect.signature(QueryPlanner.plan)
    params = list(sig.parameters)
    forbidden = {"ev", "selection", "edge_pp", "bookmaker", "odds",
                 "p_model", "bet", "recommendation"}
    for p in params:
        assert p not in forbidden, f"planner 收到投注字段: {p}"


def test_cup_vs_league_priority(tmp_path):
    """N. 杯赛与普通联赛 intent 优先级不同（杯赛加次回合/总比分，rotation 提前）。"""
    home = _entity(tmp_path, "1", "队A", static={"aliases": {"local": ["AAA"],
                                                              "english": ["AAA"]}})
    away = _entity(tmp_path, "2", "队B", static={"aliases": {"local": ["BBB"],
                                                              "english": ["BBB"]}})
    planner = _planner()
    league = planner.plan(home, away, _locale(["en"]),
                          competition_ctx={"is_cup": False}, level="DEEP")
    cup = planner.plan(home, away, _locale(["en"]),
                       competition_ctx={"is_cup": True}, level="DEEP")
    league_intents = [q.intent for q in league]
    cup_intents = [q.intent for q in cup]
    assert "second_leg" not in league_intents
    assert "second_leg" in cup_intents and "aggregate_score" in cup_intents
    # 杯赛 rotation 在优先级中提前（位于 press_conference 之后）
    assert cup_intents.index("rotation") < cup_intents.index("schedule_congestion")
    # 判定函数
    assert _is_cup_competition("uefa_champions_league", "欧冠") is True
    assert _is_cup_competition("eng_premier_league", "英超") is False
    assert _is_cup_competition("ita_coppa_italia", "意杯") is True
