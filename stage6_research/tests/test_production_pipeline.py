"""Stage 6 生产链路集成测试（2026-08-16）：多语言 → 覆盖评估 → Stage 7 消费。

不依赖公网：fixture 构造 whitelist matches（含权威 team_ids），
真实调用 build_task（Team/Locale/Planner）+ 模拟 agent 结果 → ingest。
"""
import json
import sqlite3

from stage6_research.tasks import build_task
from stage6_research.team_entity import EntityResolver
from stage6_research.competition_locale import CompetitionLocaleResolver
from stage6_research.query_planner import get_planner, _is_cup_competition
from stage6_research.ingest import ingest_results


def _team_resolver(tmp_path):
    db = tmp_path / "tr.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS teams (team_id TEXT, names TEXT, last_seen TEXT)")
    import json as _j
    for tid, name in [("188", "浦和红钻"), ("741", "FC首尔"), ("484", "全北现代"),
                      ("1", "弗拉门戈"), ("2", "帕尔梅拉斯"), ("3", "博卡"),
                      ("4", "河床"), ("5", "阿森纳"), ("6", "切尔西"),
                      ("7", "加拉塔萨雷"), ("8", "费内巴切")]:
        conn.execute("INSERT OR REPLACE INTO teams VALUES (?, ?, 'x')",
                     (tid, _j.dumps([name], ensure_ascii=False)))
    conn.commit()
    return EntityResolver(conn, aliases_path="data/team_aliases.json")


def _locale_resolver():
    return CompetitionLocaleResolver("data/competition_locales.json")


def _make_task(tmp_path, league, home_id, home_name, away_id, away_name,
               comp_id=None, mid=None):
    resolver = _team_resolver(tmp_path)
    locale_res = _locale_resolver()
    match = {"match_id": mid or f"m-{home_id}{away_id}", "league_name": league,
             "home_team": home_name, "away_team": away_name,
             "kickoff": "2026-08-16 20:00", "competition_id": comp_id,
             "team_ids": {"home": home_id, "away": away_id}}
    return build_task(match, {"max_queries_per_match": 8},
                      resolver=resolver, locale_resolver=locale_res)


def _ingest(tmp_path, cfg, tasks, results):
    tp = tmp_path / "tasks.jsonl"
    tp.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks),
                  encoding="utf-8")
    rp = tmp_path / "results.jsonl"
    rp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results),
                  encoding="utf-8")
    return ingest_results(rp, cfg, tasks_path=tp, output_dir=tmp_path / "out")


def _official_fact(intent, claim, mid="1001"):
    return {"match_id": mid, "data": {"facts": [
        {"claim": claim, "source": "https://www.uefa.com/news/x",
         "source_type": "official", "intent": intent,
         "published_at": "2099-08-16 10:00"}]}}


def _facts_line(mid, *items):
    """一行 agent 结果含多条 facts（intent, claim）。"""
    return {"match_id": mid, "data": {"facts": [
        {"claim": claim, "source": "https://www.uefa.com/news/x",
         "source_type": "official", "intent": intent,
         "published_at": "2099-08-16 10:00"} for intent, claim in items]}}


# ── A-E：当地语言优先 ────────────────────────────────────

def test_j1_japanese_first(tmp_path):
    """A. J1：首个 query 为日文。"""
    t = _make_task(tmp_path, "日职", "188", "浦和红钻", "741", "FC首尔")
    p1 = [q for q in t["query_plan"] if q["search_pass"] == "P1"]
    assert p1[0]["query_language"] == "ja"
    assert "浦和レッズ" in p1[0]["query"] or "FC서울" in p1[0]["query"] or "浦和" in p1[0]["query"]
    assert t["locale"]["preferred_languages"][0] == "ja"


def test_k_league_korean_first(tmp_path):
    """B. K League：首个 query 为韩文。"""
    t = _make_task(tmp_path, "韩K", "484", "全北现代", "741", "FC首尔")
    p1 = [q for q in t["query_plan"] if q["search_pass"] == "P1"]
    assert p1[0]["query_language"] == "ko"
    assert t["locale"]["search_locale"] == "ko-KR"


def test_brazil_portuguese_first(tmp_path):
    """C. 巴甲：葡语优先。"""
    t = _make_task(tmp_path, "巴甲", "1", "弗拉门戈", "2", "帕尔梅拉斯")
    p1 = [q for q in t["query_plan"] if q["search_pass"] == "P1"]
    assert p1[0]["query_language"] == "pt"
    assert any("lesão" in q["query"] for q in p1)


def test_argentina_spanish_first(tmp_path):
    """D. 阿甲：西语优先。"""
    t = _make_task(tmp_path, "阿甲", "3", "博卡", "4", "河床")
    p1 = [q for q in t["query_plan"] if q["search_pass"] == "P1"]
    assert p1[0]["query_language"] == "es"


def test_england_english(tmp_path):
    """E. 英超：英文。"""
    t = _make_task(tmp_path, "英超", "5", "阿森纳", "6", "切尔西")
    p1 = [q for q in t["query_plan"] if q["search_pass"] == "P1"]
    assert all(q["query_language"] == "en" for q in p1)


# ── F-H：fallback 与预算 ─────────────────────────────────

def test_english_fallback_in_plan(tmp_path):
    """F. 当地语言无结果时英文 fallback 存在（en 语言 queries 覆盖）。"""
    t = _make_task(tmp_path, "日职", "188", "浦和红钻", "741", "FC首尔")
    en_q = [q for q in t["query_plan"] if q["query_language"] == "en"]
    assert len(en_q) > 0   # en 在语言集（ja+en）→ P1 已含英文（fallback 语义）


def test_budget_respected(tmp_path):
    """H. 任何 level 的 query 不超预算。"""
    for level, cap in (("LIGHT", 4), ("STANDARD", 8), ("DEEP", 15)):
        t = _make_task(tmp_path, "英超", "5", "阿森纳", "6", "切尔西")
        # planner 已按 STANDARD 生成（cfg）；直接验证 planner 的 DEEP 上限
        from stage6_research.query_planner import QueryPlanner
        pl = QueryPlanner("data/research_terms.json")
        import stage6_research.tests.test_query_planner as tq
        home = tq._entity(tmp_path, "5", "阿森纳", static={"aliases": {"local": ["Arsenal"]}})
        away = tq._entity(tmp_path, "6", "切尔西", static={"aliases": {"local": ["Chelsea"]}})
        plan = pl.plan(home, away, _locale_resolver().resolve(league_name="英超"),
                       level=level)
        assert len(plan) <= cap, f"{level}: {len(plan)}"


# ── I-J：source policy + COMPLETE/INSUFFICIENT ───────────

def test_source_policy_in_pipeline(tmp_path, cfg):
    """I. 生产 ingest 的 source tier 判定正确。"""
    task = _make_task(tmp_path, "英超", "5", "阿森纳", "6", "切尔西")
    results = [{"match_id": task["match_id"], "data": {"facts": [
        {"claim": "官方确认伤缺", "source": "https://www.uefa.com/news/1",
         "source_type": "official", "intent": "injury"},
        {"claim": "球迷传闻", "source": "https://twitter.com/FanPage",
         "source_type": "social", "intent": "lineup"},
    ]}}]
    out = _ingest(tmp_path, cfg, [task], results)
    rec = out["records"][0]
    tiers = sorted(f["source_tier"] for f in rec["facts"])
    assert tiers == [1, 4]
    # 2026-08-16 B2：唯一可靠来源无 published_at → 时效未知
    # （不能用 searched_at 冒充 fresh）→ UNKNOWN_FRESHNESS 归因
    assert rec["diagnostics"]["failure_reason"] == "UNKNOWN_FRESHNESS"
    assert rec["diagnostics"]["unknown_freshness_count"] == 1
    assert rec["status"] == "INSUFFICIENT"   # 覆盖不达标（B4 语义准确）


def test_complete_and_insufficient(tmp_path, cfg):
    """J. COMPLETE（核心可靠）与 INSUFFICIENT（单条社媒）正确。"""
    task = _make_task(tmp_path, "英超", "5", "阿森纳", "6", "切尔西")
    ok = _ingest(tmp_path, cfg, [task], [
        _facts_line(task["match_id"],
                    ("injury", "主力前锋伤缺"),
                    ("suspension", "后卫停赛"),
                    ("lineup", "预计首发公布"))])
    rec = ok["records"][0]
    assert rec["status"] == "COMPLETE"
    assert rec["diagnostics"]["coverage_complete"] is True

    bad = _ingest(tmp_path, cfg, [task], [
        {"match_id": task["match_id"], "data": {"facts": [
            {"claim": "传闻", "source": "https://twitter.com/Fan",
             "source_type": "social", "intent": "injury"}]}}])
    rec2 = bad["records"][0]
    assert rec2["status"] == "INSUFFICIENT"
    assert rec2["diagnostics"]["failure_reason"] in (
        "NO_RELIABLE_SOURCES", "INSUFFICIENT_COVERAGE", "TEAM_ALIAS_MISSING")


# ── K-L：Stage 7 消费兼容 ─────────────────────────────────

def _stage7_cfg(cfg):
    """stage6 cfg 补 Stage 7 键（decide 消费）。"""
    from stage7_decision.config import DEFAULT_CONFIG as D7
    c = {**D7, **cfg}
    c["football_db_path"] = c.get("football_db_path") or cfg.get("football_db_path")
    return c


def test_stage7_reads_new_dossier(tmp_path, cfg):
    """K. Stage 7（decide）能读取带 diagnostics/coverage 的新 dossier。"""
    from stage7_decision.decide import decide
    from stage7_decision.tests.conftest import (
        make_candidate, make_analysis, make_football_db)
    from pathlib import Path
    cfg = _stage7_cfg(cfg)
    task = _make_task(tmp_path, "英超", "5", "阿森纳", "6", "切尔西", mid="1001")
    out = _ingest(tmp_path, cfg, [task], [
        _facts_line(task["match_id"],
                    ("injury", "主力前锋伤缺"),
                    ("suspension", "后卫停赛"),
                    ("lineup", "预计首发公布"))])
    research_path = Path(out["jsonl"])
    # 构造 value/analysis/football.db
    vp = tmp_path / "value.jsonl"
    vp.write_text(json.dumps(make_candidate("1001"), ensure_ascii=False))
    ap = tmp_path / "analysis.jsonl"
    ap.write_text(json.dumps(make_analysis("1001"), ensure_ascii=False))
    make_football_db(tmp_path / "football.db", match_id="1001")
    result = decide(cfg, value_path=vp, analysis_path=ap,
                    research_path=research_path,
                    output_dir=tmp_path / "dec_out")
    rows = [json.loads(l) for l in open(result["jsonl"], encoding="utf-8")]
    assert len(rows) == 1
    assert rows[0]["research_status"] == "COMPLETE"   # 新 dossier 正常消费


def test_stage7_legacy_dossier_compatible(tmp_path, cfg):
    """L. 旧 dossier（无 diagnostics/coverage）→ Stage 7 不 crash。"""
    from stage7_decision.decide import decide
    from stage7_decision.tests.conftest import (
        make_candidate, make_analysis, make_football_db)
    from pathlib import Path
    cfg = _stage7_cfg(cfg)
    # 旧 research.jsonl（无新字段）
    rp = tmp_path / "old_research.jsonl"
    rp.write_text(json.dumps({
        "match_id": "1001", "searched_at": "2026-08-16 10:00:00",
        "status": "COMPLETE", "has_intel": True,
        "facts": [{"claim": "前锋伤缺", "source": "官网", "source_type": "official",
                   "source_level": "official", "verified": True}],
        "risks": [], "uncertainties": [], "notes": ""}, ensure_ascii=False))
    vp = tmp_path / "value.jsonl"
    vp.write_text(json.dumps(make_candidate("1001"), ensure_ascii=False))
    ap = tmp_path / "analysis.jsonl"
    ap.write_text(json.dumps(make_analysis("1001"), ensure_ascii=False))
    make_football_db(tmp_path / "football.db", match_id="1001")
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "dec_out2")
    rows = [json.loads(l) for l in open(result["jsonl"], encoding="utf-8")]
    assert len(rows) == 1   # 不 crash，正常消费


# ── 性能：100 matches 线性 ───────────────────────────────

def test_100_matches_query_scale(tmp_path):
    """100 场：queries/task 有上限，总 query 近似 O(matches) 非指数。"""
    import time
    resolver = _team_resolver(tmp_path)
    locale_res = _locale_resolver()
    t0 = time.perf_counter()
    plans = []
    for i in range(100):
        league = ["英超", "西甲", "日职", "韩K", "巴甲"][i % 5]
        match = {"match_id": f"p{i}", "league_name": league,
                 "home_team": "主队", "away_team": "客队",
                 "kickoff": "2026-08-16 20:00",
                 "team_ids": {"home": str(i), "away": str(i + 1000)}}
        t = build_task(match, {"max_queries_per_match": 8},
                       resolver=resolver, locale_resolver=locale_res)
        plans.append(len(t["query_plan"]))
    elapsed = time.perf_counter() - t0
    assert max(plans) <= 8, f"超 STANDARD 预算: {max(plans)}"
    total = sum(plans)
    assert total <= 100 * 8, f"总 query 超线性上限: {total}"
    assert 100 * 1 <= total, f"plan 过少: {total}"
    print(f"100 场: queries/task max={max(plans)} avg={total/100:.1f} "
          f"total={total} elapsed={elapsed:.2f}s")


def test_provider_capability_and_elapsed(tmp_path, cfg):
    """任务记录 provider capability（不假装支持未实现参数）；dossier 含 elapsed 预留。"""
    task = _make_task(tmp_path, "英超", "5", "阿森纳", "6", "切尔西", mid="1001")
    cap = task["provider_capability"]
    assert cap["mode"] == "external_agent"
    assert cap["domain_filter"] is False and cap["freshness_param"] is False
    assert "market" not in json.dumps(task)   # 防投注信息泄漏约束
    out = _ingest(tmp_path, cfg, [task], [
        _facts_line("1001", ("injury", "主力前锋伤缺"))])
    rec = out["records"][0]
    assert "elapsed_seconds" in rec["diagnostics"]   # 预留字段（provider 回填）
    assert rec["diagnostics"]["elapsed_seconds"] is None
