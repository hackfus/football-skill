"""Stage 7 Pipeline 优化测试：precheck 零 SQL、batch quote、一致性、metrics。"""
import json
import sqlite3

from stage7_decision.decide import (
    decide, pick_quote, recheck_quote, QuoteIndex, _build_ctx,
    _load_competition_routes,
)
from stage7_decision.rules import evaluate, quote_drifted
from .conftest import make_candidate, make_analysis, make_research, make_football_db, NOW


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _setup(tmp_path, cfg, candidates):
    """构造 value/analysis/research/football.db，返回 (vp, ap, rp)。"""
    vp = tmp_path / "value.jsonl"
    _write_jsonl(vp, candidates)
    mids = {str(c["match_id"]) for c in candidates}
    ap = tmp_path / "analysis.jsonl"
    _write_jsonl(ap, [make_analysis(m) for m in mids])
    rp = tmp_path / "research.jsonl"
    _write_jsonl(rp, [make_research(m) for m in mids])
    for m in mids:
        make_football_db(tmp_path / "football.db", match_id=m)
    return vp, ap, rp


class _CountingConn(sqlite3.Connection):
    """可计数的 sqlite3 连接（Connection 子类，execute 计数 SQL）。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sql_total = 0
        self._sql_odds = 0

    def execute(self, sql, *args, **kwargs):
        self._sql_total += 1
        if "odds_" in str(sql).lower():
            self._sql_odds += 1
        return super().execute(sql, *args, **kwargs)


def _count_sql(monkeypatch):
    """替换 sqlite3.connect 为计数连接，返回 (make_conn, get_counter)。"""
    _last = {}

    def counting_connect(path, *args, **kwargs):
        conn = _CountingConn(path, *args, **kwargs)
        _last["conn"] = conn
        return conn

    monkeypatch.setattr(sqlite3, "connect", counting_connect)

    def counter():
        c = _last.get("conn")
        return {"total": c._sql_total if c else 0,
                "odds": c._sql_odds if c else 0}

    return counting_connect, counter


# ── A/B/C：静态规则淘汰的候选不触发 DB 查询 ─────────────

def test_precheck_skips_do_not_query_db(tmp_path, cfg, monkeypatch):
    """A/B/C. EV 不足 / no_history / conflict 候选 → 0 次 odds 查询。"""
    cands = [
        make_candidate("1001", ev=0.01, edge_pp=5.0),     # A. EV 不足
        make_candidate("1002", ev=0.15, edge_pp=20.0),    # B. no_history
        make_candidate("1003", ev=0.15, edge_pp=25.0),    # C. model_market_conflict
    ]
    vp, ap, rp = _setup(tmp_path, cfg, cands)
    # 1002 历史不足：analysis n_games=0
    rows = []
    with open(ap, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["match_id"] == "1002":
                r["context"]["teams"]["home"]["n_games"] = 0
            rows.append(r)
    _write_jsonl(ap, rows)

    _, counter = _count_sql(monkeypatch)
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out", now=NOW)
    c = counter()
    assert c["odds"] == 0, f"静态 SKIP 不应触发报价查询: {c}"
    with open(result["jsonl"], encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    by = {r["match_id"]: r for r in rows}
    assert by["1001"]["decision"] == "SKIP" and by["1001"]["reasons"] == ["ev_insufficient"]
    assert by["1002"]["decision"] == "SKIP" and by["1002"]["reasons"] == ["no_history"]
    assert by["1003"]["decision"] == "SKIP"
    assert by["1003"]["reasons"] == ["model_market_conflict"]
    assert result["summary"]["metrics"]["precheck_skipped"] == 3
    assert result["summary"]["metrics"]["quote_recheck_candidates"] == 0


# ── D：survivor 才进入 quote recheck ─────────────────────

def test_survivor_only_recheck(tmp_path, cfg, monkeypatch):
    """D. 混合候选：仅 survivor 触发批量报价查询（1 次/市场类型）。"""
    cands = [
        make_candidate("1001", ev=0.01),                  # precheck SKIP
        make_candidate("1002", ev=0.15, edge_pp=5.0),     # survivor → CANDIDATE
    ]
    vp, ap, rp = _setup(tmp_path, cfg, cands)
    _, counter = _count_sql(monkeypatch)
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out", now=NOW)
    m = result["summary"]["metrics"]
    assert m["precheck_skipped"] == 1
    assert m["quote_recheck_candidates"] == 1
    c = counter()
    assert c["odds"] == 1, f"1x2 survivor 应恰好 1 次批量查询: {c}"
    with open(result["jsonl"], encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    assert next(r for r in rows if r["match_id"] == "1002")["decision"] == "CANDIDATE"


# ── E：batch lookup 与单条 lookup 一致 ────────────────────

def _make_quotes_db(tmp_path, cfg):
    """多场景报价库：存在/消失/漂移/line 变。"""
    make_football_db(tmp_path / "football.db", match_id="m1")
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.row_factory = sqlite3.Row
    conn.execute(
        "INSERT INTO odds_1x2 (match_id, company_name, company_id,"
        " live_home_win, live_draw, live_away_win, created_at)"
        " VALUES ('m1', '10*', 'c2', 2.0, 3.3, 3.9, '2026-08-11 11:00:00')")
    conn.execute("UPDATE odds_1x2 SET live_home_win = 2.5 WHERE company_id = 'c2'")
    conn.execute(
        "INSERT INTO odds_1x2 (match_id, company_name, company_id,"
        " live_home_win, live_draw, live_away_win, created_at)"
        " VALUES ('m2', '36*', 'c1', 2.18, 3.4, 4.2, '2026-08-11 11:00:00')")
    conn.execute("DELETE FROM odds_1x2 WHERE match_id = 'm2'")
    conn.execute(
        "INSERT INTO odds_asian_current (match_id, company_name, company_id,"
        " live_handicap_value, live_home_water, live_away_water, created_at)"
        " VALUES ('m3', '亚1', 'a1', 0.75, 1.05, 0.80, '2026-08-11 11:00:00')")
    conn.commit()
    return conn


def _scenarios():
    """(cand, quote) 场景集：company_id/name、存在/消失/漂移/line 变。"""
    q36 = {"company_id": "c1", "bookmaker": "36*", "odds": 2.18, "water": None,
           "timestamp": "2026-08-11 11:00:00", "line": None}
    q10 = {"company_id": "c2", "bookmaker": "10*", "odds": 2.0, "water": None,
           "timestamp": "2026-08-11 11:00:00", "line": None}
    q_ghost = {"company_id": "ghost", "bookmaker": "幽灵*", "odds": 3.0,
               "water": None, "timestamp": "2026-08-11 11:00:00", "line": None}
    q_ah = {"company_id": "a1", "bookmaker": "亚1", "odds": None, "water": 1.05,
            "timestamp": "2026-08-11 11:00:00", "line": 0.5}
    q_ah2 = dict(q_ah, company_id="a2", bookmaker="亚2")
    base = {"ev": 0.15, "edge_pp": 5.0}
    return [
        (dict(base, match_id="m1", market_type="1x2", selection="home"), q36),    # 存在
        (dict(base, match_id="m1", market_type="1x2", selection="home"), q10),    # 漂移 2.0→2.5
        (dict(base, match_id="m1", market_type="1x2", selection="home"), q_ghost),  # 消失
        (dict(base, match_id="m2", market_type="1x2", selection="home"), q36),    # 消失
        (dict(base, match_id="m3", market_type="ah", selection="home_cover"), q_ah),  # line 变
        (dict(base, match_id="m3", market_type="ah", selection="home_cover"), q_ah2),  # 消失
    ]


def test_batch_lookup_equals_single_lookup(tmp_path, cfg):
    """E. QuoteIndex（batch）与 recheck_quote（单条 SQL）返回完全一致。"""
    conn = _make_quotes_db(tmp_path, cfg)
    cands = [c for c, _ in _scenarios()]
    index = QuoteIndex(conn)
    index.load(cands)
    assert index.queries <= 2, "1x2/ah 各一次批量查询"
    for cand, quote in _scenarios():
        single = recheck_quote(conn, cand, quote)
        batch = index.recheck(cand, quote)
        assert single == batch, f"不一致: {cand['match_id']} {quote}"
    conn.close()


def test_batch_pick_equals_single_pick(tmp_path, cfg):
    """E2. pick（含 fallback 轮换）batch 与单条一致。"""
    conn = _make_quotes_db(tmp_path, cfg)
    cfg2 = {"quote_tolerance": 0.02, "quote_line_tolerance": 0.25}
    cands = []
    for cand, quote in _scenarios():
        cand = dict(cand, executable_quote=quote)
        cands.append(cand)
    index = QuoteIndex(conn)
    index.load(cands)
    for cand in cands:
        q1, cur1 = pick_quote(conn, cand, cfg2)
        q2, cur2 = index.pick(cand, cfg2)
        assert q1 == q2 and cur1 == cur2, f"pick 不一致: {cand['match_id']}"
    conn.close()


# ── F/G/H/I：batch 层语义 ────────────────────────────────

def test_company_id_exact_match(tmp_path, cfg):
    """F. company_id 精确匹配（name 变化不影响）。"""
    conn = _make_quotes_db(tmp_path, cfg)
    conn.execute("UPDATE odds_1x2 SET company_name = '36*(英国)' WHERE company_id='c1'")
    conn.commit()
    index = QuoteIndex(conn)
    cand = {"match_id": "m1", "market_type": "1x2", "selection": "home"}
    index.load([cand])
    q = {"company_id": "c1", "bookmaker": "旧名", "odds": 2.2,
         "timestamp": "2026-08-11 11:00:00", "line": None}
    assert index.recheck(cand, q) == {"odds": 2.2}
    conn.close()


def test_line_changed_detected(tmp_path, cfg):
    """G. 盘口线变化（0.5 → 0.75）→ batch 复核返回新 line，漂移判定生效。"""
    conn = _make_quotes_db(tmp_path, cfg)
    index = QuoteIndex(conn)
    cand = {"match_id": "m3", "market_type": "ah", "selection": "home_cover"}
    index.load([cand])
    q = {"company_id": "a1", "bookmaker": "亚1", "odds": None, "water": 1.05,
         "timestamp": "2026-08-11 11:00:00", "line": 0.5}
    cur = index.recheck(cand, q)
    assert cur == {"water": 1.05, "line": 0.75}       # DB 当前 line
    assert quote_drifted("ah", q, cur,
                         {"quote_tolerance": 0.02,
                          "quote_line_tolerance": 0.25}) is True
    conn.close()


def test_quote_disappeared(tmp_path, cfg):
    """H. 报价消失 → batch recheck None。"""
    conn = _make_quotes_db(tmp_path, cfg)
    index = QuoteIndex(conn)
    cand = {"match_id": "m2", "market_type": "1x2", "selection": "home"}
    index.load([cand])
    q = {"company_id": "c1", "bookmaker": "36*", "odds": 2.18,
         "timestamp": "2026-08-11 11:00:00", "line": None}
    assert index.recheck(cand, q) is None
    conn.close()


def test_odds_changed_detected(tmp_path, cfg):
    """I. 赔率变化（2.0 → 2.5）→ batch pick 判定漂移并返回漂移者。"""
    conn = _make_quotes_db(tmp_path, cfg)
    index = QuoteIndex(conn)
    cand = {"match_id": "m1", "market_type": "1x2", "selection": "home",
            "executable_quote": {"company_id": "c2", "bookmaker": "10*", "odds": 2.0,
                                 "timestamp": "2026-08-11 11:00:00", "line": None}}
    index.load([cand])
    quote, current = index.pick(cand, {"quote_tolerance": 0.02,
                                       "quote_line_tolerance": 0.25})
    assert current == {"odds": 2.5}                    # 漂移者 current
    assert quote == cand["executable_quote"]
    conn.close()


# ── J：SQL 数量不随候选数线性增长 ────────────────────────

def test_sql_count_sublinear_with_candidates(tmp_path, cfg, monkeypatch):
    """J. 10,000 候选（9,900 precheck SKIP + 100 survivor）→ SQL 总数 << 10,000。"""
    cands = []
    for i in range(9900):
        cands.append(make_candidate(f"low{i:05d}", ev=0.01))
    for i in range(100):
        cands.append(make_candidate(f"ok{i:04d}", ev=0.15, edge_pp=5.0))
    vp, ap, rp = _setup(tmp_path, cfg, cands)
    _, counter = _count_sql(monkeypatch)
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out", now=NOW)
    m = result["summary"]["metrics"]
    assert m["precheck_skipped"] == 9900
    assert m["quote_recheck_candidates"] == 100
    c = counter()
    assert c["odds"] <= 3, f"批量查询应 O(1): {c}"
    assert c["total"] < 50, f"总 SQL 应远小于候选数: {c}"
    assert m["final_skip"] == 9900
    assert m["final_candidate"] == 100


# ── 决策一致性：pipeline vs 参考实现（逐条 recheck + evaluate） ──

def test_pipeline_matches_reference_semantics(tmp_path, cfg):
    """同一输入：pipeline 与参考实现（逐条 SQL + evaluate）decision/reasons 一致。"""
    cands = [
        make_candidate("1001", ev=0.01),                          # precheck SKIP
        make_candidate("1002", ev=0.15, edge_pp=25.0),            # conflict SKIP
        make_candidate("1003", ev=0.15, edge_pp=5.0),             # CANDIDATE
        make_candidate("1004", ev=0.15, edge_pp=5.0,
                       quote_ts="2026-08-11 09:00:00"),           # WAIT stale
    ]
    vp, ap, rp = _setup(tmp_path, cfg, cands)

    # 参考实现：逐条 pick_quote（单条 SQL）+ evaluate
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.row_factory = sqlite3.Row
    ana_map = {}
    with open(ap, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ana_map[str(r["match_id"])] = r
    res_index = {}
    with open(rp, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            res_index[str(r["match_id"])] = r
    comp_routes = _load_competition_routes(cfg)
    reference = {}
    with open(vp, encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            quote, current = pick_quote(conn, cand, cfg)
            ctx = _build_ctx(cand, ana_map.get(str(cand["match_id"])), res_index,
                             comp_routes, quote, current, cfg, NOW)
            decision, reasons = evaluate(ctx, cfg)
            reference[str(cand["match_id"])] = (decision, tuple(reasons))
    conn.close()

    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=rp,
                    output_dir=tmp_path / "out2", now=NOW)
    with open(result["jsonl"], encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    for r in rows:
        got = (r["decision"], tuple(r["reasons"]))
        exp = reference[str(r["match_id"])]
        assert got == exp, f"{r['match_id']}: pipeline={got} 参考={exp}"
    assert len(rows) == len(cands)


# ── 2026-08-16：QuoteIndex 跨市场 key 隔离（同一 match+company 三市场并存） ──

def test_quoteindex_market_type_isolation(tmp_path, cfg):
    """同一 (match_id, company_id) 在 1X2/AH/OU 三表同时存在时，
    索引查询互不串行（修复前 AH/OU 会拿到 1x2 row → 假 quote_gone）。"""
    make_football_db(tmp_path / "football.db", match_id="mm1")
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.row_factory = sqlite3.Row
    # 同 company_id 'bk1' 三市场并存
    conn.execute("UPDATE odds_1x2 SET company_id='bk1' WHERE match_id='mm1'")
    conn.execute("INSERT INTO odds_asian_current (match_id, company_name, company_id,"
                 " is_closed, live_handicap_value, live_home_water, live_away_water,"
                 " created_at) VALUES ('mm1','亚bk1','bk1',0,0.5,1.05,0.80,"
                 "'2026-08-16 10:00:00')")
    conn.execute("INSERT INTO odds_overdown_current (match_id, company_name, company_id,"
                 " is_closed, live_total_line_value, live_over_water, live_under_water,"
                 " created_at) VALUES ('mm1','大bk1','bk1',0,2.5,0.92,0.92,"
                 "'2026-08-16 10:00:00')")
    conn.commit()

    cands = [
        {"match_id": "mm1", "market_type": "1x2", "selection": "home"},
        {"match_id": "mm1", "market_type": "ah", "selection": "home_cover"},
        {"match_id": "mm1", "market_type": "ou", "selection": "over"},
    ]
    index = QuoteIndex(conn)
    index.load(cands)
    assert index.queries == 3   # 每市场一次 SQL

    # 1. 同 (mm1, bk1) 三市场查询各得各自 row
    q1 = {"company_id": "bk1", "bookmaker": "36*", "odds": 2.2, "line": None}
    r1 = index.recheck(cands[0], q1)
    assert r1 is not None and "odds" in r1, f"1X2 应为 odds row: {r1}"
    qa = {"company_id": "bk1", "bookmaker": "亚bk1", "water": 1.05, "line": 0.5}
    ra = index.recheck(cands[1], qa)
    assert ra is not None and ra.get("line") == 0.5 and ra["water"] == 1.05, ra
    qo = {"company_id": "bk1", "bookmaker": "大bk1", "water": 0.92, "line": 2.5}
    ro = index.recheck(cands[2], qo)
    assert ro is not None and ro.get("line") == 2.5 and ro["water"] == 0.92, ro

    # 2. 不因跨市场串行产生 quote_gone
    cfg2 = {"quote_tolerance": 0.02, "quote_line_tolerance": 0.25}
    for cand, q in ((cands[0], q1), (cands[1], qa), (cands[2], qo)):
        quote, current = index.pick(dict(cand, executable_quote=q), cfg2)
        assert current is not None, f"{cand['market_type']} 被误判 quote_gone"

    # 3. indexed lookup 与原 SQL lookup 一致
    from stage7_decision.decide import recheck_quote
    for cand, q in ((cands[0], q1), (cands[1], qa), (cands[2], qo)):
        sql = recheck_quote(conn, cand, q)
        mem = index.recheck(cand, q)
        assert sql == mem, f"{cand['market_type']}: sql={sql} mem={mem}"
    conn.close()
