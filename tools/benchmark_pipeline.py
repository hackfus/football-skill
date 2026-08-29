"""
Pipeline 规模 benchmark（可重复运行，2026-08-15 全链路审查）

模拟接近真实规模：
  ~700 场比赛 × 多 bookmaker quotes（1x2 ~90 家 + AH 15 + OU 17）
  → 数万 raw quotes → 数千 unique betting contracts

测量：
  Value（contract 聚合 + Top-K）
  Decision（precheck + batch quote recheck + evaluate）
  Ledger（append_many 批量写）

重点不是绝对秒数，而是确认随 candidate 增长不发生平方级退化。
输出：N / elapsed / rows-per-sec / SQL query count。

用法：python tools/benchmark_pipeline.py [--matches 700]
"""
import argparse
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stage5_value.value_engine import ValueEngine
from stage7_decision.ledger import Ledger
from stage7_decision.rules import precheck, CandidateContext, evaluate
from stage7_decision.decide import QuoteIndex, _build_ctx, _research_status_for


def _make_db(n_matches: int, n_1x2: int = 90) -> sqlite3.Connection:
    """构造合成 football.db：每场 1x2/AH/OU 报价（n_1x2 家 1x2 公司）。"""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE odds_1x2 (match_id TEXT, company_id TEXT, company_name TEXT,
            live_home_win REAL, live_draw REAL, live_away_win REAL, created_at TEXT);
        CREATE TABLE odds_asian_current (match_id TEXT, company_id TEXT, company_name TEXT,
            is_closed INTEGER DEFAULT 0, live_handicap_value REAL,
            live_home_water REAL, live_away_water REAL, created_at TEXT);
        CREATE TABLE odds_overdown_current (match_id TEXT, company_id TEXT, company_name TEXT,
            is_closed INTEGER DEFAULT 0, live_total_line_value REAL,
            live_over_water REAL, live_under_water REAL, created_at TEXT);
    """)
    for i in range(n_matches):
        mid = f"m{i:05d}"
        for c in range(n_1x2):
            conn.execute(
                "INSERT INTO odds_1x2 VALUES (?,?,?,?,?,?,?)",
                (mid, f"cid{c}", f"B{c}", 2.0 + (c % 20) * 0.05,
                 3.5, 4.0, "2026-08-15 10:00:00"))
        for c in range(15):
            conn.execute(
                "INSERT INTO odds_asian_current VALUES (?,?,?,0,?,?,?,?)",
                (mid, f"ah{c}", f"亚{c}", 0.25 * (c % 5), 1.0 + c * 0.01,
                 0.85, "2026-08-15 10:00:00"))
        for c in range(17):
            conn.execute(
                "INSERT INTO odds_overdown_current VALUES (?,?,?,0,?,?,?,?)",
                (mid, f"ou{c}", f"大{c}", 2.5, 0.92, 0.92,
                 "2026-08-15 10:00:00"))
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_1x2_match ON odds_1x2(match_id);
        CREATE INDEX IF NOT EXISTS idx_ah_match ON odds_asian_current(match_id);
        CREATE INDEX IF NOT EXISTS idx_ou_match ON odds_overdown_current(match_id);
    """)
    conn.commit()
    return conn


def _analysis_records(n_matches: int) -> list[dict]:
    """合成 analysis 记录（p_1x2 + score_matrix）。"""
    recs = []
    for i in range(n_matches):
        recs.append({
            "match_id": f"m{i:05d}",
            "league_name": "bench",
            "home_team": f"H{i}", "away_team": f"A{i}",
            "kickoff": "2099-08-15 20:00",
            "model": {"p_1x2": [0.5, 0.3, 0.2],
                      "score_matrix": [[0.1] * 7 for _ in range(7)]},
            "market": {"current_market": {"p_market": [0.45, 0.3, 0.25]}},
        })
    return recs


def _value_candidates(recs: list[dict]) -> list[dict]:
    """从 analysis 记录构造 value 候选（每场 4 个 contract，带 best quote）。"""
    cands = []
    for r in recs:
        for sel in ("home", "draw", "away"):
            cands.append({
                "match_id": r["match_id"], "league_name": "bench",
                "home_team": r["home_team"], "away_team": r["away_team"],
                "kickoff": r["kickoff"], "market_type": "1x2", "selection": sel,
                "line": None, "ev": 0.15, "edge_pp": 5.0, "p_model": 0.5,
                "executable_quote": {"company_id": "cid0", "bookmaker": "B0",
                                     "odds": 2.2, "timestamp": "2026-08-15 10:00:00",
                                     "line": None},
                "fallback_quotes": [
                    {"company_id": "cid1", "bookmaker": "B1", "odds": 2.25,
                     "timestamp": "2026-08-15 10:00:00", "line": None}],
            })
        cands.append({
            "match_id": r["match_id"], "league_name": "bench",
            "home_team": r["home_team"], "away_team": r["away_team"],
            "kickoff": r["kickoff"], "market_type": "ah", "selection": "home_cover",
            "line": 0.5, "ev": 0.12, "edge_pp": 5.0, "p_model": 0.5,
            "executable_quote": {"company_id": "ah0", "bookmaker": "亚0",
                                 "water": 1.05, "timestamp": "2026-08-15 10:00:00",
                                 "line": 0.5},
        })
    return cands


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=700)
    args = parser.parse_args()
    n = args.matches

    print(f"═══ Pipeline benchmark（{n} 场）═══")
    conn = _make_db(n)
    recs = _analysis_records(n)

    # ── Stage 5 Value ──
    class Counter:
        def __init__(self, c): self.c = c
    t0 = time.perf_counter()
    engine = ValueEngine(conn, {"min_ev": 0.05, "max_quotes_per_match": 0,
                                "top_k_quotes_per_contract": 3})
    result = engine.run(recs)
    t_value = time.perf_counter() - t0
    s = result["summary"]
    print(f"Value   : {n} 场 → {s['raw_quote_candidates']} raw quotes → "
          f"{s['unique_contracts']} contracts → {s['quotes_after_top_k']} after top-k "
          f"({t_value:.2f}s, {s['raw_quote_candidates']/t_value:,.0f} quotes/s)")

    # ── Stage 7 Decision（precheck + batch + evaluate） ──
    cands = _value_candidates(recs)
    cfg = {"min_ev": 0.05, "edge_skip_pp": 10.0, "no_history_edge_pp": 10.0,
           "min_history_games": 10, "cup_edge_pp": 5.0, "cup_keywords": ["杯"],
           "quote_tolerance": 0.02, "quote_line_tolerance": 0.25,
           "stale_quote_minutes": 60, "kickoff_wait_minutes": 90,
           "require_research": False, "research_max_age_hours": 24}
    t0 = time.perf_counter()
    survivors = []
    precheck_skipped = 0
    for c in cands:
        ctx = CandidateContext(
            ev=float(c["ev"]), edge_pp=c["edge_pp"], selection=c["selection"],
            market_type=c["market_type"], league_name=c["league_name"],
            kickoff=c["kickoff"], quote_timestamp="2026-08-15 10:00:00",
            quote_odds=(c["executable_quote"] or {}).get("odds"),
            quote_water=(c["executable_quote"] or {}).get("water"),
            quote_line=(c["executable_quote"] or {}).get("line"),
            team_n_games={"home": 30, "away": 30}, research={"has_intel": True},
            quote_current=None, is_cup=False, research_status="COMPLETE")
        if precheck(ctx, cfg,
                    quotes=[c.get("executable_quote")]
                    + list(c.get("fallback_quotes") or [])) is not None:
            precheck_skipped += 1
            continue
        survivors.append(c)
    t_precheck = time.perf_counter() - t0

    t0 = time.perf_counter()
    index = QuoteIndex(conn)
    index.load(survivors)
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    for c in survivors:
        quote, current = index.pick(c, cfg)
        ctx = CandidateContext(
            ev=float(c["ev"]), edge_pp=c["edge_pp"], selection=c["selection"],
            market_type=c["market_type"], league_name=c["league_name"],
            kickoff=c["kickoff"], quote_timestamp=quote.get("timestamp"),
            quote_odds=quote.get("odds"), quote_water=quote.get("water"),
            quote_line=quote.get("line"),
            team_n_games={"home": 30, "away": 30}, research={"has_intel": True},
            quote_current=current, is_cup=False, research_status="COMPLETE")
        evaluate(ctx, cfg)
    t_decision = time.perf_counter() - t0
    print(f"Decision: {len(cands)} contracts → precheck_skip {precheck_skipped} → "
          f"survivors {len(survivors)} → SQL {index.queries}（rows {index.rows_loaded}）"
          f"（precheck {t_precheck:.2f}s / load {t_load:.2f}s / decide {t_decision:.2f}s）")

    # ── Ledger 批量写 ──
    tmp = tempfile.mkdtemp()
    ledger = Ledger(Path(tmp) / "ledger.jsonl")
    payloads = [{"match_id": c["match_id"], "market_type": c["market_type"],
                 "selection": c["selection"], "decision": "WAIT", "reasons": ["r"],
                 "ev": c["ev"], "quote_snapshot": c["executable_quote"]}
                for c in cands]
    t0 = time.perf_counter()
    ledger.append_many(payloads)
    t_ledger = time.perf_counter() - t0
    rep = ledger.verify_report()
    print(f"Ledger  : {len(payloads)} rows 写入 {t_ledger:.2f}s "
          f"({len(payloads)/t_ledger:,.0f} rows/s)，verify {rep['ok']}")
    print(f"═══ 合计 {t_value + t_precheck + t_load + t_decision + t_ledger:.2f}s ═══")
    return 0


if __name__ == "__main__":
    sys.exit(main())
