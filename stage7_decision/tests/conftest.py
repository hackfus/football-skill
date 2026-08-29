"""
阶段 7 测试夹具：cfg + 合成候选/上下文/报价。
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from stage7_decision.config import DEFAULT_CONFIG

NOW = datetime(2026, 8, 11, 12, 0, 0)  # 固定基准时间


@pytest.fixture
def cfg(tmp_path) -> dict:
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["football_db_path"] = tmp_path / "football.db"
    c["output_root"] = tmp_path / "output"
    return c


def make_candidate(match_id="1001", ev=0.15, edge_pp=5.0, selection="home",
                   market_type="1x2", league="英超", kickoff="2026-08-11 20:00",
                   quote_odds=2.2, quote_water=None, quote_ts="2026-08-11 11:00:00",
                   bookmaker="36*") -> dict:
    q = {"bookmaker": bookmaker, "odds": quote_odds, "water": quote_water,
         "timestamp": quote_ts, "line": None}
    return {
        "match_id": match_id, "league_name": league, "home_team": "主队A",
        "away_team": "客队B", "kickoff": kickoff,
        "market_type": market_type, "selection": selection,
        "p_model": 0.5, "ev": ev, "edge_pp": edge_pp,
        "executable_quote": q,
    }


def make_analysis(match_id="1001", home_games=10, away_games=10) -> dict:
    return {
        "match_id": match_id,
        "context": {"teams": {"home": {"n_games": home_games},
                              "away": {"n_games": away_games}}},
    }


def make_research(match_id="1001", has_key_risks=False) -> dict:
    return {"match_id": match_id, "has_key_risks": has_key_risks}


def make_football_db(path: Path, match_id="1001", odds=2.2, water=0.95) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS odds_1x2 (match_id TEXT, company_name TEXT,
                company_id TEXT, live_home_win REAL, live_draw REAL, live_away_win REAL,
                created_at TEXT);
            CREATE TABLE IF NOT EXISTS odds_asian_current (match_id TEXT, company_name TEXT,
                company_id TEXT, is_closed INTEGER DEFAULT 0,
                live_handicap_value REAL, live_home_water REAL, live_away_water REAL,
                created_at TEXT);
            CREATE TABLE IF NOT EXISTS odds_overdown_current (match_id TEXT, company_name TEXT,
                company_id TEXT, is_closed INTEGER DEFAULT 0,
                live_total_line_value REAL, live_over_water REAL, live_under_water REAL,
                created_at TEXT);
        """)
        conn.execute(
            "INSERT INTO odds_1x2 VALUES (?, ?, ?, ?, ?, ?, ?)",
            (match_id, "36*", "c1", odds, 3.4, 4.2, "2026-08-11 11:00:00"))
        conn.execute(
            "INSERT INTO odds_asian_current (match_id, company_name, company_id,"
            " is_closed, live_handicap_value, live_home_water, live_away_water)"
            " VALUES (?, ?, ?, 0, ?, ?, ?)",
            (match_id, "36*", "ah1", 0.5, water, 0.90))
        conn.execute(
            "INSERT INTO odds_overdown_current (match_id, company_name, company_id,"
            " is_closed, live_total_line_value, live_over_water, live_under_water)"
            " VALUES (?, ?, ?, 0, ?, ?, ?)",
            (match_id, "36*", "ou1", 2.5, water, 0.90))
        conn.commit()
    finally:
        conn.close()
