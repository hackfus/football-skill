"""
阶段 5 测试夹具：合成 analysis 记录 + football.db 报价。
"""
import json
import sqlite3
from pathlib import Path

import pytest

from stage5_value.config import DEFAULT_CONFIG


@pytest.fixture
def cfg(tmp_path) -> dict:
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["football_db_path"] = tmp_path / "football.db"
    c["output_root"] = tmp_path / "output"
    # EV 数学正确性测试需要全量输出；默认配置 min_ev=0.05（与 Stage 7 同源）
    c["min_ev"] = 0.0
    # 测试夹具大量使用合成公司名（非 tier 表内）——孤立保护放宽到 1 家
    #（孤立/outlier 的严格默认行为由 quote_quality 专项测试覆盖）
    c["min_support_for_unknown_tier"] = 1
    return c


# 手写比分矩阵（7×7，0-6 截断）：P(1:0)=0.5, P(0:0)=0.25, P(0:1)=0.25
def make_matrix() -> list[list[float]]:
    m = [[0.0] * 7 for _ in range(7)]
    m[1][0] = 0.5
    m[0][0] = 0.25
    m[0][1] = 0.25
    return m


def make_analysis_record(match_id: str = "1001") -> dict:
    """含 p_1x2 / score_matrix / market 的 analysis 记录（同阶段 4 输出结构）。"""
    return {
        "match_id": match_id,
        "league_name": "英超",
        "home_team": "主队A",
        "away_team": "客队B",
        "kickoff": "2026-08-11 20:00",
        "model": {
            "p_1x2": [0.51, 0.28, 0.21],
            "score_matrix": make_matrix(),
            "sources": {"model": "mixed-w0.70"},
        },
        "market": {
            "current_market": {"p_market": [0.44, 0.29, 0.27], "overround": 1.08},
        },
    }


FB_SCHEMA = [
    """CREATE TABLE odds_1x2 (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT, company_id TEXT,
        live_home_win REAL, live_draw REAL, live_away_win REAL, created_at TEXT)""",
    """CREATE TABLE odds_asian_current (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT NOT NULL, company_id TEXT, is_closed INTEGER DEFAULT 0,
        live_handicap_value REAL, live_home_water REAL, live_away_water REAL,
        created_at TEXT)""",
    """CREATE TABLE odds_overdown_current (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT NOT NULL, company_id TEXT, is_closed INTEGER DEFAULT 0,
        live_total_line_value REAL, live_over_water REAL, live_under_water REAL,
        created_at TEXT)""",
]


def make_football_db(path: Path, match_id: str = "1001", with_quotes: bool = True) -> None:
    """建表；with_quotes=False 时为空表（无任何报价）。"""
    conn = sqlite3.connect(str(path))
    try:
        for sql in FB_SCHEMA:
            conn.execute(sql)
        if not with_quotes:
            conn.commit()
            return
        conn.execute(
            """INSERT INTO odds_1x2 (match_id, company_name, company_id,
                live_home_win, live_draw, live_away_win, created_at)
               VALUES (?, '36*', 'c1', 2.18, 3.6, 4.5, '2026-08-11 11:00:00')""",
            (match_id,),
        )
        conn.execute(
            """INSERT INTO odds_1x2 (match_id, company_name, company_id,
                live_home_win, live_draw, live_away_win, created_at)
               VALUES (?, '10*', 'c2', 2.0, 3.3, 3.9, '2026-08-11 11:01:00')""",
            (match_id,),
        )
        conn.execute(
            """INSERT INTO odds_asian_current (match_id, company_name, company_id,
                live_handicap_value, live_home_water, live_away_water, created_at)
               VALUES (?, '亚1', 'a1', 0.5, 1.05, 0.80, '2026-08-11 11:00:00')""",
            (match_id,),
        )
        conn.execute(
            """INSERT INTO odds_overdown_current (match_id, company_name, company_id,
                live_total_line_value, live_over_water, live_under_water, created_at)
               VALUES (?, '大1', 'o1', 2.5, 0.92, 0.92, '2026-08-11 11:00:00')""",
            (match_id,),
        )
        conn.commit()
    finally:
        conn.close()
