"""
测试夹具：构造内存 SQLite 库（仅含质量判断查询所需的表/列），
以及各场景的插入 helper。表结构与 core/storage.init_db 一致（列子集）。
"""
import sqlite3
from datetime import datetime, timedelta

import pytest

from stage2_quality.checks import now_beijing

# 简化 schema：只保留质量判断查询用到的列
SCHEMA_SQLS = [
    """CREATE TABLE matches (
        match_id TEXT PRIMARY KEY, league_name TEXT, home_team TEXT, away_team TEXT,
        match_time_str TEXT, match_date TEXT, match_year INTEGER, match_state TEXT,
        sclass_id TEXT, lottery_id TEXT, raw_data TEXT
    )""",
    """CREATE TABLE odds_1x2 (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_id TEXT, company_name TEXT,
        init_home_win REAL, init_draw REAL, init_away_win REAL,
        live_home_win REAL, live_draw REAL, live_away_win REAL,
        home_prob REAL, draw_prob REAL, away_prob REAL, return_rate REAL
    )""",
    """CREATE TABLE odds_1x2_change (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_id TEXT, company_name TEXT, change_time_raw TEXT, event_time TEXT,
        minutes_to_kickoff INTEGER, source_is_pre_match INTEGER,
        home_win REAL, draw REAL, away_win REAL,
        home_prob REAL, draw_prob REAL, away_prob REAL, return_rate REAL
    )""",
    """CREATE TABLE odds_asian_change (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL, company_name TEXT NOT NULL,
        change_time_raw TEXT, event_time TEXT, minutes_to_kickoff INTEGER, score_raw TEXT,
        is_pre_match INTEGER DEFAULT 1, handicap_text TEXT, handicap_value REAL,
        home_water REAL, away_water REAL
    )""",
    """CREATE TABLE odds_overdown_change (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL, company_name TEXT NOT NULL,
        change_time_raw TEXT, event_time TEXT, minutes_to_kickoff INTEGER, score_raw TEXT,
        is_pre_match INTEGER DEFAULT 1, total_line_text TEXT, total_line_value REAL,
        over_water REAL, under_water REAL
    )""",
    """CREATE TABLE odds_asian_current (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL, company_name TEXT NOT NULL,
        company_name_raw TEXT, company_id TEXT, is_closed INTEGER DEFAULT 0,
        init_home_water REAL, init_handicap_text TEXT, init_handicap_value REAL,
        init_away_water REAL, init_change_time TEXT,
        live_home_water REAL, live_handicap_text TEXT, live_handicap_value REAL, live_away_water REAL
    )""",
    """CREATE TABLE odds_overdown_current (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL, company_name TEXT NOT NULL,
        company_name_raw TEXT, company_id TEXT, is_closed INTEGER DEFAULT 0,
        init_over_water REAL, init_total_line_text TEXT, init_total_line_value REAL,
        init_under_water REAL, init_change_time TEXT,
        live_over_water REAL, live_total_line_text TEXT, live_total_line_value REAL,
        live_under_water REAL
    )""",
]


def make_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    for sql in SCHEMA_SQLS:
        conn.execute(sql)
    return conn


@pytest.fixture
def conn():
    c = make_conn()
    yield c
    c.close()


@pytest.fixture
def cfg() -> dict:
    """默认配置（直接构造，不依赖磁盘 config.json）。"""
    from stage2_quality.config import DEFAULT_CONFIG
    from stage2_quality.config import _DEFAULT_SEVERITY
    return {**DEFAULT_CONFIG, "severity": dict(_DEFAULT_SEVERITY)}


# ── 插入 helper ──────────────────────────────────────────────

def insert_match(conn: sqlite3.Connection, match_id: str = "1001",
                 league_name: str = "英超", sclass_id: str = "628",
                 home_team: str = "主队A", away_team: str = "客队B",
                 match_time_str: str | None = None, match_date: str | None = None,
                 match_year: int | None = None, match_state: str = "未开始") -> dict:
    """插入比赛。默认开赛时间为「真实当前时间 + 1 天」，保证质量检查判为未开赛。"""
    # 未显式指定开赛时间时动态取未来时刻（与 now_beijing() 基准一致）
    if match_time_str is None or match_date is None or match_year is None:
        kick = now_beijing() + timedelta(days=1)
        match_time_str = match_time_str or kick.strftime("%H:%M")
        match_date = match_date or f"{kick.month}-{kick.day}"
        match_year = match_year or kick.year
    conn.execute(
        """INSERT INTO matches (match_id, league_name, home_team, away_team,
            match_time_str, match_date, match_year, match_state, sclass_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (match_id, league_name, home_team, away_team,
         match_time_str, match_date, match_year, match_state, sclass_id),
    )
    conn.commit()
    return {
        "match_id": match_id, "league_name": league_name, "sclass_id": sclass_id,
        "home_team": home_team, "away_team": away_team,
        "match_time_str": match_time_str, "match_date": match_date,
        "match_year": match_year, "match_state": match_state,
    }


def insert_odds_1x2(conn: sqlite3.Connection, match_id: str, n_companies: int,
                    complete: bool = True, return_rate: float = 93.0) -> None:
    """插入 n 家欧赔公司；complete=False 时三向即时赔率全为 NULL。
    概率/返还率按真实库口径存百分比（如 48.8 = 48.8%、93.0 = 93.0%）。"""
    for i in range(n_companies):
        if complete:
            conn.execute(
                """INSERT INTO odds_1x2 (match_id, company_id, company_name,
                    init_home_win, init_draw, init_away_win,
                    live_home_win, live_draw, live_away_win,
                    home_prob, draw_prob, away_prob, return_rate)
                   VALUES (?, ?, ?, 2.0, 3.2, 3.8, 1.9, 3.3, 3.9, 48.0, 27.0, 25.0, ?)""",
                (match_id, f"c{i}", f"公司{i}", return_rate),
            )
        else:
            conn.execute(
                """INSERT INTO odds_1x2 (match_id, company_id, company_name,
                    init_home_win, init_draw, init_away_win,
                    live_home_win, live_draw, live_away_win)
                   VALUES (?, ?, ?, 2.0, 3.2, 3.8, NULL, NULL, NULL)""",
                (match_id, f"c{i}", f"公司{i}"),
            )
    conn.commit()


def insert_1x2_snapshots(conn: sqlite3.Connection, match_id: str, n: int,
                         minutes_ago: int = 5, now: datetime | None = None,
                         home_prob: float = 48.0) -> None:
    """插入 n 条欧赔变化快照，最后一条距基准 now minutes_ago 分钟。
    快照表概率为百分比口径（如 48.0 = 48%），与真实库一致。"""
    now = now or now_beijing()
    for i in range(n):
        t = now - timedelta(minutes=minutes_ago + (n - 1 - i) * 3)
        conn.execute(
            """INSERT INTO odds_1x2_change (match_id, company_id, company_name,
                event_time, home_win, draw, away_win, home_prob, return_rate)
               VALUES (?, ?, ?, ?, 1.9, 3.3, 3.9, ?, 93.0)""",
            (match_id, f"c{i % 5}", f"公司{i % 5}", t.strftime("%Y-%m-%d %H:%M:%S"), home_prob),
        )
    conn.commit()


def insert_asian_current(conn: sqlite3.Connection, match_id: str, n: int,
                         closed: bool = False) -> None:
    for i in range(n):
        conn.execute(
            """INSERT INTO odds_asian_current (match_id, company_name, company_id,
                is_closed, live_handicap_text, live_handicap_value,
                live_home_water, live_away_water)
               VALUES (?, ?, ?, ?, '半球', 0.5, 0.90, 0.95)""",
            (match_id, f"亚{i}", f"a{i}", 1 if closed else 0),
        )
    conn.commit()


def insert_overdown_current(conn: sqlite3.Connection, match_id: str, n: int,
                            closed: bool = False) -> None:
    for i in range(n):
        conn.execute(
            """INSERT INTO odds_overdown_current (match_id, company_name, company_id,
                is_closed, live_total_line_text, live_total_line_value,
                live_over_water, live_under_water)
               VALUES (?, ?, ?, ?, '2.5', 2.5, 0.92, 0.92)""",
            (match_id, f"大{i}", f"o{i}", 1 if closed else 0),
        )
    conn.commit()


def insert_asian_snapshots(conn: sqlite3.Connection, match_id: str, n: int) -> None:
    now = now_beijing()
    for i in range(n):
        t = now - timedelta(minutes=5 + i)
        conn.execute(
            """INSERT INTO odds_asian_change (match_id, company_name, event_time,
                handicap_text, handicap_value, home_water, away_water)
               VALUES (?, ?, ?, '半球', 0.5, 0.90, 0.95)""",
            (match_id, f"亚{i % 3}", t.strftime("%Y-%m-%d %H:%M:%S")),
        )
    conn.commit()


def insert_overdown_snapshots(conn: sqlite3.Connection, match_id: str, n: int) -> None:
    now = now_beijing()
    for i in range(n):
        t = now - timedelta(minutes=5 + i)
        conn.execute(
            """INSERT INTO odds_overdown_change (match_id, company_name, event_time,
                total_line_text, total_line_value, over_water, under_water)
               VALUES (?, ?, ?, '2.5', 2.5, 0.92, 0.92)""",
            (match_id, f"大{i % 3}", t.strftime("%Y-%m-%d %H:%M:%S")),
        )
    conn.commit()


def setup_good_match(conn: sqlite3.Connection, match_id: str = "1001") -> dict:
    """构造一场全部检查通过的比赛。"""
    match = insert_match(conn, match_id=match_id)
    insert_odds_1x2(conn, match_id, 6)
    insert_1x2_snapshots(conn, match_id, 30)
    insert_asian_current(conn, match_id, 4)
    insert_overdown_current(conn, match_id, 4)
    insert_asian_snapshots(conn, match_id, 12)
    insert_overdown_snapshots(conn, match_id, 12)
    return match


def good_history() -> dict:
    """正常的联赛历史索引条目（英超：多赛季、高覆盖率、可训练）。"""
    return {
        "league_id": "628", "name": "英超", "country": "英格兰", "route": "leagues",
        "season_count": 12, "seasons": ["2014-2015", "2025-2026"],
        "finished_total": 4560, "match_total": 4750,
        "latest_season": "2025-2026",
        "latest_score_coverage_ratio": 0.95, "latest_trainable": True,
        "latest_coverage_status": "complete",
    }
