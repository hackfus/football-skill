"""Team Resolver 回归测试（2026-08-16，Problem C）。

同名多 team_id 禁止 first-win：
  1. 有 competition/country 上下文 → scoped 正确解析
  2. 无足够上下文 → ambiguous（None，不猜）
  3. 绝不永远选择 first inserted team
  4. 唯一名称继续 exact 解析
  5. alias 映射（一队多名）不破坏
"""
import json
import sqlite3

from stage4_engine.team_resolver import (TeamResolver, STATUS_EXACT,
                                         STATUS_SCOPED, STATUS_AMBIGUOUS,
                                         STATUS_UNRESOLVED)


def _make_db(path):
    """构造 training.db：
      A「银河队」→ 联赛 36（英格兰）
      B「银河队」→ 联赛 99（西班牙）      ← 与 A 同名
      C「独名队」→ 联赛 36（英格兰）      ← 唯一名称
      D「别名队」/「正式名队」→ 联赛 36   ← alias 一队多名
    A 先插入（first inserted）——解析绝不能默认选它。
    """
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE matches_train (
            match_key TEXT PRIMARY KEY, time TEXT NOT NULL, season TEXT,
            competition_id TEXT, competition_name TEXT, route TEXT, country TEXT,
            stage_name TEXT, round_text TEXT, is_neutral INTEGER DEFAULT 0,
            home_team_id TEXT, away_team_id TEXT,
            home_score INTEGER, away_score INTEGER, result INTEGER);
        CREATE TABLE teams (
            team_id TEXT PRIMARY KEY, names TEXT NOT NULL, last_seen TEXT);
    """)
    teams = [("A", ["银河队"]), ("B", ["银河队"]), ("C", ["独名队"]),
             ("D", ["别名队", "正式名队"])]
    for tid, names in teams:
        conn.execute("INSERT INTO teams VALUES (?, ?, ?)",
                     (tid, json.dumps(names, ensure_ascii=False), "2026-01-01 10:00"))
    matches = [
        # (key, time, comp, country, home, away)
        ("k1", "2026-01-01 10:00", "36", "英格兰", "A", "C"),
        ("k2", "2026-01-02 10:00", "36", "英格兰", "C", "D"),
        ("k3", "2026-01-03 10:00", "99", "西班牙", "B", "C"),
    ]
    for i, (key, t, comp, country, h, a) in enumerate(matches):
        conn.execute(
            """INSERT INTO matches_train (match_key, time, season, competition_id,
                competition_name, route, country, is_neutral,
                home_team_id, away_team_id, home_score, away_score, result)
               VALUES (?, ?, '2025-2026', ?, 'L', 'leagues', ?, 0, ?, ?, 1, 0, 0)""",
            (key, t, comp, country, h, a))
    conn.commit()
    conn.close()


def _resolver(tmp_path):
    db = tmp_path / "tr.db"
    _make_db(db)
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    return TeamResolver(conn), conn


# ── 1. scoped resolution ────────────────────────────────────

def test_scoped_by_competition(tmp_path):
    res, conn = _resolver(tmp_path)
    try:
        tid, status = res.resolve("银河队", competition_id="36")
        assert (tid, status) == ("A", STATUS_SCOPED)
        tid, status = res.resolve("银河队", competition_id="99")
        assert (tid, status) == ("B", STATUS_SCOPED)
    finally:
        conn.close()


def test_scoped_by_country(tmp_path):
    res, conn = _resolver(tmp_path)
    try:
        tid, status = res.resolve("银河队", country="西班牙")
        assert (tid, status) == ("B", STATUS_SCOPED)
        tid, status = res.resolve("银河队", country="英格兰")
        assert (tid, status) == ("A", STATUS_SCOPED)
    finally:
        conn.close()


# ── 2. ambiguous：无足够上下文 ──────────────────────────────

def test_ambiguous_without_context(tmp_path):
    res, conn = _resolver(tmp_path)
    try:
        tid, status = res.resolve("银河队")
        assert tid is None
        assert status == STATUS_AMBIGUOUS
    finally:
        conn.close()


def test_ambiguous_unknown_competition(tmp_path):
    """competition 无命中且无 country → ambiguous（不猜测）。"""
    res, conn = _resolver(tmp_path)
    try:
        tid, status = res.resolve("银河队", competition_id="55")
        assert (tid, status) == (None, STATUS_AMBIGUOUS)
    finally:
        conn.close()


# ── 3. 绝不 first-win ───────────────────────────────────────

def test_never_returns_first_inserted_team(tmp_path):
    """A 先插入（first inserted），无上下文时绝不能选 A。"""
    res, conn = _resolver(tmp_path)
    try:
        tid, status = res.resolve("银河队")
        assert tid != "A", "first-win 静默选择第一队"
        assert status == STATUS_AMBIGUOUS
    finally:
        conn.close()


# ── 4. 唯一名称 exact ───────────────────────────────────────

def test_unique_name_resolves_exact(tmp_path):
    res, conn = _resolver(tmp_path)
    try:
        tid, status = res.resolve("独名队")
        assert (tid, status) == ("C", STATUS_EXACT)
    finally:
        conn.close()


def test_unknown_name_unresolved(tmp_path):
    res, conn = _resolver(tmp_path)
    try:
        tid, status = res.resolve("不存在的队")
        assert (tid, status) == (None, STATUS_UNRESOLVED)
        assert res.resolve("") == (None, STATUS_UNRESOLVED)
    finally:
        conn.close()


# ── 5. alias 映射不破坏 ─────────────────────────────────────

def test_alias_names_map_to_same_team(tmp_path):
    """一队多名：两个别名都解析到同一 team_id（exact）。"""
    res, conn = _resolver(tmp_path)
    try:
        t1, s1 = res.resolve("别名队")
        t2, s2 = res.resolve("正式名队")
        assert s1 == s2 == STATUS_EXACT
        assert t1 == t2 == "D"
    finally:
        conn.close()


# ── competition → country ───────────────────────────────────

def test_competition_country_lookup(tmp_path):
    res, conn = _resolver(tmp_path)
    try:
        assert res.competition_country("36") == "英格兰"
        assert res.competition_country("99") == "西班牙"
        assert res.competition_country("777") is None
    finally:
        conn.close()
