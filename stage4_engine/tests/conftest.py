"""
阶段 4 测试夹具

- cfg：默认配置 + 路径全部指向 tmp_path
- make_football_db：构造 football.db 副本（比赛 + 多公司欧赔/亚盘/大小球 + 快照轨迹）
- make_training_db：构造 training.db（赛果 + 队伍名称）
- make_models：写 Elo/Poisson 模型文件 + registry champion（供 pipeline 的 load_defaults）
- make_quality_jsonl：阶段 2 质量结果
"""
import json
import sqlite3
from pathlib import Path

import pytest

from stage4_engine.config import DEFAULT_CONFIG
from stage3_model.elo import EloModel
from stage3_model.poisson import PoissonModel


@pytest.fixture
def cfg(tmp_path) -> dict:
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["training_db_path"] = tmp_path / "training.db"
    c["model_dir"] = tmp_path / "models"
    c["registry_db_path"] = tmp_path / "model_registry.db"
    c["football_db_path"] = tmp_path / "football.db"
    c["output_root"] = tmp_path / "output"
    c["context"]["min_baseline_matches"] = 3  # 测试数据量小
    return c


# ── football.db 副本 ─────────────────────────────────────────

FB_SCHEMA = [
    """CREATE TABLE matches (
        match_id TEXT PRIMARY KEY, league_name TEXT, sclass_id TEXT,
        home_team TEXT, away_team TEXT, match_date TEXT, match_time_str TEXT,
        match_year INTEGER, match_state TEXT)""",
    """CREATE TABLE analysis (
        match_id TEXT PRIMARY KEY, home_team_id TEXT, away_team_id TEXT)""",
    """CREATE TABLE odds_1x2 (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_id TEXT, company_name TEXT,
        init_home_win REAL, init_draw REAL, init_away_win REAL,
        live_home_win REAL, live_draw REAL, live_away_win REAL,
        home_prob REAL, draw_prob REAL, away_prob REAL, return_rate REAL)""",
    """CREATE TABLE odds_asian_current (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT NOT NULL, is_closed INTEGER DEFAULT 0,
        init_handicap_value REAL, init_home_water REAL, init_away_water REAL,
        live_handicap_value REAL, live_home_water REAL, live_away_water REAL)""",
    """CREATE TABLE odds_overdown_current (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT NOT NULL, is_closed INTEGER DEFAULT 0,
        init_total_line_value REAL, init_over_water REAL, init_under_water REAL,
        live_total_line_value REAL, live_over_water REAL, live_under_water REAL)""",
    """CREATE TABLE odds_1x2_change (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT NOT NULL, event_time TEXT, is_pre_match INTEGER DEFAULT 1,
        home_win REAL, draw REAL, away_win REAL,
        home_prob REAL, return_rate REAL)""",
    """CREATE TABLE odds_asian_change (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT NOT NULL, event_time TEXT, is_pre_match INTEGER DEFAULT 1,
        handicap_value REAL, home_water REAL, away_water REAL)""",
    """CREATE TABLE odds_overdown_change (
        id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
        company_name TEXT NOT NULL, event_time TEXT, is_pre_match INTEGER DEFAULT 1,
        total_line_value REAL, over_water REAL, under_water REAL)""",
]


def make_football_db(path: Path, match_id: str = "1001", n_companies: int = 5,
                     with_market: bool = True, with_analysis: bool = True) -> None:
    conn = sqlite3.connect(str(path))
    try:
        for sql in FB_SCHEMA:
            conn.execute(sql)
        conn.execute(
            """INSERT INTO matches (match_id, league_name, sclass_id, home_team, away_team,
                match_date, match_time_str, match_year, match_state)
               VALUES (?, '英超', '36', '主队A', '客队B', '8-11', '20:00', 2026, '未开始')""",
            (match_id,),
        )
        if with_analysis:
            conn.execute(
                "INSERT INTO analysis (match_id, home_team_id, away_team_id) VALUES (?, '27', '29')",
                (match_id,),
            )
        if with_market:
            for i in range(n_companies):
                conn.execute(
                    """INSERT INTO odds_1x2 (match_id, company_id, company_name,
                        init_home_win, init_draw, init_away_win,
                        live_home_win, live_draw, live_away_win,
                        home_prob, draw_prob, away_prob, return_rate)
                       VALUES (?, ?, ?, 2.0, 3.2, 3.8, 1.9, 3.3, 3.9, 48.8, 27.0, 24.2, 90.4)""",
                    (match_id, f"c{i}", f"公司{i}"),
                )
                conn.execute(
                    """INSERT INTO odds_asian_current (match_id, company_name,
                        init_handicap_value, init_home_water, init_away_water,
                        live_handicap_value, live_home_water, live_away_water)
                       VALUES (?, ?, 0.5, 0.90, 0.95, 0.5, 0.88, 0.97)""",
                    (match_id, f"亚{i}"),
                )
                conn.execute(
                    """INSERT INTO odds_overdown_current (match_id, company_name,
                        init_total_line_value, init_over_water, init_under_water,
                        live_total_line_value, live_over_water, live_under_water)
                       VALUES (?, ?, 2.5, 0.92, 0.92, 2.5, 0.95, 0.89)""",
                    (match_id, f"大{i}"),
                )
            # 欧赔快照轨迹：主胜概率 50.0 → 52.7（百分比口径，模拟资金涌向主队）
            for k in range(10):
                conn.execute(
                    """INSERT INTO odds_1x2_change (match_id, company_name, event_time,
                        home_win, draw, away_win, home_prob, return_rate)
                       VALUES (?, ?, ?, 2.0, 3.2, 3.8, ?, 0.93)""",
                    (match_id, "公司0", f"2026-08-11 12:{k:02d}:00",
                     50.0 + k * 0.3),
                )
            # 亚盘/大小球快照
            for k in range(5):
                conn.execute(
                    """INSERT INTO odds_asian_change (match_id, company_name, event_time,
                        handicap_value, home_water, away_water)
                       VALUES (?, '亚0', ?, 0.5, 0.90, 0.95)""",
                    (match_id, f"2026-08-11 13:0{k}:00"),
                )
                conn.execute(
                    """INSERT INTO odds_overdown_change (match_id, company_name, event_time,
                        total_line_value, over_water, under_water)
                       VALUES (?, '大0', ?, 2.5, 0.92, 0.92)""",
                    (match_id, f"2026-08-11 13:0{k}:00"),
                )
        conn.commit()
    finally:
        conn.close()


# ── training.db ──────────────────────────────────────────────

def make_training_db(path: Path, with_teams: bool = True) -> None:
    conn = sqlite3.connect(str(path))
    try:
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
        # 队伍 27 强、29 弱（历史赛果体现）；3 vs 29 为平局（联赛平局率>0）
        for i, (h, a, hs, as_, t) in enumerate([
            ("27", "1", 3, 0, "2026-01-01 12:00"),
            ("1", "27", 0, 2, "2026-01-08 12:00"),
            ("27", "2", 2, 1, "2026-01-15 12:00"),
            ("2", "27", 1, 2, "2026-01-22 12:00"),
            ("29", "3", 2, 1, "2026-01-05 12:00"),   # 主胜，保证主场优势信号
            ("3", "29", 1, 1, "2026-01-12 12:00"),
            ("27", "29", 2, 0, "2026-01-20 12:00"),
        ]):
            result = 0 if hs > as_ else (1 if hs == as_ else 2)
            conn.execute(
                """INSERT INTO matches_train (match_key, time, season, competition_id,
                    competition_name, route, country, is_neutral,
                    home_team_id, away_team_id, home_score, away_score, result)
                   VALUES (?, ?, '2025-2026', '36', '英超', 'leagues', '英格兰', 0, ?, ?, ?, ?, ?)""",
                (f"k{i}", t, h, a, hs, as_, result),
            )
        if with_teams:
            for tid, name in [("27", "主队A"), ("29", "客队B"), ("1", "队1"), ("2", "队2")]:
                conn.execute("INSERT INTO teams (team_id, names, last_seen) VALUES (?, ?, ?)",
                             (tid, json.dumps([name], ensure_ascii=False), "2026-01-20 12:00"))
        conn.commit()
    finally:
        conn.close()


# ── 模型文件 + registry ─────────────────────────────────────

def make_models(cfg: dict, weight_elo: float = 0.5) -> None:
    from stage3_model.registry import register_model, set_champion
    import hashlib

    elo = EloModel(draw_base=0.25)
    elo.update("27", "29", 0, "2026-01-20 12:00")
    elo.ratings["27"] = 1650.0
    elo.ratings["29"] = 1450.0
    elo_path = cfg["model_dir"] / "elo_ratings.json"
    elo.save(elo_path)

    pois = PoissonModel()
    pois.fit([
        {"competition_id": "36", "home_team_id": "27", "away_team_id": "29",
         "home_score": 2, "away_score": 0, "result": 0, "time": "2026-01-20 12:00"},
        {"competition_id": "36", "home_team_id": "29", "away_team_id": "27",
         "home_score": 0, "away_score": 2, "result": 2, "time": "2026-01-21 12:00"},
    ])
    poi_path = cfg["model_dir"] / "poisson_models.json"
    pois.save(poi_path)

    def _sha(path):
        # 与 producer（cmd_pipeline）同一格式：16 字符截断（Release Gate P0）
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]

    mid = register_model(cfg["registry_db_path"], "mixed", version="v-test",
                         trained_at="2026-08-11T00:00:00+08:00",
                         trained_until="2026-08-10 23:59",
                         params={"weight_elo": weight_elo},
                         weight_elo=weight_elo, weight_poisson=round(1 - weight_elo, 2),
                         status="valid",
                         elo_sha256=_sha(elo_path),
                         poisson_sha256=_sha(poi_path))
    set_champion(cfg["registry_db_path"], mid)


# ── quality.jsonl ────────────────────────────────────────────

def make_quality_jsonl(path: Path, n_passable: int = 2, n_fail: int = 1) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n_passable):
            f.write(json.dumps({
                "match_id": f"{1001 + i}", "league_name": "英超", "sclass_id": "36",
                "home_team": "主队A", "away_team": "客队B",
                "match_date": "8-11", "match_time_str": "20:00", "match_year": 2026,
                "match_state": "未开始", "verdict": "PASS", "passable": True,
                "risks": [], "checks": [],
            }, ensure_ascii=False) + "\n")
        for i in range(n_fail):
            f.write(json.dumps({
                "match_id": f"9000{i}", "league_name": "英超", "sclass_id": "36",
                "home_team": "主队A", "away_team": "客队B",
                "match_date": "8-11", "match_time_str": "20:00", "match_year": 2026,
                "match_state": "未开始", "verdict": "FAIL", "passable": False,
                "risks": ["测试"], "checks": [],
            }, ensure_ascii=False) + "\n")
