"""Context Engine 单元测试：基线、无泄漏、风格向量。"""
import sqlite3

from stage4_engine.context_engine import ContextEngine
from .conftest import make_training_db


def _engine(tmp_path, cfg) -> tuple[ContextEngine, sqlite3.Connection]:
    make_training_db(tmp_path / "training.db")
    conn = sqlite3.connect(str(tmp_path / "training.db"))
    conn.row_factory = sqlite3.Row
    return ContextEngine(conn, cfg), conn


def test_league_baseline(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    base = engine.league_baseline("36", "2099-01-01 00:00")
    assert base is not None
    assert base["n_matches"] == 7
    assert base["home_win_rate"] > base["away_win_rate"]  # 主场优势
    assert 0 < base["draw_rate"] < 1
    conn.close()


def test_league_baseline_insufficient(tmp_path, cfg):
    """无该联赛数据 → None。"""
    engine, conn = _engine(tmp_path, cfg)
    assert engine.league_baseline("999", "2099-01-01 00:00") is None
    conn.close()


def test_home_advantage_pp(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    base = engine.league_baseline("36", "2099-01-01 00:00")
    ha = engine.home_advantage(base)
    assert ha > 0  # 合成数据主队强
    assert engine.home_advantage(None) is None
    conn.close()


def test_style_vector(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    sv = engine.style_vector("27", "2099-01-01 00:00")
    assert sv["n_games"] == 5  # 27 出场 5 场
    assert sv["attack"] > sv["defence"]  # 强队攻强守弱
    assert sv["form"] is not None and 0 <= sv["form"] <= 1
    conn.close()


def test_style_vector_no_data(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    sv = engine.style_vector("999", "2099-01-01 00:00")
    assert sv["n_games"] == 0
    assert sv["attack"] is None
    conn.close()


def test_no_leakage_future_matches(tmp_path, cfg):
    """无泄漏：before_ts 之后的赛果不影响窗口统计。"""
    engine, conn = _engine(tmp_path, cfg)
    sv_before = engine.style_vector("27", "2026-01-15 12:00")
    # 篡改未来赛果（2026-01-20 的 27 vs 29 改为 0:5 惨败）
    conn.execute("UPDATE matches_train SET home_score=0, away_score=5, result=2 "
                 "WHERE match_key='k6'")
    conn.commit()
    sv_after = engine.style_vector("27", "2026-01-15 12:00")
    assert sv_before == sv_after  # 未受未来赛果影响
    conn.close()


def test_run_output_structure(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    result = engine.run({"competition_id": "36", "home_team_id": "27",
                         "away_team_id": "29", "time": "2026-02-01 12:00",
                         "is_neutral": 0})
    assert "league" in result and "home_advantage_pp" in result
    assert set(result["teams"].keys()) == {"home", "away"}
    conn.close()
