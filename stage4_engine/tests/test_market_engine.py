"""Market Engine 单元测试：六组特征、口径换算、缺数据处理。"""
import sqlite3

from stage4_engine.market_engine import MarketEngine
from .conftest import make_football_db


def _engine(tmp_path, cfg, **kw) -> tuple[MarketEngine, sqlite3.Connection]:
    make_football_db(tmp_path / "football.db", **kw)
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.row_factory = sqlite3.Row
    return MarketEngine(conn, cfg), conn


def test_current_market(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    r = engine.run("1001")
    cm = r["current_market"]
    assert not cm.get("unavailable")
    # 去水验证：1.9/3.3/3.9 → 1/1.9=0.5263, 1/3.3=0.3030, 1/3.9=0.2564 → 归一
    inv = [1 / 1.9, 1 / 3.3, 1 / 3.9]
    s = sum(inv)
    expected = [round(x / s, 6) for x in inv]
    assert cm["p_market"][0] == expected[0]
    assert cm["p_market"][2] == expected[2]
    assert abs(sum(cm["p_market"]) - 1.0) < 1e-6
    assert cm["overround"] > 1.0  # 抽水
    assert cm["n_companies"] == 5
    assert cm["dispersion"] is not None
    conn.close()


def test_movement_1x2(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    r = engine.run("1001")
    mv = r["movement_1x2"]
    assert not mv.get("unavailable")
    # 初盘 2.0/3.2/3.8 → 即时 1.9/3.3/3.9：主胜概率上升
    assert mv["home_probability_delta_pp"] > 0
    assert mv["away_probability_delta_pp"] < 0
    conn.close()


def test_asian_handicap(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    r = engine.run("1001")
    ah = r["asian_handicap"]
    assert ah["open_line"] == 0.5 and ah["current_line"] == 0.5
    assert ah["line_delta"] == 0.0
    assert abs(ah["home_price_delta"] - (0.88 - 0.90)) < 1e-9  # 主水下降
    conn.close()


def test_overdown(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    r = engine.run("1001")
    od = r["overdown"]
    assert od["open_total"] == 2.5 and od["current_total"] == 2.5
    assert abs(od["over_price_delta"] - (0.95 - 0.92)) < 1e-9  # 大球水位上升
    conn.close()


def test_movement_structure(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    r = engine.run("1001")
    ms = r["movement_structure"]
    # 1X2 快照：0.50 → 0.527 单调上升 → velocity > 0、reversal = 0
    s = ms["1x2"]
    assert s["velocity_pph"] > 0
    assert s["reversal_count"] == 0
    assert s["volatility"] is not None
    assert s["n_points"] == 10
    assert ms["asian_line"]["n_points"] == 5
    assert ms["overdown_water"]["n_points"] == 5
    conn.close()


def test_movement_structure_insufficient(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg, with_market=False)
    r = engine.run("1001")
    assert r["movement_structure"]["1x2"]["unavailable"] is True
    assert r["current_market"]["unavailable"] is True
    conn.close()


def test_cross_market_alignment(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    r = engine.run("1001")
    cm_x = r["cross_market"]
    assert not cm_x.get("unavailable")
    # AH cover：0.88/0.97 水位 → q=1/(1+water)：q_h=1/1.88, q_a=1/1.97
    # 主队 cover = q_h/(q_h+q_a) ≈ 0.5117（方向回归：低水侧概率更高）
    assert "alignment_1x2_ah_pp" in cm_x
    assert "alignment_1x2_ou_pp" in cm_x
    assert "alignment_ah_ou_pp" in cm_x
    assert cm_x["bookmaker_divergence"]["1x2_home_prob"] is not None
    conn.close()


def test_ah_cover_probability_direction(tmp_path, cfg):
    """AH 去水概率方向回归：主队水低（热）→ 主队 cover 概率 > 50%。

    conftest 即时水位 0.88/0.97：q_h=1/1.88=0.53191, q_a=1/1.97=0.50761
    → cover = q_h/(q_h+q_a) = 0.51169（旧实现返回 q_a/(q_h+q_a)=0.48831）"""
    engine, conn = _engine(tmp_path, cfg)
    engine.run("1001")
    cover = engine._ah_cover_probability()
    q_h = 1.0 / (1.0 + 0.88)
    q_a = 1.0 / (1.0 + 0.97)
    expected = round(q_h / (q_h + q_a), 6)
    assert cover is not None
    assert abs(cover - expected) < 1e-6
    assert expected > 0.5  # 低水侧 cover 概率应超过 50%
    conn.close()


def test_ou_over_probability_direction(tmp_path, cfg):
    """OU 去水概率方向回归：大球水低（热）→ 大球概率 > 50%。"""
    engine, conn = _engine(tmp_path, cfg)
    engine.run("1001")
    over = engine._ou_over_probability()
    # 即时 0.95/0.89：q_o=1/1.95=0.51282, q_u=1/1.89=0.52910
    # → over = q_o/(q_o+q_u) = 0.49218（大球水更高 → 概率更低）
    q_o = 1.0 / (1.0 + 0.95)
    q_u = 1.0 / (1.0 + 0.89)
    expected = round(q_o / (q_o + q_u), 6)
    assert over is not None
    assert abs(over - expected) < 1e-6
    assert expected < 0.5
    conn.close()


def test_no_market_all_unavailable(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg, with_market=False)
    r = engine.run("1001")
    assert r["current_market"]["unavailable"] is True
    assert r["asian_handicap"]["unavailable"] is True
    assert r["overdown"]["unavailable"] is True
    assert r["movement_1x2"]["unavailable"] is True
    assert r["cross_market"]["unavailable"] is True
    conn.close()


def test_probability_units_consistency(tmp_path, cfg):
    """口径：odds_1x2 的 home_prob 是百分比（48.8），快照是小数——引擎一律用去水自算。"""
    engine, conn = _engine(tmp_path, cfg)
    r = engine.run("1001")
    p_market_home = r["current_market"]["p_market"][0]
    assert 0.3 < p_market_home < 0.7  # 在合理小数范围（不会被百分比 48.8 污染）
    conn.close()
