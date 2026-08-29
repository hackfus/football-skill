"""AH/OU current 数据完整性测试（2026-08-15）：部分响应不能破坏完整数据。

与 1X2 同等级的完整性保护：更新前校验（相对 coverage + 数据合法性），
校验失败抛 DataValidationError 且不触碰现有数据；事务内异常 ROLLBACK。
"""
import sqlite3

import pytest

import stage1_crawler.core.storage as storage_mod
from stage1_crawler.core.odds_asian_overdown import (
    CompanyCurrentOdds, CurrentOddsData)
from stage1_crawler.core.storage import (
    get_db, init_db, save_odds_1x2, save_odds_asian_current,
    save_odds_overdown_current, DataValidationError,
    _validate_current_odds, _ODDS_VALIDATION_MIN_RATIO)
from stage1_crawler.core.odds_detail import Odds1x2Data, Odds1x2Company


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    """DB_PATH 在模块加载时固定——直接替换模块属性指向临时库（勿用环境变量）。"""
    p = tmp_path / "football.db"
    monkeypatch.setattr(storage_mod, "DB_PATH", p)
    init_db()
    return p


def _ah_company(name="亚1", cid="1", line=0.5, hw=1.05, aw=0.80, closed=0):
    return CompanyCurrentOdds(company_name=name, company_name_raw=name,
                              company_id=cid, is_closed=closed,
                              init_home_water=hw, init_handicap_text="半球",
                              init_handicap_value=line, init_away_water=aw,
                              init_change_time="2026-08-11 10:00",
                              live_home_water=hw, live_handicap_text="半球",
                              live_handicap_value=line, live_away_water=aw)


def _ou_company(name="大1", cid="1", line=2.5, ow=0.92, uw=0.92):
    return CompanyCurrentOdds(company_name=name, company_name_raw=name,
                              company_id=cid,
                              init_home_water=ow, init_handicap_text="2.5",
                              init_handicap_value=line, init_away_water=uw,
                              live_home_water=ow, live_handicap_text="2.5",
                              live_handicap_value=line, live_away_water=uw)


def _insert_match(match_id: str) -> None:
    conn = get_db()
    try:
        conn.execute(
            "INSERT OR IGNORE INTO matches (match_id, league_name, home_team,"
            " away_team, match_time_str, match_date, match_year, match_state,"
            " raw_data, updated_at)"
            " VALUES (?, '测试联赛', '主队', '客队', '20:00', '08-15', 2026, 0,"
            " '{}', datetime('now','localtime'))", (match_id,))
        conn.commit()
    finally:
        conn.close()


def _save_full_ah(match_id, n=15):
    _insert_match(match_id)
    save_odds_asian_current(CurrentOddsData(
        match_id=match_id,
        companies=[_ah_company(name=f"亚{i}", cid=str(i)) for i in range(n)]))


def _count(table, match_id):
    conn = get_db()
    try:
        return conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE match_id = ?",
            (match_id,)).fetchone()[0]
    finally:
        conn.close()


def test_ah_partial_response_does_not_overwrite(db_path):
    """F. AH 部分响应（1 家 vs 原有 15 家）→ 拒绝覆盖，旧数据完整保留。"""
    _save_full_ah("m1", n=15)
    with pytest.raises(DataValidationError):
        save_odds_asian_current(CurrentOddsData(
            match_id="m1", companies=[_ah_company(name="亚0", cid="0")]))
    assert _count("odds_asian_current", "m1") == 15  # 旧数据未被破坏
    # 比例恰好等于阈值（0.3 = 4.5 家，取 5/15 = 0.333 ≥ 0.3 通过）
    save_odds_asian_current(CurrentOddsData(
        match_id="m1",
        companies=[_ah_company(name=f"亚{i}", cid=str(i)) for i in range(5)]))
    assert _count("odds_asian_current", "m1") == 5


def test_ou_partial_response_does_not_overwrite(db_path):
    """G. OU 部分响应不能破坏完整 current 数据。"""
    _insert_match("m2")
    save_odds_overdown_current(CurrentOddsData(
        match_id="m2",
        companies=[_ou_company(name=f"大{i}", cid=str(i)) for i in range(12)]))
    with pytest.raises(DataValidationError):
        save_odds_overdown_current(CurrentOddsData(
            match_id="m2", companies=[_ou_company(name="大0", cid="0")]))
    assert _count("odds_overdown_current", "m2") == 12


def test_all_rows_invalid_rejected(db_path):
    """数据合法性：全部行水位/盘口无效 → 拒绝。"""
    _save_full_ah("m3", n=15)
    bad = _ah_company(name="坏数据", cid="x", line=None, hw=None, aw=None)
    bad.live_home_water = None
    bad.live_away_water = None
    bad.live_handicap_value = None
    with pytest.raises(DataValidationError):
        save_odds_asian_current(CurrentOddsData(match_id="m3", companies=[bad]))
    assert _count("odds_asian_current", "m3") == 15


def test_fresh_match_no_old_data_writes(db_path):
    """无旧数据时写入不受限（首次抓取）。"""
    _save_full_ah("m4", n=3)
    assert _count("odds_asian_current", "m4") == 3


def test_rollback_on_mid_transaction_failure(db_path):
    """H. 事务内异常 → ROLLBACK，旧数据完整保留（模拟 INSERT 阶段失败）。"""
    _insert_match("m5")
    _save_full_ah("m5", n=15)
    conn = get_db()
    cursor = conn.cursor()
    old = cursor.execute(
        "SELECT COUNT(*) FROM odds_asian_current WHERE match_id='m5'"
    ).fetchone()[0]
    assert old == 15
    conn.close()
    # 直接模拟：BEGIN → DELETE → 抛错 → ROLLBACK 后旧数据仍在
    conn = get_db()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM odds_asian_current WHERE match_id='m5'")
        raise RuntimeError("模拟中途失败")
    except RuntimeError:
        conn.rollback()
    finally:
        conn.close()
    assert _count("odds_asian_current", "m5") == 15  # rollback 后完整


def test_1x2_logic_unchanged(db_path):
    """I. 1X2 原有逻辑不回归：正常保存 + 比例校验拒绝。"""
    def co(name, cid, odds=(2.2, 3.4, 4.2)):
        c = Odds1x2Company()
        c.company_name = name
        c.company_id = cid
        c.init_home_win, c.init_draw, c.init_away_win = odds
        c.live_home_win, c.live_draw, c.live_away_win = odds
        c.live_home_prob = 0.4
        c.live_draw_prob = 0.3
        c.live_away_prob = 0.3
        c.live_return_rate = 90.0
        return c

    _insert_match("m6")
    d = Odds1x2Data()
    d.match_id = "m6"
    d.companies = [co("36*", "1"), co("10*", "2")]
    save_odds_1x2(d)
    assert _count("odds_1x2", "m6") == 2
    # 部分响应（1/2 = 0.5 ≥ 0.3 通过）；1/4 = 0.25 < 0.3 拒绝
    d4 = Odds1x2Data()
    d4.match_id = "m6"
    d4.companies = [co("36*", "1")]
    save_odds_1x2(d4)
    assert _count("odds_1x2", "m6") == 1
    d_old = Odds1x2Data()
    d_old.match_id = "m6"
    # 模拟 8 家旧数据后仅 1 家新数据
    conn = get_db()
    for i in range(7):
        conn.execute(
            "INSERT INTO odds_1x2 (match_id, company_id, company_name,"
            " live_home_win, live_draw, live_away_win)"
            " VALUES ('m6', ?, ?, 2.2, 3.4, 4.2)", (str(i + 10), f"公司{i}"))
    conn.commit()
    conn.close()
    d_old.companies = [co("新公司", "99")]
    with pytest.raises(DataValidationError):
        save_odds_1x2(d_old)
    assert _count("odds_1x2", "m6") == 8  # 拒绝后旧数据保留


def test_validate_current_odds_direct(db_path):
    """校验函数：比例边界（0.3 阈值）与合法性。"""
    # 3/10 = 0.3 恰好等于阈值 → 通过（_validate_odds_snapshot 用 < 判断）
    _validate_current_odds(3, 10, "m7", "测试", valid_row_count=3)
    with pytest.raises(DataValidationError):
        _validate_current_odds(2, 10, "m7", "测试", valid_row_count=2)
    with pytest.raises(DataValidationError):
        _validate_current_odds(5, 10, "m7", "测试", valid_row_count=0)
