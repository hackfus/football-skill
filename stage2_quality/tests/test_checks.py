"""checks.py 各项检查的单元测试（含边界值）。"""
from datetime import datetime, timedelta

from stage2_quality.checks import (
    check_basic_info,
    check_kickoff_status,
    check_odds_1x2_exists,
    check_bookmaker_1x2_count,
    check_bookmaker_asian_count,
    check_odds_freshness,
    check_odds_sufficiency,
    check_asian_overdown_current,
    check_history_matches,
    check_history_coverage,
    run_all_checks,
)
from .conftest import (
    insert_match, insert_odds_1x2, insert_1x2_snapshots,
    insert_asian_current, insert_overdown_current,
    insert_asian_snapshots, insert_overdown_snapshots,
    setup_good_match, good_history,
)

NOW = datetime(2026, 8, 10, 15, 0, 0)


# ── kickoff_status ────────────────────────────────────────────

def test_kickoff_status_ok(conn, cfg):
    match = insert_match(conn)  # 动态未来时间
    r = check_kickoff_status(match, cfg, now=NOW)
    assert r.status == "ok"


def test_kickoff_status_past_fail(conn, cfg):
    match = insert_match(conn, match_date="8-9", match_time_str="20:00", match_year=2026)
    r = check_kickoff_status(match, cfg, now=NOW)
    assert r.status == "fail"
    assert "已开赛" in r.detail


def test_kickoff_status_unparsable_fail(conn, cfg):
    match = insert_match(conn, match_date="8-9", match_time_str="25:99", match_year=2026)
    r = check_kickoff_status(match, cfg, now=NOW)
    assert r.status == "fail"
    assert "无法解析" in r.detail


# ── basic_info ────────────────────────────────────────────────

def test_basic_info_ok(conn, cfg):
    match = insert_match(conn)
    r = check_basic_info(match, cfg)
    assert r.status == "ok"
    assert r.check_id == "basic_info"


def test_basic_info_missing_teams_fail(conn, cfg):
    match = insert_match(conn, home_team="")
    r = check_basic_info(match, cfg)
    assert r.status == "fail"
    assert "主队缺失" in r.detail


def test_basic_info_bad_time_warn(conn, cfg):
    match = insert_match(conn, match_time_str="25:99")
    r = check_basic_info(match, cfg)
    assert r.status == "warn"


def test_basic_info_bad_date_warn(conn, cfg):
    match = insert_match(conn, match_date="8")
    r = check_basic_info(match, cfg)
    assert r.status == "warn"


# ── odds_1x2_exists ───────────────────────────────────────────

def test_odds_exists_ok(conn, cfg):
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 6)
    r = check_odds_1x2_exists(conn, "1001", cfg)
    assert r.status == "ok"
    assert r.value["complete_companies"] == 6


def test_odds_exists_return_rate_percent_ok(conn, cfg):
    """真实库返还率为百分比口径（如 90.4），不应误报异常。"""
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 3, return_rate=90.4)
    r = check_odds_1x2_exists(conn, "1001", cfg)
    assert r.status == "ok"
    assert abs(r.value["avg_return_rate"] - 90.4) < 1e-9


def test_odds_exists_return_rate_abnormal_warn(conn, cfg):
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 3, return_rate=45.0)
    r = check_odds_1x2_exists(conn, "1001", cfg)
    assert r.status == "warn"
    assert "返还率" in r.detail


def test_odds_exists_empty_fail(conn, cfg):
    insert_match(conn)
    r = check_odds_1x2_exists(conn, "1001", cfg)
    assert r.status == "fail"
    assert r.value["rows"] == 0


def test_odds_exists_all_null_fail(conn, cfg):
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 6, complete=False)
    r = check_odds_1x2_exists(conn, "1001", cfg)
    assert r.status == "fail"


# ── bookmaker 数量（边界值） ──────────────────────────────────

def test_bookmaker_1x2_ok_at_threshold(conn, cfg):
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 5)   # == min_bookmakers_1x2
    r = check_bookmaker_1x2_count(conn, "1001", cfg)
    assert r.status == "ok"


def test_bookmaker_1x2_fail_below_threshold(conn, cfg):
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 4)
    r = check_bookmaker_1x2_count(conn, "1001", cfg)
    assert r.status == "fail"
    assert r.value["bookmakers"] == 4


def test_bookmaker_asian_fail_when_asian_missing(conn, cfg):
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 6)
    insert_overdown_current(conn, "1001", 4)   # 只有大小球，无亚盘
    r = check_bookmaker_asian_count(conn, "1001", cfg)
    assert r.status == "fail"
    assert "亚盘" in r.detail


def test_bookmaker_asian_ok(conn, cfg):
    insert_match(conn)
    insert_asian_current(conn, "1001", 3)
    insert_overdown_current(conn, "1001", 3)
    r = check_bookmaker_asian_count(conn, "1001", cfg)
    assert r.status == "ok"


# ── odds_freshness（now 注入，插入与检查共用同一基准） ────────

def test_freshness_ok(conn, cfg):
    insert_match(conn)
    insert_1x2_snapshots(conn, "1001", 5, minutes_ago=5, now=NOW)
    r = check_odds_freshness(conn, "1001", cfg, now=NOW)
    assert r.status == "ok"
    assert r.value["minutes_since_update"] == 5


def test_freshness_warn_stale(conn, cfg):
    insert_match(conn)
    insert_1x2_snapshots(conn, "1001", 5, minutes_ago=40, now=NOW)  # > 30 预警
    r = check_odds_freshness(conn, "1001", cfg, now=NOW)
    assert r.status == "warn"


def test_freshness_fail_expired(conn, cfg):
    insert_match(conn)
    insert_1x2_snapshots(conn, "1001", 5, minutes_ago=90, now=NOW)  # > 60 过期
    r = check_odds_freshness(conn, "1001", cfg, now=NOW)
    assert r.status == "fail"


def test_freshness_no_snapshot_fail(conn, cfg):
    insert_match(conn)
    r = check_odds_freshness(conn, "1001", cfg, now=NOW)
    assert r.status == "fail"


def test_freshness_probability_units_consistent(conn, cfg):
    """口径测试：当前值 48.0（百分比）vs 快照 48.0（百分比）→ 偏差 0pp。"""
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 6)                 # home_prob=48.0（百分比）
    insert_1x2_snapshots(conn, "1001", 5, minutes_ago=5, now=NOW, home_prob=48.0)
    r = check_odds_freshness(conn, "1001", cfg, now=NOW)
    assert r.status == "ok"
    assert r.value["current_vs_snapshot_home_prob_drift_pp"] == 0.0


def test_freshness_probability_units_drift_warn(conn, cfg):
    """快照 55.0 vs 当前 62.0（均百分比）→ 偏差 7pp > 5pp → warn。"""
    insert_match(conn)
    insert_odds_1x2(conn, "1001", 6)
    # 把当前值主胜概率改成 62.0
    conn.execute("UPDATE odds_1x2 SET home_prob = 62.0 WHERE match_id = ?", ("1001",))
    conn.commit()
    insert_1x2_snapshots(conn, "1001", 5, minutes_ago=5, now=NOW, home_prob=55.0)
    r = check_odds_freshness(conn, "1001", cfg, now=NOW)
    assert r.status == "warn"
    assert "概率偏差" in r.detail


# ── odds_sufficiency ──────────────────────────────────────────

def test_sufficiency_ok(conn, cfg):
    insert_match(conn)
    insert_1x2_snapshots(conn, "1001", 20)
    insert_asian_snapshots(conn, "1001", 10)
    insert_overdown_snapshots(conn, "1001", 10)
    r = check_odds_sufficiency(conn, "1001", cfg)
    assert r.status == "ok"


def test_sufficiency_fail_1x2_short(conn, cfg):
    insert_match(conn)
    insert_1x2_snapshots(conn, "1001", 19)
    insert_asian_snapshots(conn, "1001", 10)
    insert_overdown_snapshots(conn, "1001", 10)
    r = check_odds_sufficiency(conn, "1001", cfg)
    assert r.status == "fail"
    assert "snapshots_1x2" in r.detail


def test_sufficiency_fail_asian_short(conn, cfg):
    insert_match(conn)
    insert_1x2_snapshots(conn, "1001", 20)
    insert_asian_snapshots(conn, "1001", 9)
    insert_overdown_snapshots(conn, "1001", 10)
    r = check_odds_sufficiency(conn, "1001", cfg)
    assert r.status == "fail"


# ── asian_overdown_current ────────────────────────────────────

def test_asian_overdown_ok(conn, cfg):
    insert_match(conn)
    insert_asian_current(conn, "1001", 4)
    insert_overdown_current(conn, "1001", 4)
    r = check_asian_overdown_current(conn, "1001", cfg)
    assert r.status == "ok"


def test_asian_overdown_both_missing_fail(conn, cfg):
    insert_match(conn)
    r = check_asian_overdown_current(conn, "1001", cfg)
    assert r.status == "fail"


def test_asian_overdown_all_closed_warn(conn, cfg):
    insert_match(conn)
    insert_asian_current(conn, "1001", 4, closed=True)
    insert_overdown_current(conn, "1001", 4)
    r = check_asian_overdown_current(conn, "1001", cfg)
    assert r.status == "warn"
    assert "全部封盘" in r.detail


# ── history（info 级） ────────────────────────────────────────

def test_history_matches_ok(conn, cfg):
    match = insert_match(conn)
    r = check_history_matches(match, good_history(), cfg)
    assert r.status == "ok"


def test_history_matches_none_warn(conn, cfg):
    match = insert_match(conn)
    r = check_history_matches(match, None, cfg)
    assert r.status == "warn"
    assert "未收录" in r.detail


def test_history_matches_low_warn(conn, cfg):
    match = insert_match(conn)
    hist = good_history()
    hist["finished_total"] = 10
    r = check_history_matches(match, hist, cfg)
    assert r.status == "warn"


def test_history_coverage_ok(conn, cfg):
    match = insert_match(conn)
    r = check_history_coverage(match, good_history(), cfg)
    assert r.status == "ok"


def test_history_coverage_warns(conn, cfg):
    match = insert_match(conn)
    hist = good_history()
    hist["season_count"] = 1
    hist["latest_score_coverage_ratio"] = 0.5
    hist["latest_trainable"] = False
    r = check_history_coverage(match, hist, cfg)
    assert r.status == "warn"
    assert "赛季" in r.detail and "训练" in r.detail


# ── run_all_checks 集成 ───────────────────────────────────────

def test_run_all_checks_good_match(conn, cfg):
    match = setup_good_match(conn)
    checks = run_all_checks(conn, match, cfg, good_history(), now=NOW)
    assert len(checks) == 10
    assert all(c.status == "ok" for c in checks)


def test_run_all_checks_history_none_keeps_others_ok(conn, cfg):
    """无历史数据不应影响市场/赔率类检查。"""
    match = setup_good_match(conn)
    checks = run_all_checks(conn, match, cfg, None, now=NOW)
    statuses = {c.check_id: c.status for c in checks}
    assert statuses["history_matches"] == "warn"
    assert statuses["history_coverage"] == "warn"
    assert statuses["odds_1x2_exists"] == "ok"
    assert statuses["odds_freshness"] == "ok"
