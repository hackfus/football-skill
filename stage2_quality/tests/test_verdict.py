"""verdict.py 判定聚合与输出测试。"""
import json
from datetime import datetime, timedelta

import pytest

from stage2_quality.checks import CheckResult
from stage2_quality.verdict import (
    aggregate_verdict, build_record, summarize,
    write_outputs, load_quality_jsonl, filter_passable,
)
from .conftest import setup_good_match, good_history

from stage2_quality.checks import run_all_checks


def _check(check_id, status, severity):
    return CheckResult(check_id, "测试项", status, severity, {"v": 1}, "测试明细")


# ── 聚合规则 ──────────────────────────────────────────────────

def test_aggregate_all_ok_pass():
    verdict, risks = aggregate_verdict([
        _check("a", "ok", "critical"),
        _check("b", "ok", "normal"),
        _check("c", "ok", "info"),
    ])
    assert verdict == "PASS"
    assert risks == []


def test_aggregate_critical_fail_fail():
    verdict, risks = aggregate_verdict([
        _check("a", "fail", "critical"),
        _check("b", "ok", "normal"),
    ])
    assert verdict == "FAIL"
    assert len(risks) == 1


def test_aggregate_normal_fail_conditional():
    verdict, risks = aggregate_verdict([
        _check("a", "ok", "critical"),
        _check("b", "fail", "normal"),
    ])
    assert verdict == "CONDITIONAL"
    assert len(risks) == 1


def test_aggregate_critical_warn_conditional():
    verdict, _ = aggregate_verdict([
        _check("a", "warn", "critical"),
        _check("b", "ok", "normal"),
    ])
    assert verdict == "CONDITIONAL"


def test_aggregate_info_warn_keeps_pass():
    """info 级 warn 不降级，但出现在风险提示中。"""
    verdict, risks = aggregate_verdict([
        _check("a", "ok", "critical"),
        _check("b", "warn", "info"),
    ])
    assert verdict == "PASS"
    assert len(risks) == 1


def test_aggregate_multiple_critical_fail_lists_all():
    _, risks = aggregate_verdict([
        _check("a", "fail", "critical"),
        _check("b", "fail", "critical"),
    ])
    assert len(risks) == 2


# ── 端到端：run_all_checks → aggregate ────────────────────────

def test_e2e_good_match_pass(conn, cfg):
    match = setup_good_match(conn)
    checks = run_all_checks(conn, match, cfg, good_history(), now=datetime(2026, 8, 10, 15, 0, 0))
    verdict, risks = aggregate_verdict(checks)
    assert verdict == "PASS"
    assert risks == []


def test_e2e_no_odds_fail(conn, cfg):
    from .conftest import insert_match
    match = insert_match(conn)
    checks = run_all_checks(conn, match, cfg, None, now=datetime(2026, 8, 10, 15, 0, 0))
    verdict, risks = aggregate_verdict(checks)
    assert verdict == "FAIL"
    assert any("欧赔" in r or "无欧赔" in r for r in risks)


def test_e2e_history_missing_conditional_not_fail(conn, cfg):
    """正常赔率数据 + 无历史 → CONDITIONAL（历史是 info，不降级则 PASS）"""
    match = setup_good_match(conn)
    checks = run_all_checks(conn, match, cfg, None, now=datetime(2026, 8, 10, 15, 0, 0))
    verdict, risks = aggregate_verdict(checks)
    # 历史 warn 是 info 级 → 不降级 → PASS
    assert verdict == "PASS"
    assert len(risks) == 2


# ── build_record / 输出 ───────────────────────────────────────

def test_build_record_fields(conn, cfg):
    match = setup_good_match(conn)
    checks = run_all_checks(conn, match, cfg, good_history())
    verdict, risks = aggregate_verdict(checks)
    rec = build_record(match, checks, verdict, risks, good_history())
    assert rec["match_id"] == "1001"
    assert rec["verdict"] == "PASS"
    assert rec["passable"] is True
    assert rec["history"]["league_id"] == "628"
    assert len(rec["checks"]) == 10
    assert all({"check_id", "status", "severity", "value", "detail"} <= set(c.keys())
               for c in rec["checks"])


def test_write_and_load_roundtrip(tmp_path, conn, cfg):
    match = setup_good_match(conn)
    checks = run_all_checks(conn, match, cfg, good_history())
    verdict, risks = aggregate_verdict(checks)
    rec = build_record(match, checks, verdict, risks, good_history())
    # 加一场 FAIL
    from .conftest import insert_match as im
    m2 = im(conn, match_id="1002")
    c2 = run_all_checks(conn, m2, cfg, None)
    v2, r2 = aggregate_verdict(c2)
    rec2 = build_record(m2, c2, v2, r2, None)

    paths = write_outputs([rec, rec2], tmp_path / "run1")
    loaded = load_quality_jsonl(paths["jsonl"])
    assert len(loaded) == 2

    # 每行可独立 json.loads
    with open(paths["jsonl"], encoding="utf-8") as f:
        for line in f:
            assert json.loads(line)["match_id"]

    summary = summarize(loaded)
    assert summary["total_matches"] == 2
    assert summary["verdict_counts"]["PASS"] == 1
    assert summary["verdict_counts"]["FAIL"] == 1
    assert summary["passable_count"] == 1
    assert summary["check_fail_counts"]["odds_1x2_exists"] == 1

    # summary.json 可读
    with open(paths["summary"], encoding="utf-8") as f:
        assert json.load(f)["total_matches"] == 2


def test_filter_passable():
    recs = [{"verdict": "PASS"}, {"verdict": "CONDITIONAL"}, {"verdict": "FAIL"}]
    passed = filter_passable(recs)
    assert [r["verdict"] for r in passed] == ["PASS", "CONDITIONAL"]
