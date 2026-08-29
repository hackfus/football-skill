"""决策规则单元测试：10 条规则 + 优先级。"""
from datetime import datetime, timedelta

import pytest

from stage7_decision.rules import (
    evaluate, CandidateContext, is_cup,
    DECISION_CANDIDATE, DECISION_WAIT, DECISION_SKIP,
    R_EV_INSUFFICIENT, R_MODEL_MARKET_CONFLICT, R_NO_HISTORY, R_CUP_DISTORTION,
    R_RESEARCH_STALE,
    R_STALE_QUOTE, R_LINEUP_IMMINENT, R_KICKOFF_PASSED,
    R_QUOTE_CHANGED, R_QUOTE_GONE, R_DATA_ERROR, R_RESEARCH_MISSING,
    R_COLD_EV_CAP, R_LEAGUE_EXCLUDED,
)
from .conftest import NOW


def ctx(**kw) -> CandidateContext:
    """默认通过全部规则的上下文；测试用 kw 覆盖。"""
    base = dict(
        ev=0.15, edge_pp=5.0, selection="home", market_type="1x2",
        league_name="英超", kickoff="2026-08-11 20:00",
        quote_timestamp="2026-08-11 11:00:00",
        quote_odds=2.2, quote_water=None,
        team_n_games={"home": 10, "away": 10},
        research={"has_key_risks": False},
        quote_current={"odds": 2.2},
        now=NOW,
    )
    base.update(kw)
    return CandidateContext(**base)


# ── SKIP 组 ────────────────────────────────────────────────

def test_ev_insufficient(cfg):
    d, r = evaluate(ctx(ev=0.04), cfg)
    assert d == DECISION_SKIP and R_EV_INSUFFICIENT in r


def test_model_market_conflict(cfg):
    d, r = evaluate(ctx(edge_pp=12.0), cfg)
    assert d == DECISION_SKIP and R_MODEL_MARKET_CONFLICT in r
    # 负背离同样拦截（abs）
    d, r = evaluate(ctx(edge_pp=-12.0), cfg)
    assert d == DECISION_SKIP


def test_model_market_conflict_boundary(cfg):
    """edge 恰好 10 → 不触发（严格大于）。"""
    d, r = evaluate(ctx(edge_pp=10.0), cfg)
    assert d != DECISION_SKIP


def test_no_history_team(cfg):
    """队伍历史不足（<10 场）+ 背离 >10 → SKIP。

    2026-08-16 审计治理：任一方 n_games=0（零样本）→ 无条件 SKIP——
    模型对无历史球队是基线默认估计（Elo 初始值），概率不可信
    （实测极端 EV 均含零样本队伍）。
    """
    d, r = evaluate(ctx(edge_pp=12.0, team_n_games={"home": 0, "away": 20}), cfg)
    assert d == DECISION_SKIP and R_NO_HISTORY in r
    # 历史 5 场同样不足（运行证据：低级别联赛 5-10 场样本噪声巨大）
    d, r = evaluate(ctx(edge_pp=12.0, team_n_games={"home": 5, "away": 20}), cfg)
    assert d == DECISION_SKIP and R_NO_HISTORY in r
    # 双方历史充足 → 不触发（edge 10 恰好边界也不触发 conflict）
    d, r = evaluate(ctx(edge_pp=10.0, team_n_games={"home": 20, "away": 20}), cfg)
    assert d != DECISION_SKIP
    # 零样本治理（2026-08-16）：away 候选 + 主队 0 场 → 无条件 no_history
    # （不再依赖 edge>10 才拦截——模型对无历史主队的防守估计不可信）
    d, r = evaluate(ctx(edge_pp=3.0, selection="away",
                        team_n_games={"home": 0, "away": 20}), cfg)
    assert d == DECISION_SKIP and R_NO_HISTORY in r
    # 客队历史不足（1-9 场）+ 背离超阈值 → no_history
    d, r = evaluate(ctx(edge_pp=12.0, selection="away",
                        team_n_games={"home": 20, "away": 3}), cfg)
    assert d == DECISION_SKIP and R_NO_HISTORY in r


def test_cup_distortion(cfg):
    """杯赛阈值 5pp：欧冠 edge=7 → SKIP；联赛同背离 → 不触发。"""
    d, r = evaluate(ctx(league_name="欧冠杯", edge_pp=7.0), cfg)
    assert d == DECISION_SKIP and R_CUP_DISTORTION in r
    # 联赛 + 同背离（<10 不触发 conflict）→ 不 SKIP
    d, r = evaluate(ctx(league_name="英超", edge_pp=7.0), cfg)
    assert d != DECISION_SKIP


def test_quote_gone(cfg):
    d, r = evaluate(ctx(quote_current=None), cfg)
    assert d == DECISION_SKIP and R_QUOTE_GONE in r


def test_quote_changed(cfg):
    """报价漂移 >2% → SKIP。"""
    d, r = evaluate(ctx(quote_current={"odds": 2.3}), cfg)   # (2.3-2.2)/2.2 ≈ 4.5%
    assert d == DECISION_SKIP and R_QUOTE_CHANGED in r
    d, r = evaluate(ctx(quote_current={"odds": 2.24}), cfg)  # ≈ 1.8% 容差内
    assert d != DECISION_SKIP


def test_data_error(cfg):
    d, r = evaluate(ctx(quote_odds=1.0), cfg)
    assert d == DECISION_SKIP and R_DATA_ERROR in r
    # ah 候选缺水位
    d, r = evaluate(ctx(market_type="ah", quote_water=None,
                        quote_current={"water": 0.95}), cfg)
    assert d == DECISION_SKIP and R_DATA_ERROR in r


# ── WAIT 组 ────────────────────────────────────────────────

def test_stale_quote(cfg):
    d, r = evaluate(ctx(quote_timestamp="2026-08-11 10:00:00"), cfg)  # 120 分钟前
    assert d == DECISION_WAIT and R_STALE_QUOTE in r
    d, r = evaluate(ctx(quote_timestamp="2026-08-11 11:30:00"), cfg)  # 30 分钟前
    assert d != DECISION_WAIT
    # 时间戳缺失 → 保守 WAIT
    d, r = evaluate(ctx(quote_timestamp=None), cfg)
    assert d == DECISION_WAIT and R_STALE_QUOTE in r


def test_lineup_imminent(cfg):
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30"), cfg)  # now 12:00 → 30 分钟 < 90
    assert d == DECISION_WAIT and R_LINEUP_IMMINENT in r
    d, r = evaluate(ctx(kickoff="2026-08-11 20:00"), cfg)
    assert d != DECISION_WAIT


def test_key_risk_unconfirmed_not_blocking(cfg):
    """关键伤情未确认不阻塞（2026-08-13 决策语义修正）：
    伤情确认靠搜索不靠等待，WAIT 只用于时间可解的问题。
    风险信息经 key_risks 标记进入记录（渲染提示），决策照常。"""
    d, r = evaluate(ctx(research={"has_key_risks": True}), cfg)
    assert d == DECISION_CANDIDATE
    assert r == []
    d, r = evaluate(ctx(research={"has_key_risks": False}), cfg)
    assert d == DECISION_CANDIDATE


def test_research_never_blocks_quant_decision(cfg):
    """2026-08-17 架构重构：联网是信息增强，不是量化裁决——
    research 缺失/失败/过期/无 status 均不改变 CANDIDATE（annotation only）。"""
    for status in ("PENDING", "INSUFFICIENT", "FAILED", "STALE",
                   "NOT_REQUIRED", "COMPLETE", None):
        d, r = evaluate(ctx(research=None, research_status=status), cfg)
        assert d == DECISION_CANDIDATE, f"{status}: {r}"
        assert R_RESEARCH_MISSING not in r and R_RESEARCH_STALE not in r
    # 旧 ctx（无 status 字段）同样不阻塞
    d, r = evaluate(ctx(research=None), cfg)
    assert d == DECISION_CANDIDATE


def test_require_research_default_is_false_deprecated():
    """require_research 已废弃：默认 False，且不再有任何消费者。"""
    from stage7_decision.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["require_research"] is False

def test_require_research_default_is_false_deprecated():
    """require_research 已废弃：默认 False，且不再有任何消费者。"""
    from stage7_decision.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["require_research"] is False


def test_wait_reasons_stack(cfg):
    """WAIT 原因可叠加。"""
    d, r = evaluate(ctx(quote_timestamp="2026-08-11 09:00:00"), cfg)
    assert d == DECISION_WAIT
    assert R_STALE_QUOTE in r
    # 报价旧 + 开赛临近 → 两个 WAIT 原因叠加
    d, r = evaluate(ctx(quote_timestamp="2026-08-11 09:00:00",
                        kickoff="2026-08-11 12:30"), cfg)
    assert R_STALE_QUOTE in r and R_LINEUP_IMMINENT in r


# ── CANDIDATE / 优先级 ─────────────────────────────────────

def test_candidate_when_all_pass(cfg):
    d, r = evaluate(ctx(), cfg)
    assert d == DECISION_CANDIDATE
    assert r == []


def test_skip_beats_wait(cfg):
    """SKIP 优先于 WAIT：edge 冲突 + 报价旧 → SKIP。"""
    d, r = evaluate(ctx(edge_pp=25.0, quote_timestamp="2026-08-11 09:00:00"), cfg)
    assert d == DECISION_SKIP
    assert R_MODEL_MARKET_CONFLICT in r


def test_is_cup():
    assert is_cup("欧冠杯", {"cup_keywords": ["杯", "冠", "欧"]}) is True
    assert is_cup("英足总杯", {"cup_keywords": ["杯", "冠", "欧"]}) is True
    assert is_cup("英超", {"cup_keywords": ["杯", "冠", "欧"]}) is False
    assert is_cup(None, {"cup_keywords": ["杯", "冠", "欧"]}) is False


# ── 2026-08-14 P0/P1 时间与路径修复 ─────────────────────────

def test_kickoff_passed_skips_before_wait(cfg):
    """Bug12：已开赛（kickoff <= now）→ SKIP(kickoff_passed)，不再误入 WAIT。"""
    # 已开赛 5 分钟：旧实现 -5 < 90 → WAIT(lineup_imminent)
    d, r = evaluate(ctx(kickoff="2026-08-11 11:55"), cfg)   # now 12:00
    assert d == DECISION_SKIP
    assert R_KICKOFF_PASSED in r
    assert R_LINEUP_IMMINENT not in r
    # 恰好开赛时刻
    d, r = evaluate(ctx(kickoff="2026-08-11 12:00"), cfg)
    assert d == DECISION_SKIP and R_KICKOFF_PASSED in r
    # 未开赛但在 90 分钟内 → 仍 WAIT(lineup_imminent)
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30"), cfg)
    assert d == DECISION_WAIT and R_LINEUP_IMMINENT in r
    # kickoff 缺失 → 保守 SKIP（2026-08-16 审计：无法确认比赛未开赛，
    # 宁缺毋滥——已开赛比赛下注无执行意义）
    d, r = evaluate(ctx(kickoff=None), cfg)
    assert d == DECISION_SKIP and R_KICKOFF_PASSED in r


def test_site_timezone_not_os_timezone(monkeypatch, cfg):
    """Bug11：now 取自站点时区（site_timezone），与 OS 时区无关。

    Asia/Shanghai 与 UTC 恒差 8 小时：_site_now 必须落在站点时区。
    kickoff 判定使用同一口径的 now。"""
    from stage7_decision import rules
    from zoneinfo import ZoneInfo
    import datetime as _dt

    # _site_now 与站点时区 aware now 一致（naive 同口径）
    site = rules._site_now(cfg)
    ref = _dt.datetime.now(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
    assert abs((site - ref).total_seconds()) < 60
    # 与 UTC 相差约 8 小时——证明不是 OS/UTC 时区
    utc_now = _dt.datetime.now(ZoneInfo("UTC")).replace(tzinfo=None)
    assert abs((site - utc_now).total_seconds()) > 3600

    # 站点时区可配置：改 UTC 后 _site_now 跟随
    site_utc = rules._site_now({**cfg, "site_timezone": "UTC"})
    assert abs((site_utc - utc_now).total_seconds()) < 60

    # 固定站点 now → 判定正确（Bug12 联动：已开赛 SKIP / 临近 WAIT）
    monkeypatch.setattr(rules, "_site_now",
                        lambda cfg: _dt.datetime(2026, 8, 11, 12, 0, 0))
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30"), cfg)
    assert d == DECISION_WAIT and R_LINEUP_IMMINENT in r
    d, r = evaluate(ctx(kickoff="2026-08-11 11:55"), cfg)
    assert d == DECISION_SKIP and R_KICKOFF_PASSED in r


def test_precheck_data_error_priority_matches_evaluate():
    """回归（2026-08-15 审计发现）：data_error 优先级必须与静态规则一致。

    原 evaluate 中 data_error（第 4 步）先于 no_history/conflict（5-7 步）。
    全部报价字段无效 + conflict → 必须 SKIP data_error（而非 model_market_conflict）。
    部分报价无效 → precheck 保守 PASS（无法预知 pick 结果，留给 evaluate）。
    """
    from datetime import datetime
    from stage7_decision.rules import precheck, CandidateContext

    cfg = {"min_ev": 0.05, "edge_skip_pp": 10.0, "no_history_edge_pp": 10.0,
           "min_history_games": 10, "cup_edge_pp": 5.0, "cup_keywords": ["杯"],
           "quote_tolerance": 0.02, "quote_line_tolerance": 0.25,
           "stale_quote_minutes": 60, "kickoff_wait_minutes": 90,
           # 2026-08-17 P0：edge 连续化新键（悬崖消除）
           "edge_soft_start_pp": 10.0, "edge_hard_cap_pp": 20.0,
           "edge_penalty_per_pp": 0.5}
    now = datetime(2026, 8, 11, 12, 0)

    def mk(odds, edge):
        return CandidateContext(
            ev=0.15, edge_pp=edge, selection="home", market_type="1x2",
            league_name="英超", kickoff="2026-08-11 20:00",
            quote_timestamp="2026-08-11 11:00:00", quote_odds=odds,
            quote_water=None, quote_line=None,
            team_n_games={"home": 30, "away": 30},
            research={"has_intel": True}, is_cup=False, now=now)

    # 全无效 + conflict → data_error（原第 4 步优先级）
    assert precheck(mk(None, 25.0), cfg,
                    quotes=[{"odds": None}, {"odds": 1.0}]) \
        == ("SKIP", ["data_error"])
    # 部分无效（best 无效 + fallback 有效）→ 保守 PASS
    assert precheck(mk(None, 25.0), cfg,
                    quotes=[{"odds": None}, {"odds": 2.3}]) is None
    # 全有效 + conflict → model_market_conflict
    assert precheck(mk(2.2, 25.0), cfg,
                    quotes=[{"odds": 2.2}, {"odds": 2.4}]) \
        == ("SKIP", ["model_market_conflict"])


# ── 2026-08-15 lineup_imminent 收紧 ──────────────────────

def test_lineup_imminent_window_is_60(cfg):
    """kickoff_wait_minutes 默认 60：61 分钟不触发，59 分钟触发（research 未完成）。"""
    from stage7_decision.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["kickoff_wait_minutes"] == 60
    # 61 分钟（12:59 kickoff vs 12:00 now）→ 不 WAIT
    d, r = evaluate(ctx(kickoff="2026-08-11 13:01"), cfg)
    assert R_LINEUP_IMMINENT not in r
    # 59 分钟（12:59）→ WAIT（research 未完成 → 阵容风险未知）
    d, r = evaluate(ctx(kickoff="2026-08-11 12:59"), cfg)
    assert d == DECISION_WAIT and R_LINEUP_IMMINENT in r


def test_lineup_imminent_skipped_when_research_complete_no_lineup_risk(cfg):
    """coverage.lineup=FOUND_RELIABLE（有实际阵容情报）且无 lineup 风险 →
    临近开赛不再 WAIT（2026-08-16 B5：阵容已验证的唯一依据是 coverage）。"""
    research_ok = {"has_intel": True, "risks": [
        {"type": "motivation", "detail": "保级战意强"}],
        "coverage": {"lineup": "FOUND_RELIABLE", "injuries": "FOUND_RELIABLE",
                     "suspensions": "FOUND_RELIABLE"}}
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30",
                        research=research_ok,
                        research_status="COMPLETE"), cfg)
    assert R_LINEUP_IMMINENT not in r
    assert d == DECISION_CANDIDATE   # 无其他 WAIT 条件


def test_lineup_imminent_waits_when_no_lineup_coverage(cfg):
    """research COMPLETE 但无 coverage.lineup（没搜到阵容情报）→ 仍 WAIT。

    B5：没有搜到阵容情报 ≠ 已经确认没有阵容风险——不得通过
    "COMPLETE + 无 lineup 风险条目" 反推 lineup_risk_known。"""
    research_no_lineup = {"has_intel": True, "risks": [
        {"type": "motivation", "detail": "保级战意强"}],
        "coverage": {"injuries": "FOUND_RELIABLE",
                     "suspensions": "FOUND_RELIABLE"}}   # 无 lineup 维度覆盖
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30",
                        research=research_no_lineup,
                        research_status="COMPLETE"), cfg)
    assert d == DECISION_WAIT and R_LINEUP_IMMINENT in r


def test_lineup_imminent_waits_with_lineup_risk_no_coverage(cfg):
    """lineup 风险声明 + coverage 无阵容维度（没搜到阵容情报）→ 仍 WAIT。"""
    research_risky = {"has_intel": True, "risks": [
        {"type": "lineup", "detail": "密集赛程可能轮换"}],
        "coverage": {"injuries": "FOUND_RELIABLE"}}   # 无 lineup 维度
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30",
                        research=research_risky,
                        research_status="COMPLETE"), cfg)
    assert d == DECISION_WAIT and R_LINEUP_IMMINENT in r


def test_lineup_risk_entry_with_coverage_not_wait(cfg):
    """lineup 风险声明 + coverage.lineup 已可靠获取 → 不再等首发（不 WAIT）。

    2026-08-16：agent 的风险条目（如"可能轮换"）是有证据的声明，
    不代表首发未定——真正需要等首发的是 coverage.lineup 缺失。"""
    research = {"has_intel": True, "risks": [
        {"type": "lineup", "detail": "主队可能轮换"}],
        "coverage": {"injuries": "FOUND_RELIABLE",
                     "suspensions": "FOUND_RELIABLE",
                     "lineup": "FOUND_RELIABLE"}}
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30",
                        research=research,
                        research_status="COMPLETE"), cfg)
    assert d == DECISION_CANDIDATE, f"{d} {r}"


def test_lineup_imminent_still_waits_when_research_incomplete(cfg):
    """research 未完成（PENDING/INSUFFICIENT/None）→ 阵容风险未知 → 仍 WAIT。"""
    for status in ("PENDING", "INSUFFICIENT", "FAILED"):
        d, r = evaluate(ctx(kickoff="2026-08-11 12:30",
                            research_status=status), cfg)
        assert d == DECISION_WAIT and R_LINEUP_IMMINENT in r, status
    # research_status None（旧 ctx）→ 按未完成处理
    d, r = evaluate(ctx(kickoff="2026-08-11 12:30"), cfg)
    assert R_LINEUP_IMMINENT in r


# ── 2026-08-16 全链路审计治理：极端 EV / 友谊赛 / 零样本 ──────

def test_friendly_match_excluded(cfg):
    """球会友谊等黑名单赛事 → SKIP(league_excluded)（用户反馈：
    友谊赛不应进下注清单；与联网黑名单同源）。"""
    d, r = evaluate(ctx(league_name="球会友谊"), cfg)
    assert d == DECISION_SKIP and R_LEAGUE_EXCLUDED in r
    d, r = evaluate(ctx(league_name="国际友谊赛"), cfg)
    assert d == DECISION_SKIP and R_LEAGUE_EXCLUDED in r
    # 正常联赛不受影响
    d, r = evaluate(ctx(league_name="英超"), cfg)
    assert R_LEAGUE_EXCLUDED not in r


def test_cold_ev_cap_skips_absurd_ev(cfg):
    """背离冷门 EV > 30% → SKIP(cold_ev_cap)（用户报告 +556%/+151% 治理：
    模型幻觉特征——认为市场错 30pp+ 的真实市场几乎不存在）。"""
    ctx_h = ctx(selection="away", quote_odds=50.0, ev=5.56,
                long_shot=True, direction_divergence=True,
                prob_margin_pp=11.12,
                quote_quality={"tier": 4, "outlier": False, "isolated": False})
    d, r = evaluate(ctx_h, cfg)
    assert d == DECISION_SKIP and R_COLD_EV_CAP in r
    # margin 达标（≥8pp）但 EV 超上限 → 仍 SKIP（EV 上限优先于裕度放行）
    # 上限内（EV 30% 以下）→ 不受该规则拦截
    ctx_ok = ctx(selection="away", quote_odds=8.0, ev=0.25,
                 long_shot=True, direction_divergence=True,
                 prob_margin_pp=12.0,
                 quote_quality={"tier": 4, "outlier": False, "isolated": False})
    d2, r2 = evaluate(ctx_ok, cfg)
    assert R_COLD_EV_CAP not in r2


def test_zero_sample_skips_unconditionally(cfg):
    """任一方 n_games=0 → 无条件 SKIP（不依赖 edge 阈值）：
    苏女超主队 0 场 + away@50.0 EV+556% 场景。"""
    d, r = evaluate(ctx(selection="away", edge_pp=3.0, ev=0.15,
                        team_n_games={"home": 0, "away": 10}), cfg)
    assert d == DECISION_SKIP and R_NO_HISTORY in r
    # AH/OU 同样检查双方（对手无历史影响结算概率）
    d, r = evaluate(ctx(market_type="ou", selection="over", ev=0.10,
                        quote_odds=None, quote_water=0.95,
                        quote_current={"water": 0.95, "line": 2.5},
                        team_n_games={"home": 10, "away": 0}), cfg)
    assert d == DECISION_SKIP and R_NO_HISTORY in r
