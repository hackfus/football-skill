"""EVENT-TIME 投注回测测试（2026-08-17 P0）。

覆盖：
1. assert_no_future_info：未来信息自动断言（分钟粒度）
2. settle_bet：复用生产结算语义（1X2 / AH / OU，quarter 拆半、push 全退、
   away 对称翻转）
3. bootstrap_ci：样本 <20 → INSUFFICIENT；>=20 → 确定性 CI
4. max_drawdown：时间排序累计权益回撤
5. ev_calibration_check：单调性检查（n>=5 才参与判定）
6. load_event_time_market_data：决策时点前最后可见报价（每公司 / 每
   (公司,线)），minutes_to_kickoff >= lead 过滤，非全轨迹注入
7. build_event_time_db：生产同构 schema
8. 集成（真实数据）：run_betting_backtest 每场 ≤1 EXECUTABLE
   （exposure guard）→ executable_bets ≤ matches；无跨场污染
"""
import json
import sqlite3
from pathlib import Path

import pytest

from stage3_model.betting_backtest import (
    assert_no_future_info, settle_bet, bootstrap_ci, max_drawdown,
    ev_calibration_check, bucket_metrics, load_event_time_market_data,
    build_event_time_db, run_betting_backtest, _assert_champion_models,
    compute_thresholds)


# ── 1. 无未来信息断言 ───────────────────────────────────────

def test_assert_no_future_info_ok():
    m = [{"match_id": "M1", "event_ts": "2026-08-16 21:59",
          "kickoff": "2026-08-16 22:00"}]
    assert_no_future_info(m)  # 不抛


def test_assert_no_future_info_raises_on_future():
    m = [{"match_id": "M1", "event_ts": "2026-08-16 22:01",
          "kickoff": "2026-08-16 22:00"}]
    with pytest.raises(AssertionError):
        assert_no_future_info(m)


def test_assert_no_future_info_minute_granularity():
    # event_ts 精确到秒、kickoff 精确到分钟：比较以分钟粒度截断
    m = [{"match_id": "M1", "event_ts": "2026-08-16 22:00:31",
          "kickoff": "2026-08-16 22:00"}]
    assert_no_future_info(m)  # 同一分钟不判为未来（数据粒度极限）


# ── 2. 结算语义（复用 stage4 生产函数） ──────────────────────

@pytest.mark.parametrize("bet,hs,as_,exp,desc", [
    ({"market_type": "1x2", "selection": "home", "price": 2.0}, 2, 1,
     2.0, "1x2 主胜"),
    ({"market_type": "1x2", "selection": "home", "price": 2.0}, 1, 1,
     0.0, "1x2 平局"),
    ({"market_type": "1x2", "selection": "away", "price": 3.2}, 0, 2,
     3.2, "1x2 客胜"),
    ({"market_type": "ah", "selection": "home_cover", "line": 0.5,
      "price": 0.95}, 2, 1, 1.95, "AH +0.5 赢"),
    ({"market_type": "ah", "selection": "home_cover", "line": 0.0,
      "price": 0.95}, 1, 1, 1.0, "AH 平手盘走水全退"),
    ({"market_type": "ah", "selection": "home_cover", "line": 0.25,
      "price": 0.95}, 1, 1, 0.5, "AH +0.25 平半输"),
    ({"market_type": "ah", "selection": "home_cover", "line": 0.25,
      "price": 0.95}, 2, 1, 1.95, "AH +0.25 全赢"),
    ({"market_type": "ah", "selection": "away_cover", "line": -0.5,
      "price": 0.95}, 1, 1, 0.0, "away -0.5 平局让球输"),
    ({"market_type": "ah", "selection": "away_cover", "line": -0.5,
      "price": 0.95}, 0, 1, 1.95, "away -0.5 客胜"),
    ({"market_type": "ah", "selection": "away_cover", "line": -0.25,
      "price": 0.95}, 1, 1, 0.5, "away -0.25 平局半输"),
    ({"market_type": "ah", "selection": "away_cover", "line": 0.25,
      "price": 0.95}, 1, 1, 1.475, "away +0.25 平局半赢"),
    ({"market_type": "ah", "selection": "home_cover", "line": -0.75,
      "price": 0.95}, 1, 1, 1.95, "home -0.75 平局全赢"),
    ({"market_type": "ou", "selection": "over", "line": 2.5,
      "price": 0.90}, 2, 1, 1.90, "OU 2.5 大球赢"),
    ({"market_type": "ou", "selection": "over", "line": 2.0,
      "price": 0.90}, 1, 1, 1.0, "OU 2.0 整数盘走水全退"),
    ({"market_type": "ou", "selection": "over", "line": 2.25,
      "price": 0.90}, 1, 1, 0.5, "OU 2.25 大球半输"),
    ({"market_type": "ou", "selection": "under", "line": 2.25,
      "price": 0.90}, 1, 1, 1.45, "OU 2.25 小球半赢"),
    ({"market_type": "ou", "selection": "under", "line": 2.5,
      "price": 0.90}, 2, 1, 0.0, "OU 2.5 小球输"),
])
def test_settle_bet_production_semantics(bet, hs, as_, exp, desc):
    got = settle_bet(bet, hs, as_)["return"]
    assert abs(got - exp) < 1e-9, f"{desc}: got={got} exp={exp}"


# ── 3. Bootstrap CI（样本不足 → INSUFFICIENT） ───────────────

def test_bootstrap_ci_insufficient_small_sample():
    r = bootstrap_ci([1.0] * 10)
    assert r["status"] == "INSUFFICIENT"
    assert r["ci_low"] is None and r["ci_high"] is None


def test_bootstrap_ci_ok_constant_returns():
    r = bootstrap_ci([1.0] * 30)
    assert r["status"] == "OK"
    assert r["ci_low"] == 1.0 and r["ci_high"] == 1.0


def test_bootstrap_ci_ok_deterministic():
    a = bootstrap_ci([0.0, 1.0, 2.0] * 20)
    b = bootstrap_ci([0.0, 1.0, 2.0] * 20)
    assert (a["ci_low"], a["ci_high"]) == (b["ci_low"], b["ci_high"])


# ── 4. 最大累计回撤 ─────────────────────────────────────────

def _bet(ret, kickoff="2026-08-16 12:00", mid="M{}"):
    return {"return": ret, "kickoff": kickoff, "match_id": mid}


def test_max_drawdown_sequence():
    # 1 注 1 单位：returns [0, 2.0, 0] → 权益 -1, 0, -1 → 峰值 0 → 最大回撤 1
    bets = [_bet(0.0, mid="M1"), _bet(2.0, mid="M2"), _bet(0.0, mid="M3")]
    r = max_drawdown(bets)
    assert r["max_drawdown"] == 1.0


def test_max_drawdown_insufficient():
    r = max_drawdown([_bet(0.0, mid=str(i)) for i in range(5)])
    assert r["status"] == "INSUFFICIENT"


def test_max_drawdown_ok_and_sorted_by_kickoff():
    # 乱序 kickoff 也按时间排序计算：先赢后连输
    bets = [_bet(2.0, "2026-08-16 13:00", "M2"),
            _bet(2.0, "2026-08-16 12:00", "M1")] + \
           [_bet(0.0, "2026-08-16 14:00", f"M{i}") for i in range(3, 23)]
    r = max_drawdown(bets)
    assert r["status"] == "OK"
    # 序列：+1, +2(峰值), 然后 20 连输 → 回撤 = 峰值 2 → 谷底 2-20 = -18
    assert r["max_drawdown"] == 20.0


# ── 5. EV calibration 单调性 ────────────────────────────────

def _bets_with_ev(ev_bucket):
    return [{"ev": ev_bucket, "return": 1.0 if (i % 3 == 0) else 0.0}
            for i in range(5)]


def test_ev_calibration_monotone_true():
    bets = _bets_with_ev(0.06) + _bets_with_ev(0.03)
    # 低 EV 桶低 ROI、高 EV 桶高 ROI → 单调
    bets[0]["ev"] = 0.06
    bets[0]["return"] = 0.0
    r = ev_calibration_check(bets)
    # 构造：0.03 桶 5 注全输（ROI -1），0.06 桶 5 注 2 赢（ROI > -1）
    rebuilt = ([{"ev": 0.03, "return": 0.0}] * 5 +
               [{"ev": 0.06, "return": 2.0},
                {"ev": 0.06, "return": 2.0}] +
               [{"ev": 0.06, "return": 0.0}] * 3)
    r = ev_calibration_check(rebuilt)
    assert r["monotone_increasing"] is True


def test_ev_calibration_monotone_false_when_inverted():
    # 高 EV 桶反而亏损 → 非单调
    rebuilt = ([{"ev": 0.12, "return": 0.0}] * 5 +
               [{"ev": 0.06, "return": 2.0}] * 4 +
               [{"ev": 0.06, "return": 0.0}])
    r = ev_calibration_check(rebuilt)
    assert r["monotone_increasing"] is False


def test_bucket_metrics_empty():
    r = bucket_metrics([])
    assert r["n"] == 0 and r["roi"] is None and r["turnover"] == 0.0


# ── 6. 事件时点市场数据加载（决策时点最后可见报价） ──────────

def _build_synthetic_football_db(path: Path) -> None:
    """构造含多公司报价轨迹的合成 football.db。"""
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE matches (match_id TEXT, league_name TEXT, sclass_id TEXT,
            home_team TEXT, away_team TEXT, match_date TEXT,
            match_time_str TEXT, home_score INTEGER, away_score INTEGER);
        CREATE TABLE odds_1x2_change (id INTEGER PRIMARY KEY, match_id TEXT,
            company_name TEXT, event_time TEXT, minutes_to_kickoff INTEGER,
            is_pre_match INTEGER, home_win REAL, draw REAL, away_win REAL);
        CREATE TABLE odds_asian_change (id INTEGER PRIMARY KEY, match_id TEXT,
            company_name TEXT, event_time TEXT, minutes_to_kickoff INTEGER,
            is_pre_match INTEGER, handicap_value REAL, home_water REAL,
            away_water REAL);
        CREATE TABLE odds_overdown_change (id INTEGER PRIMARY KEY, match_id TEXT,
            company_name TEXT, event_time TEXT, minutes_to_kickoff INTEGER,
            is_pre_match INTEGER, total_line_value REAL, over_water REAL,
            under_water REAL);
    """)
    # M1：公司 A/B 各多行轨迹，lead=120 → 只取最后可见（最小 minutes ≥ 120）
    conn.execute("INSERT INTO matches VALUES ('M1','测试联赛','1','主','客',"
                 "'8-16','22:00',2,1)")
    rows12 = [
        ("A", 500, 2.9, 3.4, 2.3),   # 较早
        ("A", 200, 2.7, 3.3, 2.5),   # 较晚 → 应取此
        ("A", 100, 2.5, 3.2, 2.6),   # < lead 不可见（排除）
        ("B", 300, 3.1, 3.3, 2.2),
        ("B", 150, 3.0, 3.4, 2.25),  # → 应取此
    ]
    for i, (comp, mins, h, d, a) in enumerate(rows12):
        conn.execute("INSERT INTO odds_1x2_change VALUES (?,?,?,?,?,1,?,?,?)",
                     (i, "M1", comp, f"2026-08-16 {20 - mins // 60:02d}:00",
                      mins, h, d, a))
    # 非有限（NaN）报价：必须被过滤，不得进入 quotes_1x2
    conn.execute("INSERT INTO odds_1x2_change VALUES (99,'M1','ZZZ',"
                 "'2026-08-16 20:00',180,1,?,?,?)",
                 (float('nan'), 3.3, 2.6))
    # AH：A 公司两个线各有轨迹 → 每 (公司,线) 只取最后可见
    rows_ah = [
        ("A", 0.5, 0.90, 0.95, 400),
        ("A", 0.5, 0.92, 0.93, 180),   # 应取此
        ("A", 0.25, 0.85, 1.00, 300),  # 另一线 → 应取此
    ]
    for i, (comp, line, hw, aw, mins) in enumerate(rows_ah):
        conn.execute("INSERT INTO odds_asian_change VALUES (?,?,?,?,?,1,?,?,?)",
                     (i, "M1", comp, f"2026-08-16 20:00", mins, line, hw, aw))
    # OU 同
    conn.execute("INSERT INTO odds_overdown_change VALUES (0,'M1','A',"
                 "'2026-08-16 20:00',200,1,2.5,0.88,0.95)")
    conn.execute("INSERT INTO odds_overdown_change VALUES (1,'M1','A',"
                 "'2026-08-16 20:00',150,1,2.5,0.90,0.93)")
    conn.commit(); conn.close()


def test_load_event_time_market_data_last_visible_quote(tmp_path):
    db = tmp_path / "fb.db"
    _build_synthetic_football_db(db)
    m = load_event_time_market_data(db, decision_lead_minutes=120)
    assert len(m) == 1
    mm = m[0]
    assert mm["match_id"] == "M1"
    assert mm["kickoff"] == "2026-08-16 22:00"
    # 1x2：每公司取最后可见（最小 minutes ≥ 120）
    assert mm["quotes_1x2"]["A"] == (2.7, 3.3, 2.5)   # min=200
    assert mm["quotes_1x2"]["B"] == (3.0, 3.4, 2.25)  # min=150
    # AH：per (公司,线) 最后可见；0.5 线取 min=180，0.25 线取 min=300
    ah = {q["line"]: (q["home_water"], q["away_water"]) for q in mm["quotes_ah"]}
    assert ah == {0.5: (0.92, 0.93), 0.25: (0.85, 1.00)}
    # OU：per (公司,线) 最后可见（min=150）
    assert len(mm["quotes_ou"]) == 1
    assert mm["quotes_ou"][0]["over_water"] == 0.90


def test_load_event_time_market_data_filters_trajectory(tmp_path):
    """AH 不给全轨迹——同 (公司,线) 只 1 条（防窗内前视偏好）。"""
    db = tmp_path / "fb.db"
    _build_synthetic_football_db(db)
    m = load_event_time_market_data(db, 120)[0]
    assert len(m["quotes_ah"]) == 2          # (A,0.5) + (A,0.25)
    assert len(m["quotes_ou"]) == 1


def test_load_filters_nan_quote(tmp_path):
    """P1-2：非有限报价（NaN）在第 1 步就被过滤，不进 event-time 数据。"""
    db = tmp_path / "fb.db"
    _build_synthetic_football_db(db)
    m = load_event_time_market_data(db, 120)[0]
    assert "ZZZ" not in m["quotes_1x2"]


# ── P1-2 修复：结算 fail-closed（NaN/inf → 抛错，不产出污染指标） ─────────

@pytest.mark.parametrize("bet,desc", [
    ({"market_type": "1x2", "selection": "home", "price": float("nan")},
     "1x2 NaN 价格"),
    ({"market_type": "ah", "selection": "home_cover", "line": 0.5,
      "price": float("inf")}, "AH inf 价格"),
    ({"market_type": "ah", "selection": "home_cover", "line": float("nan"),
      "price": 0.95}, "AH NaN 盘口"),
    ({"market_type": "ou", "selection": "over", "line": float("inf"),
      "price": 0.90}, "OU inf 盘口"),
])
def test_settle_bet_finite_guard_raises(bet, desc):
    with pytest.raises(ValueError):
        settle_bet(bet, 2, 1)


# ── P1-3 修复：champion 来源校验 fail-closed ─────────────────

class _Fake:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_assert_champion_models_ok():
    elo = _Fake(total_games=493548, trained_until="2026-08-06 08:00",
                requires_full_retrain=False)
    pois = _Fake(comps={"36": {}}, trained_until="2026-08-06 08:00",
                 requires_full_retrain=False)
    _assert_champion_models(elo, pois)  # 不抛


@pytest.mark.parametrize("elo_cfg,pois_cfg,keyword", [
    (dict(total_games=0, trained_until=None, requires_full_retrain=False),
     dict(comps={"36": {}}, trained_until="2026-08-06 08:00",
          requires_full_retrain=False), "Elo 未训练"),
    (dict(total_games=493548, trained_until="2026-08-06 08:00",
          requires_full_retrain=False),
     dict(comps={}, trained_until=None, requires_full_retrain=False),
     "Poisson 未训练"),
    (dict(total_games=493548, trained_until="2026-08-06 08:00",
          requires_full_retrain=True),
     dict(comps={"36": {}}, trained_until="2026-08-06 08:00",
          requires_full_retrain=False), "requires_full_retrain"),
])
def test_assert_champion_models_fail_closed(elo_cfg, pois_cfg, keyword):
    with pytest.raises(SystemExit) as ei:
        _assert_champion_models(_Fake(**elo_cfg), _Fake(**pois_cfg))
    assert keyword in str(ei.value)


# ── P1-4 修复：阈值 compute_thresholds 带证据 ────────────────

def test_compute_thresholds_conservative_kept():
    # 星级桶无统计显著正 ROI → 保守保持（status/adjusted=False + 证据）
    bets = [{"stars": "★", "return": 0.0}] * 60 + [{"stars": "★", "return": 0.0}] * 10
    t = compute_thresholds(bets)
    assert t["adjusted"] is False
    assert t["shortlist_stars_2"] == 60 and t["shortlist_stars_3"] == 75
    assert "evidence" in t and "保守保持" in t["status"]


def test_compute_thresholds_adjusts_on_positive_evidence():
    # ★ 桶 60 注全赢（ROI=+100%，CI 下界>0）→ 有统计支撑 → adjusted
    bets = [{"stars": "★", "return": 2.0}] * 60
    t = compute_thresholds(bets)
    assert t["adjusted"] is True
    assert "调整" in t["status"]


def test_compute_thresholds_insufficient_below_support():
    bets = [{"stars": "★", "return": 2.0}] * 10   # n<50 → 不支持
    t = compute_thresholds(bets)
    assert t["adjusted"] is False


# ── 7. 生产同构 DB 构造 ─────────────────────────────────────

def test_build_event_time_db_schema(tmp_path):
    db = tmp_path / "fb.db"
    _build_synthetic_football_db(db)
    m = load_event_time_market_data(db, 120)
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)   # 与生产 run 一致
    out = build_event_time_db(m, out)
    conn = sqlite3.connect(str(out))
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"matches", "odds_1x2", "odds_1x2_current",
            "odds_asian_current", "odds_overdown_current"} <= tables
    n12 = conn.execute("SELECT COUNT(*) FROM odds_1x2_current").fetchone()[0]
    assert n12 == 2                            # 每公司 1 条
    nah = conn.execute("SELECT COUNT(*) FROM odds_asian_current").fetchone()[0]
    assert nah == 2                            # 每 (公司,线) 1 条
    conn.close()


# ── 8. 集成（真实数据，缺数据则跳过） ───────────────────────

@pytest.fixture
def real_cfg():
    from stage3_model.config import DEFAULT_CONFIG
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    c["football_db_path"] = "data/football.db"
    c["training_db_path"] = "data/training.db"
    c["model_dir"] = "stage3_model/models"
    return c


@pytest.mark.skipif(not Path("data/football.db").exists(),
                    reason="真实数据缺失")
def test_integration_betting_backtest_limited(real_cfg, tmp_path):
    """每场 ≤1 EXECUTABLE（exposure guard）→ bets ≤ matches；无污染。"""
    res = run_betting_backtest(real_cfg, tmp_path / "out", max_matches=3)
    assert res["sample"]["matches"] >= 1
    # 关键回归：跨场污染修复前每场 2-7 个 EXECUTABLE → bets 可超过场次
    assert res["sample"]["executable_bets"] <= res["sample"]["matches"]
    # P1-1：赛事验证 gate 与生产同源 → 结果必须带 gate 分布（不再硬编码 VALIDATED）
    gate = res["sample"]["competition_gate"]
    for k in ("VALIDATED", "INSUFFICIENT_SAMPLE", "OUT_OF_DOMAIN"):
        assert k in gate and gate[k] >= 0
    # 更强隔离断言：每 chain 目录（= match_id）的 decision.jsonl 只能含自己场次
    import glob as _g
    for f in _g.glob(str(tmp_path / "out" / "bt_*_decision" / "*" / "decision.jsonl")):
        mid = Path(f).parent.name
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line:
                assert json.loads(line)["match_id"] == mid, \
                    f"跨场污染: {f} 含不属于 {mid} 的记录"
    # 产物 + 8 问题齐全
    assert (tmp_path / "out" / "backtest_results.json").exists()
    assert (tmp_path / "out" / "backtest_report.md").exists()
    q = res["questions"]
    for k in (f"{i}_" for i in range(1, 9)):
        assert any(kk.startswith(k) for kk in q), f"缺问题 {k}"
    assert res["betting_backtest_status"].startswith("BETTING_BACKTEST_")
    assert res["max_drawdown"]["status"] in ("OK", "INSUFFICIENT")
    # 完整 metrics 维度
    for k in ("overall", "by_market", "by_ev_bucket", "by_score_bucket",
              "by_stars", "by_competition", "by_bookmaker"):
        assert k in res["metrics"], f"缺 metrics.{k}"
    # 不伪造盈利：单日样本 → status 明确 LIMITED；EV calibration 存在
    assert "LIMITED" in res["betting_backtest_status"]
    assert res["ev_calibration"]["buckets"]


# ── 2026-08-17：Stage 7B ranking 接入回测评分（真实调用链） ──

def test_rank_from_components_real_call():
    """_rank_from_components 真实调用 compute_ranking（非 mock）：
    EXECUTABLE decision → base_score/base_stars/6 组件。"""
    from stage3_model.betting_backtest import _rank_from_components
    d = {"match_id": "M1", "market_type": "1x2", "selection": "home",
         "line": None, "decision": "CANDIDATE", "is_executable": True,
         "ev": 0.12, "edge_pp": 5.0, "p_model": 0.51,
         "direction_divergence": False,
         "competition_validation_status": "VALIDATED",
         "competition_validation_n": 600,
         "quote_snapshot": {"bookmaker": "B", "odds": 2.2,
                            "timestamp": "2026-08-17 12:00:00"},
         "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                           "isolated": False},
         "reasons": []}
    rank = _rank_from_components(d, {"model": {"p_1x2": [0.51, 0.28, 0.21]}},
                                 {})
    assert rank is not None
    assert 0 <= rank["base_score"] <= 100
    assert rank["base_stars"] in (0, 1, 2, 3)
    assert set(rank["score_components"]) == {
        "calibrated_probability_reliability", "ev_robustness", "market_quality",
        "model_stability", "competition_reliability", "edge_plausibility"}
    # 缺 value 记录（无 contract_probability）→ 仍可评分（1x2 回退 p_model）
    assert rank["diagnostics"]["selection_prob"] is not None


def test_rank_from_components_ah_requires_contract_prob():
    """AH/OU 无 contract_probability → selection_prob None（fail-closed）。"""
    from stage3_model.betting_backtest import _rank_from_components
    d = {"match_id": "M1", "market_type": "ah", "selection": "home_cover",
         "line": 0.25, "decision": "CANDIDATE", "is_executable": True,
         "ev": 0.12, "edge_pp": 5.0, "p_model": 0.60,
         "direction_divergence": False,
         "competition_validation_status": "VALIDATED",
         "competition_validation_n": 600,
         "quote_snapshot": {"bookmaker": "B", "water": 0.95,
                            "timestamp": "2026-08-17 12:00:00"},
         "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                           "isolated": False},
         "reasons": []}
    rank = _rank_from_components(d, {"model": {"p_1x2": [0.51, 0.28, 0.21]}},
                                 {})
    assert rank["diagnostics"]["selection_prob"] is None
    assert rank["score_components"]["calibrated_probability_reliability"] == 0.0
