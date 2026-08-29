"""RollingPoissonModel 单元测试（实验，2026-08-16）。

必须覆盖：
1. rolling baseline 不使用未来比赛（无泄漏）
2. time cutoff 正确（decay 权重公式精确验证）
3. 新赛季小样本不会除零/爆炸（shrink 保护）
4. neutral match 保持正确（只进 overall 桶，venue 不污染）
5. incremental 与 full replay 在相同 cutoff 下结果一致
6. deterministic（两次运行逐位一致）
7. "full" 模式与 production PoissonModel 逐位一致（框架无漂移）
"""
import json
import math
import sqlite3

import pytest

from stage3_model.poisson import PoissonModel
from stage3_model.experiments.poisson_rolling import (
    RollingPoissonModel, BASELINE_FULL, BASELINE_ROLLING_SEASONS,
    BASELINE_TIME_DECAY)
from stage3_model.experiments.benchmark import walk_forward


def _mk(home, away, result, t, comp="36", season="2024-2025", hs=1, as_=0,
        neutral=False, key=None):
    return {"match_key": key or f"{t}|{home}{away}", "time": t, "season": season,
            "competition_id": comp, "competition_name": "L", "route": "leagues",
            "country": "英格兰", "is_neutral": 1 if neutral else 0,
            "home_team_id": home, "away_team_id": away, "result": result,
            "home_score": hs, "away_score": as_}


def _rolling(mode=BASELINE_ROLLING_SEASONS, k=2, tau=365.0, prior=25.0):
    return RollingPoissonModel(baseline_mode=mode,
                               baseline_window_seasons=k,
                               baseline_decay_tau_days=tau,
                               baseline_prior_games=prior)


def _lam(model, m):
    return model.lambdas(m["competition_id"], m["home_team_id"],
                         m["away_team_id"], bool(m.get("is_neutral")),
                         ts=m["time"], season=m.get("season"))


# ── 1. 无未来泄漏 ───────────────────────────────────────────

def test_rolling_baseline_no_future_leakage():
    """预测时点只含其前已 fit 比赛：m3 预测的 baseline 精确等于 m1+m2。"""
    m1 = _mk("A", "B", 0, "2026-01-01 12:00", season="2025-2026", hs=3, as_=0)
    m2 = _mk("C", "D", 2, "2026-01-02 12:00", season="2025-2026", hs=1, as_=2)
    m3 = _mk("E", "F", 1, "2026-01-03 12:00", season="2025-2026", hs=1, as_=1)
    model = _rolling()
    model.fit([m1, m2])
    lam_before = _lam(model, m3)
    # 手动验证 baseline：窗口 = 2025-2026 赛季，n_home=2, sum_home=4 →
    # rate_home=2.0；prior = 同一批（full history）→ shrink 后仍精确 = 2.0
    comp = model.comps["36"]
    base_h = (comp.sum_home + model.baseline_prior_games * comp.league_avg_home) \
        / (comp.n_home + model.baseline_prior_games)
    assert base_h == pytest.approx(2.0, abs=1e-9)
    # m3 预测后（update 已含 m3 赛果）再对"同样本"重算——lambdas 是纯函数，
    # 但 m3 的 λ 不应受 m3 自身结果影响（它根本没参与 fit）
    model.fit([m3])
    lam_after = _lam(model, m3)   # 此时 m3 已进桶 → baseline 变了
    # 预测发生在 update 之前：用 m1..m2 状态预测 m3 的 λ == 独立重放结果
    model2 = _rolling()
    model2.fit([m1, m2])
    assert _lam(model2, m3) == lam_before
    # m3 自身赛果进入 baseline 是"未来信息"→ 前后应不同（证明时序敏感）
    assert lam_after != lam_before


# ── 2. time cutoff / decay 权重精确公式 ─────────────────────

def test_time_cutoff_decay_weights_exact():
    """decay 权重 = exp(-(now - season_last)/tau)，按 ts 精确计算。"""
    m1 = _mk("A", "B", 0, "2024-06-01 12:00", season="2023-2024", hs=2, as_=0)
    m2 = _mk("C", "D", 2, "2025-06-01 12:00", season="2024-2025", hs=0, as_=1)
    m3 = _mk("E", "F", 1, "2025-09-01 12:00", season="2025-2026", hs=1, as_=1)
    tau = 365.0
    model = _rolling(mode=BASELINE_TIME_DECAY, tau=tau)
    model.fit([m1, m2, m3])
    # 预测 2025-10-01：三个 bucket 的 age = 自该赛季最后一场到预测日
    from datetime import datetime
    now = datetime(2025, 10, 1, 12, 0)
    t1 = datetime(2024, 6, 1, 12, 0)
    t2 = datetime(2025, 6, 1, 12, 0)
    t3 = datetime(2025, 9, 1, 12, 0)
    w1 = math.exp(-(now - t1).total_seconds() / 86400.0 / tau)
    w2 = math.exp(-(now - t2).total_seconds() / 86400.0 / tau)
    w3 = math.exp(-(now - t3).total_seconds() / 86400.0 / tau)
    weights = model._bucket_weights(model._season_buckets["36"],
                                    "2025-10-01 12:00", "2025-2026")
    assert weights["2023-2024"] == pytest.approx(w1, abs=1e-12)
    assert weights["2024-2025"] == pytest.approx(w2, abs=1e-12)
    assert weights["2025-2026"] == pytest.approx(w3, abs=1e-12)
    # 全部进桶数据之和 = 3 场进球 → baseline 是加权率（< 极端值）
    lam = _lam(model, _mk("A", "B", 0, "2025-10-01 12:00", season="2025-2026"))
    assert lam[0] is not None and 0 < lam[0] < 5


# ── 3. 新赛季小样本不爆炸 ───────────────────────────────────

def test_small_sample_no_explosion():
    """新赛季前 2 场 10-0 / 0-9 → baseline 向 prior shrink，不产生极端 λ。"""
    prior_matches = []
    for i in range(80):   # 4 个完整赛季，正常进球环境（场均 ~2.5）
        season = f"202{i}-202{i + 1}"
        prior_matches.append(_mk("A", "B", 0, f"20{20 + i}-01-0{1 + i % 9} 12:00",
                                 season=season, hs=2, as_=1))
    model = _rolling(k=2, prior=25.0)
    model.fit(prior_matches)
    # 新赛季（第 5 个）前 2 场极端比分
    new1 = _mk("A", "B", 0, "2025-08-01 12:00", season="2025-2026", hs=10, as_=0)
    new2 = _mk("C", "D", 2, "2025-08-02 12:00", season="2025-2026", hs=0, as_=9)
    model.fit([new1, new2])
    lam = _lam(model, _mk("E", "F", 1, "2025-08-03 12:00", season="2025-2026"))
    assert lam[0] is not None
    # 若不做 shrink：窗口场均 ≈ (10+9)/2=9.5 → λ_home ≈ 9.5；
    # shrink 后应远低于 5（prior 场均 ~1.5 拉回）
    assert lam[0] < 5.0, f"新赛季小样本 baseline 爆炸: λ={lam[0]}"
    assert lam[1] < 5.0
    # 无 prior 数据时（空库首赛季）也不除零：rate 全 None → 返回 None（同 production）
    empty = _rolling(k=2, prior=25.0)
    assert empty.lambdas("99", "X", "Y") == (None, None)


# ── 4. neutral 语义 ─────────────────────────────────────────

def test_neutral_matches_only_overall_bucket():
    """中立比赛只进 overall 桶；home/away venue baseline 不被污染。"""
    m1 = _mk("A", "B", 0, "2026-01-01 12:00", hs=2, as_=0)          # 非中立主胜
    m2 = _mk("C", "D", 1, "2026-01-02 12:00", hs=3, as_=3, neutral=True)  # 中立 6 球
    model = _rolling()
    model.fit([m1, m2])
    agg = model._season_buckets["36"]["2024-2025"]
    assert agg.n_home == 1 and agg.sum_home == 2        # 中立未进 home 桶
    assert agg.n_all == 4 and agg.sum_all == 8          # 中立进了 overall（2 队）
    # 非中立预测用 venue baseline（=2.0/场），中立预测用 overall（=2.0 也，但路径不同）
    m3 = _mk("E", "F", 0, "2026-01-03 12:00", hs=1, as_=0)
    lam_home = _lam(model, m3)
    lam_neutral = _lam(model, dict(m3, neutral=True))
    assert lam_home[0] is not None and lam_neutral[0] is not None
    # 构造 venue 差异明显的库验证 neutral 用 overall（与 production 相同行为）
    model2 = _rolling()
    model2.fit([
        _mk("A", "B", 0, "2026-01-01 12:00", hs=4, as_=0),
        _mk("B", "A", 2, "2026-01-02 12:00", hs=0, as_=0),
    ])
    lam_h = _lam(model2, _mk("X", "Y", 0, "2026-01-03 12:00"))
    lam_n = _lam(model2, _mk("X", "Y", 0, "2026-01-03 12:00", neutral=True))
    assert lam_h[0] != lam_n[0]                          # neutral 取消 venue 差异
    # 与 production PoissonModel 同流对比（semantics 对齐）
    prod = PoissonModel()
    prod.fit([
        _mk("A", "B", 0, "2026-01-01 12:00", hs=4, as_=0),
        _mk("B", "A", 2, "2026-01-02 12:00", hs=0, as_=0),
    ])
    lam_p_h = prod.lambdas("36", "X", "Y")
    lam_p_n = prod.lambdas("36", "X", "Y", True)
    assert (lam_h[0] != lam_n[0]) == (lam_p_h[0] != lam_p_n[0])


# ── 5. incremental == full replay ───────────────────────────

def test_incremental_equals_full_replay():
    """分块增量训练 == 一次全量重放：相同 cutoff 下 baseline 与预测逐位一致。"""
    matches = [_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=2, as_=0,
                   season="2024-2025" if i < 30 else "2025-2026",
                   key=f"k{i}") for i in range(60)]
    for mode in (BASELINE_ROLLING_SEASONS, BASELINE_TIME_DECAY):
        # 全量
        full = _rolling(mode=mode)
        full.fit(matches)
        # 增量：两批（批 2 用游标）
        incr = _rolling(mode=mode)
        incr.fit(matches[:40])
        cursor = (incr.trained_until, incr.trained_last_key or "")
        incr.fit(matches[40:], from_cursor=cursor)
        assert incr.trained_until == full.trained_until
        assert incr._season_buckets == full._season_buckets
        # 同一预测时点逐位一致
        probe = _mk("E", "F", 1, "2025-03-20 12:00", season="2025-2026")
        assert _lam(incr, probe) == _lam(full, probe)


# ── 6. deterministic ────────────────────────────────────────

def test_deterministic():
    matches = [_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=2, as_=1,
                   key=f"k{i}") for i in range(20)]
    r1 = walk_forward(matches, _rolling(mode=BASELINE_TIME_DECAY))
    r2 = walk_forward(matches, _rolling(mode=BASELINE_TIME_DECAY))
    assert r1 == r2
    # rolling_seasons 同样确定
    r3 = walk_forward(matches, _rolling(mode=BASELINE_ROLLING_SEASONS))
    r4 = walk_forward(matches, _rolling(mode=BASELINE_ROLLING_SEASONS))
    assert r3 == r4


# ── 7. "full" 模式与 production 逐位一致 ────────────────────

def test_full_mode_matches_production_exactly():
    matches = [_mk("A", "B", 0, f"2025-01-0{i + 1} 12:00", hs=2, as_=0,
                   season="2024-2025" if i < 15 else "2025-2026",
                   key=f"k{i}") for i in range(25)]
    prod = PoissonModel()
    exp = RollingPoissonModel(baseline_mode=BASELINE_FULL)
    r_prod = walk_forward(matches, prod)
    r_exp = walk_forward(matches, exp)
    assert r_prod == r_exp, "实验框架 'full' 模式与 production 不一致"


# ── 参数持久化 ──────────────────────────────────────────────

def test_save_params(tmp_path):
    m = _rolling(mode=BASELINE_TIME_DECAY, k=3, tau=730.0, prior=40.0)
    p = tmp_path / "params.json"
    m.save_params(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["baseline_mode"] == BASELINE_TIME_DECAY
    assert data["baseline_window_seasons"] == 3
    assert data["baseline_decay_tau_days"] == 730.0
    assert data["baseline_prior_games"] == 40.0
