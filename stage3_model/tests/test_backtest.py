"""Backtest 单元测试：跑通、无泄漏、权重搜索、指标。"""
import json
import math
import random

from stage3_model.backtest import run_backtest, logloss, accuracy, brier, search_weight
from .conftest import make_league_matches


def test_run_backtest_smoke(cfg):
    matches = make_league_matches(n_teams=6, n_seasons=5, seed=7)
    result = run_backtest(cfg, matches)
    s = result["summary"]
    assert s["n_matches"] > 0
    assert s["n_both"] > 0
    assert 0.0 <= s["w_elo_optimal"] <= 1.0
    assert "logloss_by_w" in s and len(s["logloss_by_w"]) == 11  # 0.0..1.0 步长 0.1
    assert "36" in s["by_competition"]


def test_backtest_season_window(cfg):
    """最近 2 个赛季为回测窗口，更早的只热身不出记录。"""
    matches = make_league_matches(n_seasons=4, seed=3)
    result = run_backtest(cfg, matches, seasons=2)
    s = result["summary"]
    # 窗口排除最新赛季（留作 validation holdout）：最近 2 赛季去掉最新 1；
    # 窗口元素为 "competition_id:season" 组合键（防跨联赛同名字符串串窗）
    assert s["seasons_window"] == ["36:2023-2024", "36:2024-2025"]
    # 热身 2 赛季 60 场，窗口 60 场
    assert s["n_matches"] == 60


def test_backtest_window_per_competition_no_cross_leak(cfg):
    """(competition_id, season) 组合键窗口：跨联赛同名字符串赛季互不串窗。

    旧实现 window 是全局 season 集合：联赛 B 的热身赛季若与联赛 A 窗口
    赛季同名，会被误判为窗口内而出预测记录。"""
    a = make_league_matches(n_seasons=4, seed=1, comp_id="36")
    # B 只有 1 个赛季，且赛季字符串与 A 的窗口赛季同名（"2024-2025"）
    b = [dict(m) for m in make_league_matches(n_seasons=1, seed=2, comp_id="31")]
    for m in b:
        m["season"] = "2024-2025"
    matches = sorted(a + b, key=lambda m: (m["time"], m["match_key"]))
    result = run_backtest(cfg, matches, seasons=2)
    recs_a = [r for r in result["records"] if r["competition_id"] == "36"]
    recs_b = [r for r in result["records"] if r["competition_id"] == "31"]
    # A 窗口 = 最近 2 赛季（排除最新 1 作 holdout）= 2023-2024 + 2024-2025
    assert {r["season"] for r in recs_a} == {"2023-2024", "2024-2025"}
    # 串窗回归：B 赛季不足（1 个 ≤ holdout）→ 全部留给 holdout 不出记录。
    # 旧实现（全局 season 集合）会把 B 的 "2024-2025" 误判为窗口内
    assert recs_b == []
    assert len(recs_a) == 60


def test_backtest_draw_base_no_future_holdout(cfg):
    """draw_base 只用窗口开始前的比赛：未来 holdout 赛季不参与估计。

    旧实现按"赛季不在窗口"筛选 → 把未来 holdout 读进 draw_base。
    构造：holdout 赛季全平局、窗口前热身赛季全非平局。
    draw_base 应为 0（非 0.5），首场平局概率显著偏低。"""
    matches = make_league_matches(n_seasons=3, seed=1)
    for m in matches:
        if m["season"] == "2024-2025":  # 最新赛季 = holdout
            m["result"] = 1
            m["home_score"] = m["away_score"] = 1
    # cfg.draw_base=None 走估计路径（conftest 默认固定 0.25 保确定性）
    cfg_est = {**cfg, "elo": {**cfg["elo"], "draw_base": None}}
    result = run_backtest(cfg_est, matches, seasons=1)  # 窗口=2023-2024
    first = result["records"][0]
    # 修复后：热身（2022-2023）0 平局 → draw_base=0 → 首场平局概率偏低
    assert first["p_elo"][1] < 0.3
    # 对照：若把未来 holdout 误读进 draw_base（旧实现 draw_base≈0.5），
    # 首场平局概率会显著更高
    old_est = run_backtest({**cfg_est, "elo": {**cfg_est["elo"], "draw_base": 0.5}},
                           matches, seasons=1)
    assert first["p_elo"][1] < old_est["records"][0]["p_elo"][1]


def test_backtest_no_leakage(cfg):
    """篡改最后一场赛果不影响之前场次的预测（严格时序）。"""
    m1 = make_league_matches(seed=1)
    r1 = run_backtest(cfg, m1)
    m2 = [dict(x) for x in m1]
    last = m2[-1]
    last["result"] = 0
    last["home_score"] = last["away_score"] = 1
    r2 = run_backtest(cfg, m2)
    assert len(r1["records"]) == len(r2["records"])
    for a, b in zip(r1["records"][:-1], r2["records"][:-1]):
        assert a["p_elo"] == b["p_elo"]
        assert a["p_poi"] == b["p_poi"]


def test_backtest_first_match_home_advantage(cfg):
    """第一场（两新队）：Elo 主队概率 > 客队（主场优势），无未来信息。"""
    matches = make_league_matches(seed=1)
    result = run_backtest(cfg, matches)
    first = result["records"][0]
    assert first["p_elo"][0] > first["p_elo"][2]


def test_metrics_known_values():
    # 概率完美预测 → logloss≈0（1.0 被 clip 到 1-1e-9），accuracy 1，brier 0
    # result 编码：0=主胜 1=平 2=客胜
    perfect = [{"p": (1.0, 0.0, 0.0), "result": 0}]
    assert logloss(perfect) < 1e-6
    assert accuracy(perfect) == 1.0
    assert brier(perfect) == 0.0
    # 确定性错误预测 → logloss 很大（clip 后有限）
    wrong = [{"p": (1.0, 0.0, 0.0), "result": 2}]
    assert math.isfinite(logloss(wrong))
    assert logloss(wrong) > 10.0


def test_search_weight_picks_better_model():
    """Poisson 完全正确、Elo 完全错误 → w_elo=0。"""
    n = 10
    elo_records = [{"p": (0.4, 0.3, 0.3), "result": 2} for _ in range(n)]
    poi_records = [{"p": (0.05, 0.05, 0.9), "result": 2} for _ in range(n)]
    result = search_weight(elo_records, poi_records, step=0.1)
    assert result["w_elo"] == 0.0
    # 反向：Elo 正确 → w_elo=1
    elo_records2 = [{"p": (0.9, 0.05, 0.05), "result": 0} for _ in range(n)]
    poi_records2 = [{"p": (0.3, 0.4, 0.3), "result": 0} for _ in range(n)]
    result2 = search_weight(elo_records2, poi_records2, step=0.1)
    assert result2["w_elo"] == 1.0


def test_search_weight_all_entries():
    elo_records = [{"p": (0.5, 0.3, 0.2), "result": 0} for _ in range(5)]
    poi_records = [{"p": (0.4, 0.35, 0.25), "result": 0} for _ in range(5)]
    result = search_weight(elo_records, poi_records, step=0.1)
    assert set(result["logloss_by_w"].keys()) == {
        f"{i / 10:.1f}" for i in range(11)
    }
