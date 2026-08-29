"""Validation 单元测试：holdout 切分、无泄漏、baseline 判定。"""
import math

from stage3_model.validate import split_holdout, run_validation
from stage3_model.poisson import PoissonModel
from .conftest import make_league_matches


def test_split_holdout_latest_season():
    matches = make_league_matches(n_seasons=4, seed=1)
    train, holdout = split_holdout(matches, holdout_seasons=1)
    assert len(holdout) == 30  # 最新赛季 30 场
    assert {m["season"] for m in holdout} == {"2025-2026"}
    assert {m["season"] for m in train} == {"2022-2023", "2023-2024", "2024-2025"}
    # 训练集严格早于验证集
    assert max(m["time"] for m in train) < min(m["time"] for m in holdout)


def test_split_holdout_insufficient_data():
    """赛季数不足 → 全部作训练，验证集为空。"""
    matches = make_league_matches(n_seasons=1, seed=1)
    train, holdout = split_holdout(matches, holdout_seasons=1)
    assert len(holdout) == 0
    assert len(train) == 30


def test_split_holdout_multi_competition():
    """多联赛各自独立切分（2026-08-16 修复：不做全局时间截断）。

    不同联赛赛历不同，全局最早 holdout 时间切断会把联赛 B 的合法历史
    一起删除。无泄漏由 walk-forward 的时间顺序保证（每个预测时点只使用
    match.time 之前的数据），切分本身只按联赛赛季归属。
    """
    a = make_league_matches(n_seasons=3, seed=1, comp_id="36")
    b = make_league_matches(n_seasons=2, seed=2, comp_id="31")
    matches = sorted(a + b, key=lambda m: (m["time"], m["match_key"]))
    train, holdout = split_holdout(matches, holdout_seasons=1)
    # 36 有 3 赛季 → holdout 1 赛季；31 有 2 赛季 → holdout 1 赛季
    assert len(holdout) == 60
    # 36 保留 2 个训练赛季（不被 31 的 holdout 时间砍掉）→ 训练集更大
    assert len(train) == 90
    assert all(m["season"] not in {"s3"} for m in train
               if m["competition_id"] == "36")
    assert all(m["season"] not in {"s2"} for m in train
               if m["competition_id"] == "31")


def test_run_validation_smoke(cfg):
    matches = make_league_matches(n_seasons=4, seed=1)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    s = result["summary"]
    assert s["n_holdout"] == 30
    assert s["n_train"] == 90
    assert isinstance(s["passed"], bool)
    assert s["metrics"]["baseline"]["logloss"] > 0
    assert s["metrics"]["mixed"]["logloss"] > 0


def test_validation_no_leakage(cfg):
    """holdout 预测只依赖训练集：与「只用训练集训练」的模型预测一致。"""
    matches = make_league_matches(n_seasons=4, seed=1)
    train, holdout = split_holdout(matches, 1)

    pois = PoissonModel()
    pois.fit(train)
    first = holdout[0]
    expected = pois.probs(first["competition_id"], first["home_team_id"],
                          first["away_team_id"])["p_1x2"]

    result = run_validation(cfg, matches, weight_elo=0.0, holdout_seasons=1)
    first_rec = result["records"][0]
    assert first_rec["p_poi"] is not None
    assert all(abs(a - b) < 1e-6 for a, b in zip(first_rec["p_poi"], expected))


def test_validation_no_holdout_passed_false(cfg):
    matches = make_league_matches(n_seasons=1, seed=1)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    s = result["summary"]
    assert s["passed"] is False
    assert s["reason"] == "no_holdout"
    assert result["records"] == []


def test_validation_matches_beat_random_baseline(cfg):
    """合成数据有强信号：混合模型应优于联赛频率 baseline（或相当）。"""
    matches = make_league_matches(n_seasons=5, seed=3)
    result = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    s = result["summary"]
    # 合成数据队间实力悬殊，模型 logloss 应显著低于 baseline
    assert s["metrics"]["mixed"]["logloss"] < s["metrics"]["baseline"]["logloss"]
    assert s["passed"] is True
