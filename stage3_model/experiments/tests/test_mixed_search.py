"""Stage 11 — mixed weight search 测试（2026-08-16）。

1. w=0 精确等于 Poisson-only... 反义：w=0 = Elo-only；w=1 = Poisson-only
   （P_mix 定义：P_mix = w·P_elo + (1−w)·P_poisson_new）
2. w=1 精确等于 Poisson-only
3. probability sums=1
4. candidate Poisson hash 与 Stage10 一致
5. no future leakage
6. development/validation separation
7. validation data 不进入 weight selection
8. deterministic
9. old production champion 未修改
10. model registry winner 未修改
"""
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from stage3_model.elo import EloModel
from stage3_model.poisson import PoissonModel, FORM_EXP_LONG_TAIL
from stage3_model.experiments.mixed_search import (
    mixed_walk_forward, mixed_probabilities, split_dev_val, weight_grid,
    select_weight, freeze_evaluate, complementarity, loss_rows,
    paired_bootstrap)

CAND_DIR = Path("stage3_model/models/candidates/20260816_133129_fm10")
REGISTRY_PATH = Path("data/model_registry.db")


def _mk(home, away, result, t, comp="36", season="2024-2025", hs=1, as_=0,
        key=None, neutral=False):
    return {"match_key": key or f"{t}|{home}{away}", "time": t, "season": season,
            "competition_id": comp, "competition_name": "L", "route": "leagues",
            "country": "英格兰", "is_neutral": 1 if neutral else 0,
            "home_team_id": home, "away_team_id": away, "result": result,
            "home_score": hs, "away_score": as_}


def _models():
    elo = EloModel(draw_base=None)
    pois = PoissonModel(form_estimator=FORM_EXP_LONG_TAIL, form_half_life=12.0,
                        shrink_k=3.0, shrink_fixed_mass=10.0)
    return elo, pois


def _stream(n=30, gf=2, ga=1):
    return [_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=gf, as_=ga,
                key=f"k{i}") for i in range(n)]


# ── 1/2. w 边界精确性 ──────────────────────────────────────

def test_w_zero_equals_poisson_only():
    """P_mix = w·P_elo + (1−w)·P_poi：w=0 → 纯 Poisson。"""
    matches = _stream(20)
    elo, pois = _models()
    recs = mixed_walk_forward(matches, elo, pois, weight_elo=0.0)
    for r in recs:
        if r["p_poi"] is not None:
            assert r["p_mix"] == r["p_poi"]
            assert mixed_probabilities(r, 0.0) == r["p_poi"]


def test_w_one_equals_elo_only():
    """P_mix = w·P_elo + (1−w)·P_poi：w=1 → 纯 Elo。"""
    matches = _stream(20)
    elo, pois = _models()
    recs = mixed_walk_forward(matches, elo, pois, weight_elo=1.0)
    for r in recs:
        assert r["p_mix"] == r["p_elo"]
        assert mixed_probabilities(r, 1.0) == r["p_elo"]


# ── 3. probability sums=1 ──────────────────────────────────

def test_probability_sums_to_one():
    matches = _stream(30)
    for w in (0.0, 0.3, 0.5, 0.7, 1.0):
        elo, pois = _models()
        recs = mixed_walk_forward(matches, elo, pois, weight_elo=w)
        for r in recs:
            assert abs(sum(r["p_mix"]) - 1.0) < 1e-6
            assert abs(sum(r["p_elo"]) - 1.0) < 1e-6
            if r["p_poi"] is not None:
                assert abs(sum(r["p_poi"]) - 1.0) < 1e-6


# ── 4. candidate Poisson hash 与 Stage10 一致 ───────────────

def test_candidate_hash_matches_stage10():
    if not CAND_DIR.exists():
        pytest.skip("Stage10 候选不存在")
    meta = json.loads((CAND_DIR / "metadata.json").read_text(encoding="utf-8"))
    h = hashlib.sha256((CAND_DIR / "poisson_models.json").read_bytes()).hexdigest()
    assert h == meta["model_sha256"]
    assert meta["form_estimator"] == FORM_EXP_LONG_TAIL
    assert meta["form_half_life"] == 12.0 and meta["shrink_fixed_mass"] == 10.0


# ── 5. no future leakage（mixed walk-forward） ───────────────

def test_mixed_walk_forward_no_future_leakage():
    matches = _stream(12)
    elo, pois = _models()
    recs = mixed_walk_forward(matches[:6], elo, pois, weight_elo=0.5)
    p_m6 = recs[-1]["p_mix"]
    # 独立重放（无 m7）→ 一致
    elo2, pois2 = _models()
    recs2 = mixed_walk_forward(matches[:6], elo2, pois2, weight_elo=0.5)
    assert recs2[-1]["p_mix"] == p_m6
    # m7 加入后状态变化（预测点之后）
    elo3, pois3 = _models()
    recs3 = mixed_walk_forward(matches[:7], elo3, pois3, weight_elo=0.5)
    # 严格检查：第 7 场预测 = 只 fit 前 6 场的状态（第 7 场赛果未进入）
    assert recs3[-2]["p_mix"] == p_m6
    # 第 7 场赛果进入状态后，第 8 场预测与"只 fit 前 6 场"的状态不同
    assert recs3[-1]["p_mix"] != p_m6


# ── 6/7. dev/val separation ────────────────────────────────

def test_dev_val_separation():
    matches = []
    for s, label in enumerate(("2023-2024", "2024-2025", "2025-2026")):
        for i in range(10):
            matches.append(_mk("A", "B", 0, f"{2023 + s}-01-{i + 1:02d} 12:00",
                               hs=2, as_=0, key=f"{s}-{i}", season=label))
    dev, val = split_dev_val(matches, seasons=4, holdout=1)
    # 3 赛季：与 backtest.py 同一切片语义 ordered[-5:-1] → 前 2 赛季为 dev
    assert len(dev) == 20 and len(val) == 10
    assert {m["season"] for m in dev} == {"2023-2024", "2024-2025"}
    assert {m["season"] for m in val} == {"2025-2026"}
    # 5 赛季：dev = 前 4，val = 最新 1
    matches5 = []
    for s in range(5):
        label = f"season{s}"
        for i in range(4):
            matches5.append(_mk("A", "B", 0, f"20{20 + s}-01-{i + 1:02d} 12:00",
                                hs=2, as_=0, key=f"{s}-{i}", season=label))
    dev5, val5 = split_dev_val(matches5, seasons=4, holdout=1)
    assert {m["season"] for m in dev5} == {"season0", "season1", "season2", "season3"}
    assert {m["season"] for m in val5} == {"season4"}
    dev_keys = {(m["match_key"]) for m in dev5}
    val_keys = {(m["match_key"]) for m in val5}
    assert not (dev_keys & val_keys)


def test_validation_not_in_selection():
    """权重只从 dev 记录选择；val 记录不参与 select_weight。"""
    matches = []
    for s in range(5):
        label = f"s{s}"
        for i in range(6):
            matches.append(_mk("A", "B", 0, f"20{20 + s}-01-{i + 1:02d} 12:00",
                               hs=2, as_=0, key=f"{s}-{i}", season=label))
    elo, pois = _models()
    recs = mixed_walk_forward(matches, elo, pois, weight_elo=0.5)
    dev, val = split_dev_val(matches, seasons=4, holdout=1)
    dev_keys = {r["match_key"] for r in dev}
    val_keys = {r["match_key"] for r in val}
    rec_dev = [r for r in recs if r["match_key"] in dev_keys]
    rec_val = [r for r in recs if r["match_key"] in val_keys]
    grid = [round(i * 0.1, 6) for i in range(11)]
    best_dev, table_dev = select_weight(rec_dev, grid)
    # 用 dev 的权重在 val 上冻结评价
    val_score = freeze_evaluate(rec_val, best_dev)
    assert val_score["logloss"] is not None
    # val 记录与 dev 记录无交集（选择过程只用 dev）
    assert not (dev_keys & val_keys)


# ── grid 预定义 ─────────────────────────────────────────────

def test_weight_grid_predefined():
    cfg = {"backtest": {"weight_grid_step": 0.1}}
    grid = weight_grid(cfg)
    assert grid == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


# ── 8. deterministic ───────────────────────────────────────

def test_mixed_search_deterministic():
    matches = _stream(20)
    elo1, pois1 = _models()
    elo2, pois2 = _models()
    r1 = mixed_walk_forward(matches, elo1, pois1, weight_elo=0.4)
    r2 = mixed_walk_forward(matches, elo2, pois2, weight_elo=0.4)
    assert r1 == r2


# ── bootstrap paired 一致性 ─────────────────────────────────

def test_paired_bootstrap_alignment():
    matches = _stream(25)
    elo, pois = _models()
    recs = mixed_walk_forward(matches, elo, pois, weight_elo=0.5)
    rows_a = loss_rows(recs, 0.0)
    rows_b = loss_rows(recs, 1.0)
    assert len(rows_a) == len(rows_b) == len([r for r in recs if r["p_poi"]])
    boot = paired_bootstrap(rows_a, rows_b, n_iter=200, seed=42)
    assert boot["n_blocks"] >= 1
    lo, hi = boot["ci95_d_logloss"]
    assert lo <= boot["mean_d_logloss"] <= hi
    with pytest.raises(AssertionError):
        paired_bootstrap(rows_a, rows_b[:-1], n_iter=50, seed=42)


# ── 互补性诊断 ─────────────────────────────────────────────

def test_complementarity_diagnostics():
    import random
    rng = random.Random(7)
    matches = []
    for i in range(40):
        h, a = str(rng.randint(1, 6)), str(rng.randint(1, 6))
        while h == a:
            a = str(rng.randint(1, 6))
        hs, as_ = rng.randint(0, 3), rng.randint(0, 3)
        res = 0 if hs > as_ else (1 if hs == as_ else 2)
        matches.append(_mk(h, a, res, f"2025-01-{i + 1:02d} 12:00", hs=hs,
                           as_=as_, key=f"k{i}"))
    elo, pois = _models()
    recs = mixed_walk_forward(matches, elo, pois, weight_elo=0.5)
    diag = complementarity(recs)
    assert diag["n"] > 0
    for v in diag["p_class_corr"].values():
        assert v is None or -1 <= v <= 1
    assert diag["loss_corr"] is None or -1 <= diag["loss_corr"] <= 1
    assert 0 <= diag["elo_better_share"] <= 1


# ── 9/10. champion / registry 未修改 ───────────────────────

def test_champion_and_registry_unchanged():
    if not REGISTRY_PATH.exists():
        pytest.skip("registry 不存在")
    before = hashlib.sha256(REGISTRY_PATH.read_bytes()).hexdigest()
    conn = sqlite3.connect(str(REGISTRY_PATH))
    try:
        champ_before = conn.execute(
            "SELECT model_id, model_type, status, weight_elo FROM models "
            "WHERE status='champion' ORDER BY model_id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    # 混合搜索全程不触碰 registry（只读 + 计算）
    matches = _stream(10)
    elo, pois = _models()
    mixed_walk_forward(matches, elo, pois, weight_elo=0.3)
    select_weight([{"match_key": "k0", "competition_id": "36", "season": "s",
                    "result": 0, "p_elo": [0.5, 0.25, 0.25],
                    "p_poi": [0.4, 0.3, 0.3]}],
                  [0.0, 0.5, 1.0])
    assert hashlib.sha256(REGISTRY_PATH.read_bytes()).hexdigest() == before
    conn = sqlite3.connect(str(REGISTRY_PATH))
    try:
        champ_after = conn.execute(
            "SELECT model_id, model_type, status, weight_elo FROM models "
            "WHERE status='champion' ORDER BY model_id DESC LIMIT 1").fetchone()
    finally:
        conn.close()
    assert champ_before == champ_after
