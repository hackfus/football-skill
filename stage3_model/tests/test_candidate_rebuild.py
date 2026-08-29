"""Stage 10 — candidate rebuild & artifact validation 测试（2026-08-16）。

1. candidate train/save/load
2. schema metadata
3. legacy/current model coexist
4. candidate path 不覆盖 production
5. candidate reload benchmark parity
6. incremental update parity（persisted + incremental == full replay）
7. no future leakage
8. deterministic
9. production model hash before/after 不变
10. registry/champion before/after 不变
"""
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from stage3_model.poisson import (PoissonModel, FORM_EXP_LONG_TAIL,
                                  FORM_LEGACY_WINDOW, SCHEMA_VERSION)
from stage3_model.experiments.benchmark import walk_forward, metrics

PROD_MODEL_PATH = Path("stage3_model/models/poisson_models.json")
REGISTRY_PATH = Path("data/model_registry.db")


def _fm10():
    return PoissonModel(form_estimator=FORM_EXP_LONG_TAIL, form_half_life=12.0,
                        shrink_k=3.0, shrink_fixed_mass=10.0)


def _mk(home, away, result, t, comp="36", season="2024-2025", hs=1, as_=0,
        key=None):
    return {"match_key": key or f"{t}|{home}{away}", "time": t, "season": season,
            "competition_id": comp, "competition_name": "L", "route": "leagues",
            "country": "英格兰", "is_neutral": 0,
            "home_team_id": home, "away_team_id": away, "result": result,
            "home_score": hs, "away_score": as_}


def _stream(n=40, gf=2, ga=1):
    return [_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=gf, as_=ga,
                key=f"k{i}") for i in range(n)]


# ── 1. candidate train/save/load ────────────────────────────

def test_candidate_train_save_load(tmp_path):
    cand = _fm10()
    cand.fit(_stream(25))
    p = tmp_path / "candidate/poisson_models.json"
    p.parent.mkdir(parents=True)
    cand.save(p)
    loaded = PoissonModel.load(p)
    assert loaded.form_estimator == FORM_EXP_LONG_TAIL
    assert loaded._exp_form == cand._exp_form
    assert loaded.lambdas("36", "A", "B") == cand.lambdas("36", "A", "B")


# ── 2. schema metadata ──────────────────────────────────────

def test_candidate_metadata(tmp_path):
    cand = _fm10()
    cand.fit(_stream(10))
    p = tmp_path / "poisson_models.json"
    cand.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["form_estimator"] == FORM_EXP_LONG_TAIL
    assert data["params"]["form_half_life"] == 12.0
    assert data["params"]["shrink_fixed_mass"] == 10.0
    assert data["params"]["shrink_k"] == 3.0
    assert "exp_form" in data
    assert data["trained_until"] == "2025-01-10 12:00"


# ── 3. legacy/current model coexist ─────────────────────────

def test_legacy_and_candidate_coexist(tmp_path):
    """production 旧模型（v2/legacy）与候选（v3/exp）同进程共存。"""
    if not PROD_MODEL_PATH.exists():
        pytest.skip("production 模型文件不存在")
    prod = PoissonModel.load(PROD_MODEL_PATH)
    assert prod.form_estimator == FORM_LEGACY_WINDOW
    assert not prod.requires_full_retrain
    lam = prod.lambdas("36", "27", "29")
    assert lam is not None and lam[0] > 0   # production 模型可正常预测
    cand = _fm10()
    cand.fit(_stream(10))
    p = tmp_path / "cand.json"
    cand.save(p)
    loaded = PoissonModel.load(p)
    assert loaded.form_estimator == FORM_EXP_LONG_TAIL
    # 两个 estimator 互不干扰
    assert prod.form_estimator == FORM_LEGACY_WINDOW
    assert loaded.lambdas("36", "A", "B") is not None


# ── 4. candidate path 不覆盖 production ─────────────────────

def test_candidate_path_does_not_overwrite_production(tmp_path):
    if not PROD_MODEL_PATH.exists():
        pytest.skip("production 模型文件不存在")
    before = hashlib.sha256(PROD_MODEL_PATH.read_bytes()).hexdigest()
    cand = _fm10()
    cand.fit(_stream(10))
    cand.save(tmp_path / "candidate.json")     # 候选路径（tmp）
    assert hashlib.sha256(PROD_MODEL_PATH.read_bytes()).hexdigest() == before
    # 候选目录命名规范（candidates/...）与 production 分离
    assert tmp_path / "candidate.json" != PROD_MODEL_PATH


# ── 5. candidate reload benchmark parity ────────────────────

def test_candidate_reload_benchmark_parity(tmp_path):
    """reload 后的候选在相同流上产出与全量 replay 相同的预测。"""
    matches = _stream(30)
    full = walk_forward(matches, _fm10())      # 全量 replay（预测全部场次）
    cand = _fm10()
    cand.fit(matches[:20])
    p = tmp_path / "cand.json"
    cand.save(p)
    loaded = PoissonModel.load(p)
    tail = walk_forward(matches[20:], loaded)  # 从 persisted 状态继续
    assert len(tail) == len(full) - 20
    for r_tail, r_full in zip(tail, full[20:]):
        assert r_tail["match_key"] == r_full["match_key"]
        assert r_tail["p_1x2"] == r_full["p_1x2"]
        assert r_tail["lam_home"] == r_full["lam_home"]
    # 指标一致
    assert metrics(tail)["logloss"] == metrics(full[20:])["logloss"]


# ── 6. incremental update parity ────────────────────────────

def test_persisted_incremental_equals_full_replay(tmp_path):
    matches = _stream(40)
    full = _fm10()
    full.fit(matches)
    cand = _fm10()
    cand.fit(matches[:25])
    p = tmp_path / "cand.json"
    cand.save(p)
    loaded = PoissonModel.load(p)
    cursor = (loaded.trained_until, loaded.trained_last_key or "")
    loaded.fit(matches[25:], from_cursor=cursor)
    assert loaded._exp_form == full._exp_form
    assert loaded.trained_until == full.trained_until
    for cid, comp in full.comps.items():
        for attr in ("sum_home", "n_home", "sum_away", "n_away",
                     "sum_all", "n_all"):
            assert getattr(loaded.comps[cid], attr) == getattr(comp, attr)
    assert loaded.lambdas("36", "A", "B") == full.lambdas("36", "A", "B")


# ── 7. no future leakage ────────────────────────────────────

def test_candidate_no_future_leakage():
    matches = _stream(12)
    m = _fm10()
    m.fit(matches[:6])
    p1 = m.lambdas("36", "A", "B")
    m2 = _fm10()
    m2.fit(matches[:6])
    assert m2.lambdas("36", "A", "B") == p1
    m.fit([dict(matches[6], home_score=5, away_score=0, result=0)])
    assert m.lambdas("36", "A", "B") != p1


# ── 8. deterministic ───────────────────────────────────────

def test_candidate_deterministic(tmp_path):
    matches = _stream(20)
    r1 = walk_forward(matches, _fm10())
    r2 = walk_forward(matches, _fm10())
    assert r1 == r2
    # save/load 幂等（两次 roundtrip 结果一致）
    p = tmp_path / "c.json"
    m = _fm10()
    m.fit(matches)
    m.save(p)
    a = PoissonModel.load(p)
    a.save(p)
    b = PoissonModel.load(p)
    assert a._exp_form == b._exp_form


# ── 9. production model hash 不变 ───────────────────────────

def test_production_model_hash_unchanged():
    if not PROD_MODEL_PATH.exists():
        pytest.skip("production 模型文件不存在")
    before = hashlib.sha256(PROD_MODEL_PATH.read_bytes()).hexdigest()
    m = _fm10()
    m.fit(_stream(15))
    import tempfile
    p = Path(tempfile.mkdtemp()) / "c.json"
    m.save(p)
    PoissonModel.load(p)
    assert hashlib.sha256(PROD_MODEL_PATH.read_bytes()).hexdigest() == before


# ── 10. registry/champion 不变 ──────────────────────────────

def test_registry_champion_unchanged():
    if not REGISTRY_PATH.exists():
        pytest.skip("registry 不存在")
    before = hashlib.sha256(REGISTRY_PATH.read_bytes()).hexdigest()
    conn0 = sqlite3.connect(str(REGISTRY_PATH))
    try:
        champion_before = conn0.execute(
            "SELECT model_id, model_type, version, weight_elo FROM models "
            "WHERE status='champion' ORDER BY model_id DESC LIMIT 1").fetchone()
        n_champion_before = conn0.execute(
            "SELECT COUNT(*) FROM models WHERE status='champion'").fetchone()[0]
    finally:
        conn0.close()
    # candidate 构建/保存/加载全程不触碰 registry
    m = _fm10()
    m.fit(_stream(10))
    import tempfile
    p = Path(tempfile.mkdtemp()) / "c.json"
    m.save(p)
    PoissonModel.load(p)
    conn = sqlite3.connect(str(REGISTRY_PATH))
    try:
        champion_after = conn.execute(
            "SELECT model_id, model_type, version, weight_elo FROM models "
            "WHERE status='champion' ORDER BY model_id DESC LIMIT 1").fetchone()
        n_champion_after = conn.execute(
            "SELECT COUNT(*) FROM models WHERE status='champion'").fetchone()[0]
    finally:
        conn.close()
    assert hashlib.sha256(REGISTRY_PATH.read_bytes()).hexdigest() == before
    # champion 行内容与数量完全一致（未被清除/替换/新增）
    assert n_champion_before == n_champion_after
    assert champion_before == champion_after
