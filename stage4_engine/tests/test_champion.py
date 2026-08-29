"""champion fail-closed 回归测试（2026-08-16，Problem A）。

Elo + Poisson 双模型就绪（mixed 模式）时，无合法 champion 必须抛
ModelUnavailableError——禁止静默 fallback 到 default_weight_elo=0.5。
合法 elo_only（Poisson 缺失/旧 schema 需重训）不受影响。
"""
import json
import pytest

from stage4_engine.model_engine import (ModelEngine, ModelUnavailableError,
                                        _validate_champion, _file_sha256)
from stage3_model.registry import register_model, set_champion


def _write_model_files(cfg):
    """写 Elo/Poisson 模型文件（不注册 champion）。"""
    from stage3_model.elo import EloModel
    from stage3_model.poisson import PoissonModel
    elo = EloModel(draw_base=0.25)
    elo.update("27", "29", 0, "2026-01-20 12:00")
    elo.ratings["27"] = 1650.0
    elo.ratings["29"] = 1450.0
    elo_path = cfg["model_dir"] / "elo_ratings.json"
    elo.save(elo_path)
    pois = PoissonModel()
    pois.fit([
        {"competition_id": "36", "home_team_id": "27", "away_team_id": "29",
         "home_score": 2, "away_score": 0, "result": 0, "time": "2026-01-20 12:00"},
        {"competition_id": "36", "home_team_id": "29", "away_team_id": "27",
         "home_score": 0, "away_score": 2, "result": 2, "time": "2026-01-21 12:00"},
    ])
    poi_path = cfg["model_dir"] / "poisson_models.json"
    pois.save(poi_path)
    return elo_path, poi_path


def _register_champion(cfg, weight_elo=0.5, elo_sha=None, poi_sha=None,
                       model_type="mixed"):
    mid = register_model(cfg["registry_db_path"], model_type, version="v-1",
                         trained_at="2026-08-11T00:00:00+08:00",
                         trained_until="2026-08-10 23:59",
                         params={"weight_elo": weight_elo},
                         weight_elo=weight_elo,
                         status="valid",
                         elo_sha256=elo_sha, poisson_sha256=poi_sha)
    set_champion(cfg["registry_db_path"], mid)
    return mid


# ── mixed 模式：合法 champion 必须存在 ─────────────────────

def test_mixed_with_valid_champion_uses_champion_weight(tmp_path, cfg):
    elo_path, poi_path = _write_model_files(cfg)
    _register_champion(cfg, weight_elo=0.3,
                       elo_sha=_file_sha256(elo_path),
                       poi_sha=_file_sha256(poi_path))
    engine, info = ModelEngine.load_defaults(cfg)
    assert engine.weight_elo == 0.3          # 权重来自 champion，不是默认 0.5
    assert info["model_mode"] == "mixed"
    assert info["champion_id"] is not None
    assert info["weight_elo"] == 0.3
    assert info["champion_version"] == "v-1"


def test_mixed_without_champion_fails_closed(tmp_path, cfg):
    """双模型就绪 + 无 champion → 抛错，绝不静默用 0.5。"""
    _write_model_files(cfg)
    with pytest.raises(ModelUnavailableError, match="champion"):
        ModelEngine.load_defaults(cfg)


def test_mixed_champion_without_weight_fails_closed(tmp_path, cfg):
    _write_model_files(cfg)
    _register_champion(cfg, weight_elo=None)
    with pytest.raises(ModelUnavailableError):
        ModelEngine.load_defaults(cfg)


def test_mixed_champion_weight_out_of_range_fails_closed(tmp_path, cfg):
    _write_model_files(cfg)
    _register_champion(cfg, weight_elo=1.5)
    with pytest.raises(ModelUnavailableError):
        ModelEngine.load_defaults(cfg)


def test_mixed_champion_hash_mismatch_fails_closed(tmp_path, cfg):
    """champion 绑定 hash 与当前模型文件不一致（文件被未验证训练覆盖）
    → fail-closed。"""
    elo_path, poi_path = _write_model_files(cfg)
    _register_champion(cfg, weight_elo=0.5,
                       elo_sha=_file_sha256(elo_path),
                       poi_sha="0" * 64)     # 伪造：与 poisson 文件不符
    with pytest.raises(ModelUnavailableError, match="poisson_sha256"):
        ModelEngine.load_defaults(cfg)


def test_champion_wrong_model_type_fails_closed(tmp_path, cfg):
    """champion 不是 mixed（如 elo/poisson 训练记录被误设 champion）→ 拒绝。"""
    _write_model_files(cfg)
    _register_champion(cfg, weight_elo=0.5, model_type="elo")
    with pytest.raises(ModelUnavailableError, match="非 mixed"):
        ModelEngine.load_defaults(cfg)


# ── 合法降级模式：champion 不是必需 ────────────────────────

def test_elo_only_without_champion_allowed(tmp_path, cfg):
    """Poisson 文件缺失 → 合法 elo_only，不需要 champion。"""
    from stage3_model.elo import EloModel
    elo = EloModel(draw_base=0.25)
    elo.ratings["27"] = 1650.0
    elo.save(cfg["model_dir"] / "elo_ratings.json")
    engine, info = ModelEngine.load_defaults(cfg)
    assert info["model_mode"] == "elo_only"
    assert info["champion_id"] is None
    assert info["weight_elo"] is None        # 审计：权重未使用
    result = engine.run("36", "27", "29")
    assert result["sources"]["model"] == "elo_only"


def test_poisson_old_schema_allows_elo_only(tmp_path, cfg):
    """Poisson 文件为旧 schema（requires_full_retrain，预测被禁）→
    视为无 coverage，不触发 mixed 的 champion 强制。"""
    from stage3_model.elo import EloModel
    elo = EloModel(draw_base=0.25)
    elo.ratings["27"] = 1650.0
    elo.save(cfg["model_dir"] / "elo_ratings.json")
    poi_path = cfg["model_dir"] / "poisson_models.json"
    poi_path.write_text(json.dumps({
        "model_type": "poisson", "schema_version": 1,
        "params": {"window_size": 10, "lambda_floor": 0.2,
                   "max_goals": 6, "shrink_k": 3.0},
        "trained_until": "2026-01-01 10:00", "comps": {},
    }), encoding="utf-8")
    engine, info = ModelEngine.load_defaults(cfg)
    assert info["model_mode"] == "elo_only"
    assert engine.run("36", "27", "29")["sources"]["model"] == "elo_only"


def test_no_models_no_champion(tmp_path, cfg):
    engine, info = ModelEngine.load_defaults(cfg)
    assert info["model_mode"] == "no_model"
    assert engine.run("36", "27", "29")["p_1x2"] is None


# ── _validate_champion 单元 ─────────────────────────────────

def test_validate_champion_accepts_legacy_null_hash(tmp_path, cfg):
    """旧库 champion 无 hash 绑定（NULL）→ 无法校验但放行（兼容升级）。"""
    from stage3_model.registry import get_champion
    _write_model_files(cfg)
    _register_champion(cfg, weight_elo=0.5, elo_sha=None, poi_sha=None)
    champion = get_champion(cfg["registry_db_path"])
    ok, reason = _validate_champion(champion, cfg,
                                    cfg["model_dir"] / "elo_ratings.json",
                                    cfg["model_dir"] / "poisson_models.json")
    assert ok, reason
