"""Poisson 参数统一回归测试（2026-08-16，Problem B）。

非默认配置（shrink_k=7.25, window_size=8）下，所有构造路径
（full training / backtest / validation / load_or_new 新建）必须
拿到完全一致的参数。任何路径忘记传 shrink_k（回退 class default 3.0）
都会被本测试发现。
"""
import pytest

from stage3_model.model_factory import build_poisson_model
from stage3_model.poisson import PoissonModel, load_or_new
from stage3_model.backtest import run_backtest
from stage3_model.validate import run_validation


@pytest.fixture
def pcfg(cfg):
    """非默认 poisson 参数（shrink_k=7.25 + window=8）。"""
    c = dict(cfg)
    c["poisson"] = {"window_size": 8, "lambda_floor": 0.2,
                    "max_goals": 6, "shrink_k": 7.25}
    return c


def _assert_params(model, expect_shrink=7.25, expect_window=8):
    assert model.window == expect_window
    assert model.shrink_k == expect_shrink
    assert model.lambda_floor == 0.2
    assert model.max_goals == 6


# ── 1. factory（full training 与 backtest/validation 共用） ──

def test_factory_passes_all_config_params(pcfg):
    model = build_poisson_model(pcfg)
    _assert_params(model)


# ── 2. backtest 路径 ────────────────────────────────────────

def test_backtest_constructs_with_config_params(pcfg, matches, monkeypatch):
    calls = []
    orig_init = PoissonModel.__init__

    def spy_init(self, window_size=10, lambda_floor=0.2, max_goals=6, shrink_k=3.0,
                 form_estimator="legacy_window", form_half_life=12.0,
                 shrink_fixed_mass=10.0):
        calls.append({"window_size": window_size, "shrink_k": shrink_k})
        orig_init(self, window_size, lambda_floor, max_goals, shrink_k,
                  form_estimator=form_estimator, form_half_life=form_half_life,
                  shrink_fixed_mass=shrink_fixed_mass)

    monkeypatch.setattr(PoissonModel, "__init__", spy_init)
    result = run_backtest(pcfg, matches, seasons=2)
    assert result["summary"]["n_matches"] > 0
    assert calls, "backtest 未构造 PoissonModel"
    # 任何一次构造漏传 shrink_k → 此处 catch 到 3.0
    assert all(c["shrink_k"] == 7.25 for c in calls), f"backtest 漏传 shrink_k: {calls}"
    assert all(c["window_size"] == 8 for c in calls), f"backtest 漏传 window: {calls}"


# ── 3. validation 路径 ──────────────────────────────────────

def test_validation_constructs_with_config_params(pcfg, matches, monkeypatch):
    calls = []
    orig_init = PoissonModel.__init__

    def spy_init(self, window_size=10, lambda_floor=0.2, max_goals=6, shrink_k=3.0,
                 form_estimator="legacy_window", form_half_life=12.0,
                 shrink_fixed_mass=10.0):
        calls.append({"window_size": window_size, "shrink_k": shrink_k})
        orig_init(self, window_size, lambda_floor, max_goals, shrink_k,
                  form_estimator=form_estimator, form_half_life=form_half_life,
                  shrink_fixed_mass=shrink_fixed_mass)

    monkeypatch.setattr(PoissonModel, "__init__", spy_init)
    result = run_validation(pcfg, matches, weight_elo=0.5, holdout_seasons=1)
    assert result["summary"]["n_holdout"] > 0
    assert calls, "validation 未构造 PoissonModel"
    assert all(c["shrink_k"] == 7.25 for c in calls), f"validation 漏传 shrink_k: {calls}"
    assert all(c["window_size"] == 8 for c in calls), f"validation 漏传 window: {calls}"


# ── 4. online / load_or_new ─────────────────────────────────

def test_load_or_new_new_model_uses_config_params(pcfg, tmp_path):
    path = tmp_path / "poisson_models.json"   # 不存在 → 新建
    model = load_or_new(path, pcfg)
    _assert_params(model)


def test_load_or_new_matching_params_no_retrain(pcfg, tmp_path):
    path = tmp_path / "poisson_models.json"
    saved = build_poisson_model(pcfg)
    saved.fit([{"competition_id": "36", "home_team_id": "1", "away_team_id": "2",
                "home_score": 2, "away_score": 0, "result": 0,
                "time": "2026-01-01 12:00", "match_key": "k1"}])
    saved.save(path)
    model = load_or_new(path, pcfg)
    assert not model.requires_full_retrain
    _assert_params(model)


def test_load_or_new_detects_param_drift(pcfg, tmp_path):
    """持久化参数与 config 不一致（如旧模型 shrink_k=3.0）→
    requires_full_retrain（fail-closed，预测被禁），绝不静默沿用旧参数。"""
    path = tmp_path / "poisson_models.json"
    old = PoissonModel(window_size=10, lambda_floor=0.2, max_goals=6, shrink_k=3.0)
    old.fit([{"competition_id": "36", "home_team_id": "1", "away_team_id": "2",
              "home_score": 2, "away_score": 0, "result": 0,
              "time": "2026-01-01 12:00", "match_key": "k1"}])
    old.save(path)
    model = load_or_new(path, pcfg)   # cfg: shrink_k=7.25, window=8
    assert model.requires_full_retrain, "参数漂移未标记 requires_full_retrain"
    # 预测被禁（lambdas 返回 None）→ 训练侧下次强制全量 refit
    assert model.lambdas("36", "1", "2") == (None, None)


# ── 5. 训练全量分支（cmd_train_poisson 同源 factory） ────────

def test_full_training_constructor_is_factory(pcfg, tmp_path):
    """full retrain 分支 = build_poisson_model（main.py 已接线）；这里验证
    factory 产出即训练用实例参数，防止未来某路径换成裸构造。"""
    import inspect
    from stage3_model import main as main_mod
    src = inspect.getsource(main_mod)
    # full 分支必须引用 build_poisson_model，禁止裸 PoissonModel 构造
    assert "build_poisson_model(cfg)" in src
    assert "model = build_poisson_model(cfg)" in src
