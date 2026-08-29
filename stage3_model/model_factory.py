"""
模型统一初始化 factory（2026-08-16）

Backtest / Validation / Production 使用完全相同的模型初始化语义，
避免"手工算好 draw_base 再传入"导致 draw_fixed 行为漂移：

- cfg.elo.draw_base = None  → 全部走 dynamic（draw_fixed=False，随真实赛果滚动学习）
- cfg.elo.draw_base = 数值   → 三者全部 fixed

load 路径（增量训练加载持久化状态）不经过 factory——加载的状态
（含 draw_fixed / draw_count）保持原样，这是持久化语义，不是初始化分歧。
"""
from .elo import EloModel
from .poisson import PoissonModel, FORM_LEGACY_WINDOW


def build_elo_model(cfg: dict) -> EloModel:
    """按配置构建 EloModel（draw_base 原样传入：None → dynamic 学习）。"""
    return EloModel(initial_rating=cfg["elo"]["initial_rating"],
                    k_factor=cfg["elo"]["k_factor"],
                    home_advantage=cfg["elo"]["home_advantage"],
                    draw_base=cfg["elo"].get("draw_base"))


def build_poisson_model(cfg: dict, form_estimator: str | None = None
                        ) -> PoissonModel:
    """Poisson 全部参数统一来自 config（含 shrink_k——早期版本漏传，
    导致 backtest/validation 静默使用 class default 3.0 而训练用配置值）。

    form_estimator：显式指定或读 cfg（默认 legacy_window，保持生产行为；
    Stage 9 实现能力但默认不切换）。
    """
    return PoissonModel(window_size=cfg["poisson"]["window_size"],
                        lambda_floor=cfg["poisson"]["lambda_floor"],
                        max_goals=cfg["poisson"]["max_goals"],
                        shrink_k=cfg["poisson"].get("shrink_k", 3.0),
                        form_estimator=form_estimator or cfg["poisson"].get(
                            "form_estimator", FORM_LEGACY_WINDOW))
