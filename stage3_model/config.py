"""
阶段 3 统一配置加载

优先级：默认值 < config.json < 环境变量（FOOTBALL_MODEL_ 前缀，仅顶层标量）。
路径统一按项目根解析为绝对路径。
"""
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = Path(__file__).resolve().parent / "config.json"

# 12 大联赛（football资料：12大联赛实战特点大全）— 回测默认聚焦范围
TOP12_LEAGUES: dict[str, str] = {
    "36": "英超", "31": "西甲", "8": "德甲", "34": "意甲", "11": "法甲",
    "4": "巴甲", "21": "美职联", "22": "挪超", "26": "瑞典超",
    "15": "韩职联", "25": "日职联", "13": "芬超",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "history_db_root": "历史数据库",
    "training_db_path": "data/training.db",
    "model_dir": "stage3_model/models",
    "registry_db_path": "data/model_registry.db",
    "output_root": "output",
    # Poisson 定期 refit 周期（架构：每 3 个月采集一次历史数据重新训练）
    "refit_interval_days": 90,
    # 训练库数据新鲜度：最新完赛距今超过此天数 → dataset stale
    # （即使模型已追上 dataset，数据入口未同步也不宣布整体 fresh）
    "dataset_max_age_days": 3,
    "elo": {
        "initial_rating": 1500,
        "k_factor": 20,
        "home_advantage": 65,
        "draw_base": None,  # None → 用训练数据全局平局率估计
    },
    "poisson": {
        "window_size": 10,       # 每队强度滚动窗口（最近 N 场）
        "lambda_floor": 0.2,     # λ 下限，防退化
        "max_goals": 6,          # 比分矩阵最小 support（尾概率 <1e-8 时动态扩展）
        "shrink_k": 3.0,         # 攻防强度小样本收缩（向联赛均值 1 收缩）
    },
    "backtest": {
        "seasons": 4,            # 每个联赛最近 N 个完整赛季（回测窗口）
        "exclude_latest_seasons": 1,  # 窗口排除最新赛季（留作 validation 独立 holdout）
        "weight_grid_step": 0.1, # weight_elo 搜索步长
        "competitions": list(TOP12_LEAGUES.keys()),
        "include_all": False,    # True → 忽略 competitions 过滤，全量回测
    },
    "validate": {
        "holdout_seasons": 1,    # 最新 N 个完整赛季作 holdout
        "min_sample": 100,       # 赛事/簇验证最小样本（competition_diagnostics 同源）
        "stale_after_days": 30,  # 2026-08-17：训练数据超过该天数 → 赛事状态 STALE（决策层 WAIT）
    },
}

_ENV_PREFIX = "FOOTBALL_MODEL_"


def load_config(config_path: str | Path | None = None) -> dict:
    """加载配置：默认值 ← config.json ← 环境变量（顶层标量）。"""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # 深拷贝

    file_path = Path(config_path) if config_path else CONFIG_FILE
    if file_path.exists():
        with open(file_path, encoding="utf-8") as f:
            file_cfg = json.load(f)
        _deep_merge(cfg, file_cfg)

    # 环境变量覆盖顶层标量（嵌套子配置走 config.json）
    for key, default in DEFAULT_CONFIG.items():
        if isinstance(default, (dict, list)):
            continue
        env_val = os.getenv(_ENV_PREFIX + key.upper())
        if env_val is not None:
            try:
                cfg[key] = _coerce(env_val, default)
            except ValueError:
                pass

    # 路径按项目根解析
    for key in ("history_db_root", "training_db_path", "model_dir",
                "registry_db_path", "output_root"):
        cfg[key] = (PROJECT_ROOT / cfg[key]).resolve()
    return cfg


def _deep_merge(base: dict, override: dict) -> None:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _coerce(raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw
