"""
阶段 4 统一配置加载（默认值 ← config.json ← FOOTBALL_ENGINE_ 环境变量，顶层标量）。
"""
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = Path(__file__).resolve().parent / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "training_db_path": "data/training.db",
    "model_dir": "stage3_model/models",
    "registry_db_path": "data/model_registry.db",
    "football_db_path": "data/football.db",
    "output_root": "output",
    "context": {
        "window_size": 10,   # 攻防强度滚动窗口
        "form_window": 5,    # 近期状态窗口
        "min_baseline_matches": 20,  # 联赛基线最少场次（不足 → None）
    },
    "model": {
        "default_weight_elo": 0.5,   # 无 champion 时的默认混合权重
        "ou_lines": [1.5, 2.5, 3.5],
        "ah_lines": [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5],
        "max_goals": 6,
    },
    "market": {
        "movement_velocity_window": 120,  # velocity 计算的时间窗（分钟）
        "min_companies": 3,               # 少于该公司数的 consensus 标 unavailable
    },
}

_ENV_PREFIX = "FOOTBALL_ENGINE_"


def load_config(config_path: str | Path | None = None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    file_path = Path(config_path) if config_path else CONFIG_FILE
    if file_path.exists():
        with open(file_path, encoding="utf-8") as f:
            file_cfg = json.load(f)
        _deep_merge(cfg, file_cfg)

    for key, default in DEFAULT_CONFIG.items():
        if isinstance(default, (dict, list)):
            continue
        env_val = os.getenv(_ENV_PREFIX + key.upper())
        if env_val is not None:
            try:
                cfg[key] = _coerce(env_val, default)
            except ValueError:
                pass

    for key in ("training_db_path", "model_dir", "registry_db_path",
                "football_db_path", "output_root"):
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
