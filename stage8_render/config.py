"""
阶段 8 统一配置加载。
"""
import json
import os
from pathlib import Path
from typing import Any

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from project_config import DECISION_EV_EXTREME  # noqa: E402

CONFIG_FILE = Path(__file__).resolve().parent / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "output_root": "output",
    "index_title": "足球量化分析 - 全链路报告",
    # EV 极端阈值（与 Stage5/7 同源）：best EV 展示过滤用——
    # Stage8 只负责展示，不改变 Stage7 决策语义（E，2026-08-16）
    "ev_extreme_threshold": DECISION_EV_EXTREME,
    # 精选下注清单（2026-08-16 定位转变 + 动态数量）：
    #   不固定输出数量——质量线制：score ≥ shortlist_min_score（★★ 级）
    #   的候选全部入选（数量随当天质量动态浮动）；shortlist_max_size 仅
    #   作上限保护（防质量线内数量爆炸）；无达标时显示空态（宁缺毋滥）。
    "shortlist_min_score": 60,
    "shortlist_max_size": 20,
}

_ENV_PREFIX = "FOOTBALL_RENDER_"


def load_config(config_path: str | Path | None = None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    file_path = Path(config_path) if config_path else CONFIG_FILE
    if file_path.exists():
        with open(file_path, encoding="utf-8") as f:
            file_cfg = json.load(f)
        for key in DEFAULT_CONFIG:
            if key in file_cfg:
                cfg[key] = file_cfg[key]
    for key, default in DEFAULT_CONFIG.items():
        env_val = os.getenv(_ENV_PREFIX + key.upper())
        if env_val is not None:
            try:
                cfg[key] = _coerce(env_val, default)
            except ValueError:
                pass
    cfg["output_root"] = (PROJECT_ROOT / cfg["output_root"]).resolve()
    return cfg


def _coerce(raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw
