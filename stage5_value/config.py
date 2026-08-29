"""
阶段 5 统一配置加载（默认值 ← config.json ← FOOTBALL_VALUE_ 环境变量，顶层标量）。
"""
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from project_config import (DECISION_MIN_EV, DECISION_EV_EXTREME,  # noqa: E402
                            QUOTE_OUTLIER_REL_DEV, QUOTE_OUTLIER_MAD_K,
                            MIN_SUPPORT_FOR_UNKNOWN_TIER)

CONFIG_FILE = Path(__file__).resolve().parent / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "football_db_path": "data/football.db",
    "output_root": "output",
    # EV eligibility 阈值：只输出 EV > min_ev 的候选。
    # 与 Stage 7 最终决策阈值同源（project_config.DECISION_MIN_EV）——
    # Stage 5 不制造 Stage 7 必然淘汰的低 EV 候选。
    "min_ev": DECISION_MIN_EV,
    # 每场每市场类型最多输出的候选数（0 = 不限制；聚合后按合同计）
    "max_quotes_per_match": 0,
    # 每个投注合同保留的可执行报价数（Top K，按 EV/新鲜度排序）；0 = 不裁剪
    "top_k_quotes_per_contract": 3,
    # ── Quote Quality Gate（2026-08-16） ──
    "bookmaker_tiers_path": "stage5_value/bookmaker_tiers.json",
    # Cross-book outlier（median+MAD）：相对 median 偏离超此值 且
    # （MAD≈0 或 MAD z 分超限）→ quote_outlier（剔除出正式候选）
    "quote_outlier_rel_dev": QUOTE_OUTLIER_REL_DEV,
    "quote_outlier_mad_k": QUOTE_OUTLIER_MAD_K,
    # 孤立报价保护：unknown/tier3 报价需 ≥ 此数的同合同有效报价支撑；
    # tier1/2 单家可信（不设门槛）
    "min_support_for_unknown_tier": MIN_SUPPORT_FOR_UNKNOWN_TIER,
    # EV 极端阈值（异常检查触发器，与 Stage7/8 同源）：
    # 标记 ev_extreme（不剔除）；Stage7 结合 quote_quality 决定 SKIP 或放行
    "ev_extreme_threshold": DECISION_EV_EXTREME,
}

_ENV_PREFIX = "FOOTBALL_VALUE_"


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

    cfg["football_db_path"] = (PROJECT_ROOT / cfg["football_db_path"]).resolve()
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
