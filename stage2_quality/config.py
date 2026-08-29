"""
质量判断 — 统一配置加载

优先级：默认值 < config.json < 环境变量（FOOTBALL_QUALITY_ 前缀）。

架构原则：参数不写入源码。所有阈值都在配置中，便于后续调参。
"""
import json
import os
from pathlib import Path
from typing import Any

# stage2_quality/ 的上级 = 项目根
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_FILE = Path(__file__).resolve().parent / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    # 赔率新鲜度：距最新快照超过阈值视为过期
    "odds_expiry_minutes": 60,
    "odds_stale_warn_minutes": 30,
    # bookmaker 数量下限
    "min_bookmakers_1x2": 5,
    "min_bookmakers_asian": 3,
    "min_bookmakers_overdown": 3,
    # 快照（变化记录）数量下限
    "min_1x2_snapshots": 20,
    "min_asian_snapshots": 10,
    "min_overdown_snapshots": 10,
    # 历史覆盖（历史数据库/ 目录）
    "min_history_seasons": 3,
    "min_history_matches": 300,
    "min_score_coverage": 0.8,
    # 路径（相对项目根解析）
    "history_db_root": "历史数据库",
    "output_root": "output",
}

# 检查项严重级别：critical fail → FAIL；normal fail → CONDITIONAL；info 仅提示
_DEFAULT_SEVERITY: dict[str, str] = {
    "kickoff_status": "critical",
    "basic_info": "normal",
    "odds_1x2_exists": "critical",
    "bookmaker_1x2_count": "critical",
    "bookmaker_asian_count": "normal",
    "odds_freshness": "critical",
    "odds_sufficiency": "normal",
    "asian_overdown_current": "normal",
    "history_matches": "info",
    "history_coverage": "info",
}

_ENV_PREFIX = "FOOTBALL_QUALITY_"


def _coerce(raw: str, default: Any) -> Any:
    """按默认值类型转换环境变量字符串。"""
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def load_config(config_path: str | Path | None = None) -> dict:
    """加载配置：默认值 ← config.json ← 环境变量。返回新 dict，不改全局。"""
    cfg = dict(DEFAULT_CONFIG)

    file_path = Path(config_path) if config_path else CONFIG_FILE
    cfg["severity"] = dict(_DEFAULT_SEVERITY)
    if file_path.exists():
        with open(file_path, encoding="utf-8") as f:
            file_cfg = json.load(f)
        for key in DEFAULT_CONFIG:
            if key in file_cfg:
                cfg[key] = file_cfg[key]
        if isinstance(file_cfg.get("severity"), dict):
            cfg["severity"].update(file_cfg["severity"])

    for key, default in DEFAULT_CONFIG.items():
        env_val = os.getenv(_ENV_PREFIX + key.upper())
        if env_val is not None:
            try:
                cfg[key] = _coerce(env_val, default)
            except ValueError:
                pass  # 非法环境变量忽略，保留现有值

    # 路径按项目根解析为绝对路径
    cfg["history_db_root"] = (PROJECT_ROOT / cfg["history_db_root"]).resolve()
    cfg["output_root"] = (PROJECT_ROOT / cfg["output_root"]).resolve()
    return cfg
