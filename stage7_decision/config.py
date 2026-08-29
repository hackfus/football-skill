"""
阶段 7 统一配置加载（默认值 ← config.json ← FOOTBALL_DECISION_ 环境变量，顶层标量）。
"""
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from project_config import (DECISION_MIN_EV, DECISION_EV_EXTREME,
                            COLD_VALUE_MIN_MARGIN_PP, COLD_VALUE_MAX_EV,
                            EDGE_SOFT_START_PP, EDGE_HARD_CAP_PP,
                            EDGE_PENALTY_PER_PP,
                            MAX_CONTRACTS_PER_MATCH, CONFLICT_MIN_GAP)  # noqa: E402

CONFIG_FILE = Path(__file__).resolve().parent / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "football_db_path": "data/football.db",
    "training_db_path": "data/training.db",  # competition → route（杯赛判定用）
    "output_root": "output",
    "site_timezone": "Asia/Shanghai",  # crawler 无时区时间戳的站点时区（非 OS 时区）
    # 规则阈值（stage5 README 草案定稿，2026-08-11 全链路运行后按证据收紧）
    # min_ev 与 Stage 5 eligibility 阈值同源（project_config.DECISION_MIN_EV）
    "min_ev": DECISION_MIN_EV,         # EV 不足 → SKIP
    # EV 极端阈值（与 Stage5/8 同源，project_config.DECISION_EV_EXTREME）：
    # 超过即触发异常检查（quote quality：outlier/孤立/低质平台 → SKIP；
    # 真实高价（cross-book 支持）→ 放行 Candidate），非机械禁止
    "ev_extreme_threshold": DECISION_EV_EXTREME,
    # 冷门背离门槛（与 project_config.COLD_VALUE_MIN_MARGIN_PP 同源）：
    # 1x2 高赔且背离模型最高方向的候选要求模型裕度 ≥ 该值（pp），
    # 不足 → SKIP(divergent_long_shot)。用户策略（2026-08-16）：
    # 减少低信噪比冷门、优先稳定性高的方向一致候选
    "cold_value_min_margin_pp": COLD_VALUE_MIN_MARGIN_PP,
    # 冷门背离 EV 上限（与 project_config.COLD_VALUE_MAX_EV 同源）：
    # 背离冷门 EV 超过该值 → SKIP(cold_ev_cap)——模型幻觉治理
    # （2026-08-16 审计：苏女超 away@50.0 EV+556% 等荒谬回报）
    "cold_value_max_ev": COLD_VALUE_MAX_EV,
    "edge_skip_pp": 10.0,           # 模型-市场背离过大 → SKIP（运行证据：5-20pp 多为模型假信号）
    # 2026-08-17 P0：悬崖消除——edge_skip_pp 保留为 soft start（连续 penalty
    # 起点），hard cap 以上才 fail-safe SKIP；区间内按 EDGE_PENALTY_PER_PP
    # 连续扣分（Stage 8 评分），不再 9.9 高分 / 10.1 突死
    "edge_soft_start_pp": EDGE_SOFT_START_PP,
    "edge_hard_cap_pp": EDGE_HARD_CAP_PP,
    "edge_penalty_per_pp": EDGE_PENALTY_PER_PP,
    # 同场执行合同上限 + conflict resolver 分差阈值（2026-08-17 P0）
    "max_contracts_per_match": MAX_CONTRACTS_PER_MATCH,
    "conflict_min_gap": CONFLICT_MIN_GAP,
    "no_history_edge_pp": 10.0,     # 历史不足队伍 + 背离超此值 → SKIP
    "min_history_games": 10,        # 队伍最少历史场次（<此值视为历史不足）
    "cup_edge_pp": 5.0,             # 杯赛 + 背离超此值 → SKIP（杯赛建模失真，阈值收紧）
    "stale_quote_minutes": 60,      # 报价过旧 → WAIT
    "kickoff_wait_minutes": 60,     # 距开赛过近（首发即将公布）→ WAIT（2026-08-15 从 90 收紧；research COMPLETE 且无 lineup 风险时不触发）
    "quote_tolerance": 0.02,        # 决策时点报价漂移容差（2%）
    "quote_line_tolerance": 0.25,   # 决策时点盘口线变化容差（≥0.25 视为合同变化）
    # Research 门控（2026-08-17 架构重构）：DEPRECATED——联网是信息增强，
    # 不是量化裁决，research 缺失/失败绝不改变 CANDIDATE/WAIT/SKIP。
    # 该键已无消费者（rules.py 门控已删除），仅保留 False 默认以兼容旧
    # 配置读取；下游不得再依赖它做决策。
    "require_research": False,
    # research 情报时效（小时）：超过则视为 STALE → WAIT 要求刷新
    "research_max_age_hours": 24,
    "cup_keywords": ["杯", "冠", "欧"],  # 仅关键词 fallback（route 优先）
}

_ENV_PREFIX = "FOOTBALL_DECISION_"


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
        if isinstance(default, list):
            continue
        env_val = os.getenv(_ENV_PREFIX + key.upper())
        if env_val is not None:
            try:
                cfg[key] = _coerce(env_val, default)
            except ValueError:
                pass

    # 所有项目内部相对路径统一相对 PROJECT_ROOT 解析（不依赖 shell cwd）：
    # training_db_path 遗漏会导致非项目根启动时静默退化到关键词杯赛判断
    for key in ("football_db_path", "training_db_path", "output_root"):
        cfg[key] = (PROJECT_ROOT / cfg[key]).resolve()
    return cfg


def _coerce(raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw
