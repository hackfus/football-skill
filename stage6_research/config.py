"""
阶段 6 统一配置加载（默认值 ← config.json ← FOOTBALL_RESEARCH_ 环境变量，顶层标量）。
"""
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from project_config import EXCLUDED_LEAGUE_KEYWORDS  # noqa: E402
CONFIG_FILE = Path(__file__).resolve().parent / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "output_root": "output",
    # 训练库（Team Entity / Competition Locale Resolver 的数据源；与 stage3/7 同源）
    "training_db_path": "data/training.db",
    # 每场比赛最多生成的查询项数（防任务膨胀）
    "max_queries_per_match": 8,
    # 风险类型（schema 校验用）
    # 2026-08-16 独立审计发现：facts intent 白名单含 suspension（停赛情报
    # 可进入 coverage.suspensions），但 risks 白名单缺它——agent 报告停赛
    # 风险会整条 FAILED（情报全丢），且 _has_key_risks 的 suspension 映射
    # 成为死代码。补齐白名单使停赛风险与 injury 同等对待。
    "risk_types": ["injury", "suspension", "lineup", "motivation", "weather",
                   "coach", "other"],
    # 来源类型（LLM 填原值，本地再判定 source_level）
    "source_types": ["official", "media", "social", "unknown"],
    # 情报搜索的联赛优先级白名单（2026-08-16 重构：精确匹配，禁止无边界子串）。
    # 条目结构：
    #   {"competition_id": "25", "name": "日职联", "aliases": ["日职", "J1 League"]}
    #     competition_id（= sclass_id）精确匹配优先（跨 stage 稳定权威 ID）；
    #     name / aliases 做规范化精确匹配（不是 substring——避免
    #     "日职" 命中日职乙/日职丙/日职女乙、"西甲" 命中墨西甲）。
    #   纯字符串条目视为 name（精确匹配，旧配置兼容）。
    # 语义：命中 = research priority → 可联网；未命中 = 普通赛事 → 默认不联网。
    # 排除（research_league_exclude）仍是黑名单子串（友谊赛等命名变体多，
    # 刻意宽松；priority 白名单禁止 substring）。
    "research_league_priority": [
        # 洲际顶级赛事
        {"name": "欧冠", "aliases": ["欧冠", "欧洲冠军联赛", "UEFA Champions League"]},
        {"name": "欧罗巴", "aliases": ["欧罗巴", "欧联杯", "Europa League"]},
        {"name": "欧协", "aliases": ["欧协", "欧协联", "Conference League"]},
        {"name": "亚冠", "aliases": ["亚冠", "AFC Champions League"]},
        {"name": "解放者杯", "aliases": ["解放者杯", "Libertadores"]},
        {"name": "南美杯", "aliases": ["南美杯", "Sudamericana"]},
        # 主流联赛（competition_id 精确；名称精确匹配歧义名）
        {"competition_id": "36", "name": "英超", "aliases": ["英超", "Premier League"]},
        {"competition_id": "31", "name": "西甲", "aliases": ["西甲", "La Liga"]},
        {"name": "意甲", "aliases": ["意甲", "Serie A"]},
        {"name": "德甲", "aliases": ["德甲", "Bundesliga"]},
        {"name": "法甲", "aliases": ["法甲", "Ligue 1"]},
        {"name": "荷甲", "aliases": ["荷甲", "Eredivisie"]},
        {"name": "比甲", "aliases": ["比甲", "Pro League"]},
        {"name": "葡超", "aliases": ["葡超", "Primeira Liga"]},
        {"name": "土超", "aliases": ["土超", "Süper Lig"]},
        {"name": "苏超", "aliases": ["苏超", "Scottish Premiership"]},
        {"competition_id": "25", "name": "日职联", "aliases": ["日职", "日职联", "J1 League", "Jリーグ"]},
        {"competition_id": "15", "name": "韩K联", "aliases": ["韩K", "韩K联", "K联赛", "K League 1", "K리그"]},
        {"competition_id": "60", "name": "中超", "aliases": ["中超", "Chinese Super League"]},
        {"name": "澳超", "aliases": ["澳超", "A-League"]},
        {"competition_id": "4", "name": "巴西甲", "aliases": ["巴西甲", "Brasileirão", "Serie A Brasil"]},
        {"name": "阿甲", "aliases": ["阿甲", "Primera División Argentina"]},
        {"competition_id": "21", "name": "美职业", "aliases": ["美职业", "美职联", "MLS"]},
        {"name": "沙特联", "aliases": ["沙特联", "Saudi Pro League"]},
        {"competition_id": "37", "name": "英冠", "aliases": ["英冠", "Championship"]},
        # 主要国内杯赛 + 重大决赛
        {"name": "意杯", "aliases": ["意杯", "意大利杯", "Coppa Italia"]},
        {"name": "国王杯", "aliases": ["国王杯", "Copa del Rey"]},
        {"name": "足总杯", "aliases": ["足总杯", "FA Cup"]},
        {"name": "德国杯", "aliases": ["德国杯", "DFB Pokal"]},
        {"name": "法国杯", "aliases": ["法国杯", "Coupe de France"]},
        {"name": "联赛杯", "aliases": ["联赛杯", "EFL Cup", "League Cup"]},
        {"name": "苏联杯", "aliases": ["苏联杯", "Scottish League Cup"]},
        {"name": "决赛", "aliases": ["决赛", "Final"]},
    ],
    # 明确不联网搜索的赛事（黑名单，子串刻意宽松）：友谊赛等低价值/不稳定赛事。
    # 2026-08-16 单一来源：与决策层黑名单同源（project_config.
    # EXCLUDED_LEAGUE_KEYWORDS）——联网与下注决策使用同一排除集，禁止漂移。
    "research_league_exclude": list(EXCLUDED_LEAGUE_KEYWORDS),
    # Research 联网范围（2026-08-17 架构重构）：DEPRECATED——任务选择已改为
    # 星级驱动（select_research_targets：★★★ 必联 / ★★+priority / 其余不联），
    # research_scope 不再被消费。保留键仅为旧配置兼容，下游不得依赖。
    "research_scope": "priority_only",
    # 球队多语言别名静态配置（Team Entity Resolver 来源 B；可扩展不硬编码）
    "team_aliases_path": "data/team_aliases.json",
    # 赛事语言档案（Competition Locale Resolver：country/region/languages/market）
    "competition_locales_path": "data/competition_locales.json",
    # 多语言搜索术语词典（Query Planner；人工可维护，禁止 LLM 临时翻译）
    "research_terms_path": "data/research_terms.json",
    # 单任务搜索预算级别：LIGHT 2-4 / STANDARD 4-8 / DEEP 8-15
    "research_level": "STANDARD",
    # 普通联赛（未识别 locale/canonical key，如低级别联赛）的预算级别——
    # 搜索资源聚焦重点赛事：普通联赛默认 LIGHT（4 query），priority 联赛用 research_level
    "research_level_normal": "LIGHT",
    # 单轮任务上限（0=不限；priority 联赛排序在前，截断时先保留重点）
    "research_max_tasks": 0,
    # 2026-08-17 架构重构：DEPRECATED——普通联赛是否联网由星级决定
    # （★★★ 必联 / ★★ 非 priority 不联），本键不再被消费。
    "research_skip_normal_leagues": True,
    # Evidence Coverage（2026-08-16）：COMPLETE 判定与诊断
    "evidence_max_age_hours": 24,       # evidence 时效（published_at/searched_at）
    "coverage_requirements": {
        "LIGHT":    {"core_required": 1, "tier_min": 2},
        "STANDARD": {"core_required": 2, "tier_min": 2},
        "DEEP":     {"core_required": 3, "tier_min": 1},
    },
    # 核心维度：普通联赛 / 杯赛（淘汰赛/杯赛增加 rotation）
    "coverage_core_league": ["injuries", "suspensions"],
    "coverage_core_cup":    ["injuries", "suspensions", "rotation"],
}

_ENV_PREFIX = "FOOTBALL_RESEARCH_"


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
    cfg["training_db_path"] = (PROJECT_ROOT / cfg["training_db_path"]).resolve()
    return cfg


def _coerce(raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw
