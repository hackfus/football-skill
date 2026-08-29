"""
启动 Preflight — 运行核心资产检查（2026-08-16 第三阶段 E）

核心依赖缺失 → 明确报错（fail fast），不大量 silent fallback：
  必要核心资产（CORE）：缺失 → ok=False（调用方 fail）
  可选增强资产（OPTIONAL）：缺失 → 警告（系统仍可运行，部分能力降级）

用法：python skill/preflight.py            # 输出 JSON 报告 + 退出码
     python skill/preflight.py --json     # 仅输出 JSON
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 必要核心资产（缺失 → fail fast；2026-08-17 升级：语言档案/来源词典/
# 搜索术语/球队别名/书商分级从 OPTIONAL 升 CORE——生产模式缺 locale 不得
# 静默 English、缺 dictionary 不得静默 unknown 后继续高置信下注）
CORE_ASSETS = {
    "data/training.db": "训练库（Stage3/4/6/7 数据源）",
    "data/football.db": "临时库（Stage4/5/7 报价与赛程源）",
    "data/model_registry.db": "模型注册表（champion 身份）",
    "stage3_model/config.json": "Stage3 配置",
    "stage3_model/models/elo_ratings.json": "Elo 模型产物",
    "stage3_model/models/poisson_models.json": "Poisson 模型产物",
    "stage4_engine/config.json": "Stage4 配置",
    "stage5_value/config.json": "Stage5 配置",
    "stage6_research/config.json": "Stage6 配置",
    "stage7_decision/config.json": "Stage7 配置",
    "stage8_render/config.json": "Stage8 配置",
    "project_config.py": "全项目共享常量",
    # 2026-08-17 升 CORE：research/质量治理数据资产
    "data/competition_locales.json": "赛事语言档案（搜索本地化）",
    "data/source_registry.json": "来源白名单（情报来源识别）",
    "data/research_terms.json": "多语言搜索术语（搜索召回）",
    "data/team_aliases.json": "球队多语言别名（搜索名）",
    "stage5_value/bookmaker_tiers.json": "Bookmaker 质量分级（Quote Quality Gate）",
}

# 可选增强资产（缺失 → 警告，能力降级不 fail）
OPTIONAL_ASSETS = {
    "skill/master.py": "总控 Skill（命令行入口）",
}


def run_preflight(root: Path = PROJECT_ROOT) -> dict:
    missing_core = {}
    missing_optional = {}
    present_core = {}
    present_optional = {}
    for rel, desc in CORE_ASSETS.items():
        p = root / rel
        if p.exists():
            present_core[rel] = desc
        else:
            missing_core[rel] = desc
    for rel, desc in OPTIONAL_ASSETS.items():
        p = root / rel
        if p.exists():
            present_optional[rel] = desc
        else:
            missing_optional[rel] = desc
    return {
        "ok": not missing_core,
        "project_root": str(root),
        "missing_core": missing_core,
        "missing_optional": missing_optional,
        "present_core_count": len(present_core),
        "present_optional_count": len(present_optional),
    }


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    only_json = "--json" in args
    report = run_preflight()
    if only_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1
    print("=== 启动 Preflight ===")
    print(f"项目根: {report['project_root']}")
    print(f"核心资产: {report['present_core_count']}/{len(CORE_ASSETS)} 存在")
    if report["missing_core"]:
        print("\n✗ 缺失必要核心资产（fail fast）:")
        for rel, desc in report["missing_core"].items():
            print(f"  - {rel}  （{desc}）")
        print("请先运行离线 Pipeline（skill/master.py --offline）补齐后重试。")
    else:
        print("✓ 全部必要核心资产存在")
    print(f"可选增强资产: {report['present_optional_count']}/{len(OPTIONAL_ASSETS)} 存在")
    if report["missing_optional"]:
        print("  （缺失可选资产，能力降级但可运行）:")
        for rel, desc in report["missing_optional"].items():
            print(f"  - {rel}  （{desc}）")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
