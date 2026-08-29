"""
阶段 4：核心分析引擎 CLI（Context / Model / Market 三引擎）

用法示例：
    python stage4_engine/main.py --analysis                        # 读最近一次质量结果（passable）
    python stage4_engine/main.py --analysis --quality output/<ts>/quality.jsonl
    python stage4_engine/main.py --analysis --skip-quality         # 跳过质量过滤（调试全部比赛）
    python stage4_engine/main.py --analysis --limit 20             # 只分析前 N 场
    python stage4_engine/main.py --analysis --output-dir output/xxx
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stage4_engine.config import load_config, CONFIG_FILE  # noqa: E402
from stage4_engine.pipeline import run_pipeline  # noqa: E402


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段 4：核心分析引擎（Context / Model / Market 三引擎完全隔离）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=str(CONFIG_FILE), help="配置文件路径")
    parser.add_argument("--analysis", action="store_true", help="运行分析流水线")
    parser.add_argument("--quality", default=None, help="阶段 2 质量结果 jsonl 路径")
    parser.add_argument("--skip-quality", action="store_true",
                        help="跳过质量过滤（直接处理 football.db 全部比赛，调试用）")
    parser.add_argument("--limit", type=int, default=None, help="只分析前 N 场")
    parser.add_argument("--output-dir", default=None, help="输出目录（默认 output/<时间戳>_analysis/）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    if not args.analysis:
        parser.print_help()
        return 0

    cfg = load_config(args.config)
    paths = run_pipeline(cfg, quality_path=args.quality,
                         skip_quality=args.skip_quality,
                         limit=args.limit, output_dir=args.output_dir)
    with open(paths["summary"], encoding="utf-8") as f:
        summary = json.load(f)
    cov = summary.get("coverage", {})
    print("\n阶段 4 分析完成")
    print("─" * 52)
    print(f"场次       : {summary.get('total', 0)}（passable {summary.get('passable', 0)}）")
    if cov:
        print(f"覆盖率     : context_league={cov.get('context_league')}, "
              f"model_p_1x2={cov.get('model_p_1x2')}, "
              f"market_current={cov.get('market_current')}, "
              f"team_ids={cov.get('team_ids')}")
    champ = summary.get("champion")
    if champ and champ.get("model_id"):
        print(f"模型       : champion id={champ['model_id']} "
              f"type={champ.get('model_mode')} w_elo={champ.get('weight_elo')}")
    print(f"输出       : {paths['jsonl']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
