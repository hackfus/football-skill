"""
阶段 5：Value Engine CLI

用法示例：
    python stage5_value/main.py --value                        # 读最近一次 analysis.jsonl
    python stage5_value/main.py --value --analysis output/<ts>_analysis/analysis.jsonl
    python stage5_value/main.py --value --min-ev 0.02          # 只输出 EV > 2% 的候选
    python stage5_value/main.py --value --limit 20             # 只评估前 N 场
    python stage5_value/main.py --value --output-dir output/xxx
"""
import argparse
import json
import logging
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stage5_value.config import load_config, CONFIG_FILE  # noqa: E402
from stage5_value.value_engine import ValueEngine  # noqa: E402

logger = logging.getLogger(__name__)


def load_analysis_records(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _latest_analysis(cfg: dict) -> Path:
    candidates = sorted(cfg["output_root"].glob("*_analysis/analysis.jsonl"),
                        reverse=True)
    if not candidates:
        raise SystemExit("未找到 analysis 结果（output/*_analysis/analysis.jsonl），"
                         "请先运行阶段 4 或显式传 --analysis")
    return candidates[0]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段 5：Value Engine（P_model vs 真实 quote → EV）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=str(CONFIG_FILE), help="配置文件路径")
    parser.add_argument("--value", action="store_true", help="运行价值评估")
    parser.add_argument("--analysis", default=None, help="阶段 4 analysis.jsonl 路径")
    parser.add_argument("--min-ev", type=float, default=None, help="EV 输出阈值（覆盖配置）")
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 场")
    parser.add_argument("--output-dir", default=None, help="输出目录（默认 output/<时间戳>_value/）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    if not args.value:
        parser.print_help()
        return 0

    cfg = load_config(args.config)
    if args.min_ev is not None:
        cfg["min_ev"] = args.min_ev

    analysis_path = Path(args.analysis) if args.analysis else _latest_analysis(cfg)
    records = load_analysis_records(analysis_path)
    if args.limit:
        records = records[:args.limit]
    logger.info("分析记录: %d 场（%s）", len(records), analysis_path)

    fb_path = cfg["football_db_path"]
    if not Path(fb_path).exists():
        raise SystemExit(f"临时库不存在 {fb_path}（请先运行爬虫）")
    conn = sqlite3.connect(str(fb_path))
    conn.row_factory = sqlite3.Row
    try:
        engine = ValueEngine(conn, cfg)
        result = engine.run(records)
    finally:
        conn.close()

    out = Path(args.output_dir) if args.output_dir else \
        cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_value"
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "value.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for c in result["candidates"]:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    summary_path = out / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, ensure_ascii=False, indent=2)

    s = result["summary"]
    print("\n阶段 5 Value Engine 完成")
    print("─" * 52)
    print(f"评估场次     : {s['total_matches']}（有候选 {s['matches_with_candidates']}）")
    print(f"候选总数     : {s['total_candidates']}")
    print(f"按市场类型   : {s['by_market_type']}")
    print(f"EV 分布      : >5% {s['ev_buckets']['ev_gt_0.05']}, "
          f">2% {s['ev_buckets']['ev_gt_0.02']}, >0 {s['ev_buckets']['ev_gt_0']}")
    print(f"输出         : {jsonl_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
