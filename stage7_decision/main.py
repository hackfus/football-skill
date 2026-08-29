"""
阶段 7：Decision / Risk CLI

用法示例：
    python stage7_decision/main.py --decide                          # 读最近 value/analysis/research
    python stage7_decision/main.py --decide --value <path> --research <path> --analysis <path>
    python stage7_decision/main.py --decide --limit 500              # 只判定前 N 条候选
    python stage7_decision/main.py --decide --min-ev 0.1             # 覆盖阈值
    python stage7_decision/main.py --verify-ledger --ledger <path>   # 哈希链完整性校验
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stage7_decision.config import load_config, CONFIG_FILE  # noqa: E402
from stage7_decision.decide import decide  # noqa: E402
from stage7_decision.ledger import Ledger  # noqa: E402

logger = logging.getLogger(__name__)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段 7：Decision / Risk（CANDIDATE / WAIT / SKIP + Immutable Ledger）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=str(CONFIG_FILE), help="配置文件路径")
    parser.add_argument("--decide", action="store_true",
                        help="执行决策流水线（Stage 7A Quant Decision）")
    parser.add_argument("--rank", action="store_true",
                        help="执行量化评分（Stage 7B Quant Ranking：base_score/"
                             "base_stars，纯量化无 research）")
    parser.add_argument("--verify-ledger", action="store_true", help="校验 ledger 哈希链")
    parser.add_argument("--value", default=None, help="value.jsonl 路径")
    parser.add_argument("--analysis", default=None, help="analysis.jsonl 路径")
    parser.add_argument("--research", default=None, help="research.jsonl 路径")
    parser.add_argument("--tasks", default=None,
                        help="research_tasks.jsonl 路径（predecision whitelist；"
                             "必须与 research 同一 run，防 latest 串 run）")
    parser.add_argument("--decision", default=None, help="decision.jsonl 路径（--rank 用）")
    parser.add_argument("--ledger", default=None, help="ledger.jsonl 路径（--verify-ledger 用）")
    parser.add_argument("--run-id", default=None,
                        help="编排 run_id（2026-08-17 lineage：写入每条决策记录，"
                             "供 Stage 8 render 前跨 artifact 一致性校验）")
    parser.add_argument("--limit", type=int, default=None, help="只判定前 N 条候选")
    parser.add_argument("--min-ev", type=float, default=None, help="EV 阈值覆盖")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    if args.min_ev is not None:
        cfg["min_ev"] = args.min_ev

    if args.verify_ledger:
        if not args.ledger:
            parser.error("--verify-ledger 需要 --ledger <path>")
        ok, broken_at = Ledger(args.ledger).verify()
        print(f"ledger 校验: {'通过 ✓' if ok else f'失败 ✗（断裂于 seq={broken_at}）'}  {args.ledger}")
        return 0 if ok else 1

    if args.decide:
        result = decide(
            cfg,
            value_path=Path(args.value) if args.value else None,
            analysis_path=Path(args.analysis) if args.analysis else None,
            research_path=Path(args.research) if args.research else None,
            tasks_path=Path(args.tasks) if args.tasks else None,
            limit=args.limit,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            run_id=args.run_id,
        )
        s = result["summary"]
        print("\n阶段 7 Decision 完成")
        print("─" * 52)
        print(f"候选总数   : {s['total']}")
        print(f"CANDIDATE  : {s['CANDIDATE']} ({s['candidate_ratio']:.1%})")
        print(f"WAIT       : {s['WAIT']}")
        print(f"SKIP       : {s['SKIP']}")
        print(f"主要原因   : " + ", ".join(f"{k}={v}" for k, v in
              list(s["reasons"].items())[:6]))
        print(f"ledger     : {result['ledger']}（链校验 {'通过 ✓' if s['ledger_verified'] else '失败 ✗'}）")
        return 0

    if args.rank:
        # Stage 7B Quant Ranking：只对 Stage 7A 的 EXECUTABLE 记录评分，
        # 纯量化输入（decision/value/analysis + 配置），不读 research。
        from stage7_decision.ranking import compute_ranking

        if not args.decision:
            parser.error("--rank 需要 --decision <decision.jsonl>")
        dec_path = Path(args.decision)
        rows = [json.loads(l) for l in dec_path.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        ana_index: dict = {}
        if args.analysis:
            ana_index = {str(r.get("match_id")): r for r in
                         [json.loads(l) for l in
                          Path(args.analysis).read_text(encoding="utf-8").splitlines()
                          if l.strip()]}
        val_by_contract: dict = {}
        if args.value:
            for v in [json.loads(l) for l in
                      Path(args.value).read_text(encoding="utf-8").splitlines()
                      if l.strip()]:
                val_by_contract[(str(v.get("match_id")), v.get("market_type"),
                                 v.get("selection"), v.get("line"))] = v

        exec_rows = [r for r in rows if r.get("is_executable") is True]
        ranked = []
        for r in exec_rows:
            v = val_by_contract.get(
                (str(r.get("match_id")), r.get("market_type"),
                 r.get("selection"), r.get("line"))) or {}
            rec = compute_ranking(
                r, ana_index.get(str(r.get("match_id"))), cfg,
                contract_prob=v.get("contract_probability"),
                quote_quality=v.get("quote_quality") or r.get("quote_quality"))
            ranked.append(rec)

        out_dir = Path(args.output_dir) if args.output_dir else \
            cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_ranking"
        out_dir.mkdir(parents=True, exist_ok=True)
        rp = out_dir / "ranking.jsonl"
        with open(rp, "w", encoding="utf-8") as f:
            for rec in ranked:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        from collections import Counter
        stars = Counter(r["base_stars"] for r in ranked)
        print("\n阶段 7B Quant Ranking 完成")
        print("─" * 52)
        print(f"EXECUTABLE 合同: {len(ranked)}")
        print(f"星级分布      : {dict(sorted(stars.items()))}")
        print(f"输出          : {rp}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
