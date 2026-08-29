"""
阶段 6：Web Research CLI

用法示例：
    python stage6_research/main.py --tasks                          # 生成搜索任务（最近 analysis）
    python stage6_research/main.py --tasks --analysis <path> --limit 20
    python stage6_research/main.py --ingest --input <agent结果.jsonl>    # 回填（自动找最新任务）
    python stage6_research/main.py --ingest --input <path> --tasks-input <任务清单> --output-dir <dir>

参数语义（--tasks 与 --tasks-input 严格分离）：
    --tasks            boolean：生成搜索任务清单
    --tasks-input      path：指定已有 research_tasks.jsonl（--ingest 回填时用）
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

from stage6_research.config import load_config, CONFIG_FILE  # noqa: E402
from stage6_research.tasks import (select_research_targets, generate_tasks,  # noqa: E402
                                   save_tasks, load_tasks)
from stage6_research.team_entity import EntityResolver  # noqa: E402
from stage6_research.competition_locale import CompetitionLocaleResolver  # noqa: E402
from stage6_research.ingest import ingest_results  # noqa: E402

logger = logging.getLogger(__name__)


def _load_analysis_records(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records




def _latest_value(cfg: dict) -> Path:
    candidates = sorted(cfg["output_root"].glob("*_value/value.jsonl"), reverse=True)
    if not candidates:
        raise SystemExit("未找到 value 结果（output/*_value/value.jsonl），"
                         "请先运行阶段 5 或显式传 --value")
    return candidates[0]


def _load_competition_routes(cfg: dict) -> dict[str, str]:
    """training.db 的 competition_id → route（与 Stage 7 杯赛判定同口径）。"""
    import sqlite3
    tr = cfg.get("training_db_path")
    if not tr or not Path(tr).exists():
        return {}
    conn = sqlite3.connect(str(tr))
    try:
        rows = conn.execute(
            "SELECT DISTINCT competition_id, route FROM matches_train").fetchall()
        return {str(r[0]): r[1] for r in rows}
    finally:
        conn.close()


def _latest_analysis(cfg: dict) -> Path:
    candidates = sorted(cfg["output_root"].glob("*_analysis/analysis.jsonl"), reverse=True)
    if not candidates:
        raise SystemExit("未找到 analysis 结果，请先运行阶段 4 或显式传 --analysis")
    return candidates[0]


def _latest_tasks(cfg: dict) -> Path:
    candidates = sorted(cfg["output_root"].glob("*_research/research_tasks.jsonl"),
                        reverse=True)
    if not candidates:
        raise SystemExit("未找到任务清单（output/*_research/research_tasks.jsonl），"
                         "请先运行 --tasks 或显式传 --tasks-input")
    return candidates[0]


def _build_parser() -> argparse.ArgumentParser:
    """CLI 参数定义（--tasks 生成 boolean 与 --tasks-input 路径参数严格分离）。"""
    parser = argparse.ArgumentParser(
        description="阶段 6：Web Research（搜索任务生成 + 结构化回填）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=str(CONFIG_FILE), help="配置文件路径")
    parser.add_argument("--tasks", action="store_true", help="生成搜索任务清单")
    parser.add_argument("--tasks-input", default=None,
                        help="指定已有任务清单文件（--ingest 回填时用，精确路径防串 run）")
    parser.add_argument("--ingest", action="store_true", help="回填 agent 结果")
    parser.add_argument("--analysis", default=None, help="阶段 4 analysis.jsonl 路径")
    parser.add_argument("--value", default=None,
                        help="阶段 5 value.jsonl 路径（deprecated：tasks 输入已改为 "
                             "--ranking，2026-08-17 架构重构）")
    parser.add_argument("--ranking", default=None,
                        help="阶段 7B ranking.jsonl 路径（tasks 输入——联网任务"
                             "只能读取已完成 base_stars）")
    parser.add_argument("--decision", default=None,
                        help="阶段 7A decision.jsonl 路径（SKIP/WAIT 判定）")
    parser.add_argument("--run-id", default=None,
                        help="编排 run_id（2026-08-18：输出目录与 run_id 对齐，"
                             "manifest run_id 一致）")
    parser.add_argument("--input", default=None, help="agent 结果文件路径（--ingest 用）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 场")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)

    if args.tasks:
        # Predecision whitelist：Research 只调查经过 Value + static eligibility
        # 后仍可能成为最终 CANDIDATE 的比赛（不再对全部 Quality PASS 联网）
        analysis_path = Path(args.analysis) if args.analysis else _latest_analysis(cfg)
        analysis_records = _load_analysis_records(analysis_path)
        if args.limit:
            # C3（2026-08-16）：limit 基于 match_id 对齐——analysis 一场一条、
            # value 一场可能多 contract；截断后 analysis/value 围绕同一批
            # match_id，绝不 analysis[:N] 与 value[:N] 各自截断错位
            analysis_records = analysis_records[:args.limit]
            limit_mids = {str(r["match_id"]) for r in analysis_records}
        else:
            limit_mids = None
        analysis_index = {str(r["match_id"]): r for r in analysis_records}
        # 2026-08-17 架构重构：Research Target Selection 在 Quant Ranking 之后，
        # 输入 = ranking.jsonl（已完成 base_stars）+ analysis + decision——
        # 联网任务只能读取已完成星级（不再消费 value/候选）。
        if not args.ranking:
            parser.error("--tasks 需要 --ranking <ranking.jsonl>（Stage 7B 产物）")
        ranking_records = _load_analysis_records(Path(args.ranking))
        if limit_mids is not None:
            ranking_records = [r for r in ranking_records
                               if str(r.get("match_id")) in limit_mids]
        decision_index = {}
        if args.decision:
            decision_index = {str(r.get("match_id")): r for r in
                              _load_analysis_records(Path(args.decision))}
        comp_routes = _load_competition_routes(cfg)
        matches, wstats = select_research_targets(
            ranking_records, analysis_index, cfg,
            comp_routes=comp_routes)
        # Team Entity Resolver：训练库结构化名 + 静态多语言 alias，
        # 生成当地语言/英文/中文/简称搜索名（提升召回率）
        import sqlite3 as _sqlite3
        resolver = None
        try:
            tr_conn = _sqlite3.connect(str(cfg["training_db_path"]))
            tr_conn.row_factory = _sqlite3.Row
            resolver = EntityResolver(
                tr_conn,
                aliases_path=PROJECT_ROOT / cfg.get("team_aliases_path", "data/team_aliases.json"))
            tr_conn.close()
        except Exception as e:  # noqa: BLE001 — resolver 缺失降级 raw 名
            logger.warning("Team Entity Resolver 构建失败（%s），搜索名降级为 raw", e)
        locale_resolver = None
        try:
            tr_conn2 = _sqlite3.connect(str(cfg["training_db_path"]))
            tr_conn2.row_factory = _sqlite3.Row
            locale_resolver = CompetitionLocaleResolver(
                PROJECT_ROOT / cfg.get("competition_locales_path", "data/competition_locales.json"),
                tr_conn=tr_conn2)
            tr_conn2.close()
        except Exception as e:  # noqa: BLE001 — 降级 league_name 匹配
            logger.warning("Competition Locale Resolver 构建失败（%s），降级 league_name 匹配", e)
            locale_resolver = CompetitionLocaleResolver(
                PROJECT_ROOT / cfg.get("competition_locales_path", "data/competition_locales.json"))
        cap = int(cfg.get("research_max_tasks", 0) or 0)
        tasks = generate_tasks(matches, cfg,
                               limit=args.limit or (cap if cap > 0 else None),
                               resolver=resolver,
                               locale_resolver=locale_resolver)
        if args.output_dir:
            out = Path(args.output_dir)
        elif args.run_id:
            out = cfg["output_root"] / f"{args.run_id}_research"
        else:
            out = cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_research"
        paths = save_tasks(tasks, out / "research_tasks.jsonl")
        # whitelist 统计（搜索任务量缩减可观测）
        wstats_path = out / "research_whitelist.json"
        with open(wstats_path, "w", encoding="utf-8") as f:
            json.dump({**wstats, "ranking_source": str(args.ranking),
                       "analysis_source": str(analysis_path),
                       "tasks_created": len(tasks)},
                      f, ensure_ascii=False, indent=2)
        # 2026-08-18：统计键更新为星级驱动口径
        print(f"research targets: eligible={wstats['eligible_matches']} "
              f"three_star={wstats['three_star_matches']} "
              f"priority_two_star={wstats['priority_two_star_matches']} "
              f"required={wstats['research_required_matches']} "
              f"skipped={wstats['tasks_skipped']}")
        print(f"搜索任务已生成: {paths['count']} 场 → {paths['path']}")
        return 0

    if args.ingest:
        if not args.input:
            parser.error("--ingest 需要 --input <结果文件>")
        # 自动找最新任务清单（用于回填比赛标识）
        auto_tasks = None
        try:
            auto_tasks = _latest_tasks(cfg)
        except SystemExit:
            pass
        result = ingest_results(
            args.input, cfg,
            tasks_path=args.tasks_input or auto_tasks,
            output_dir=args.output_dir)
        s = result["summary"]
        print("\n阶段 6 回填完成")
        print("─" * 52)
        print(f"总行数      : {s['total_lines']}（回填 {s['ingested']}，拒绝 {s['rejected']}）")
        print(f"场次        : {s['matches']}（含关键风险 {s['with_key_risks']}）")
        print(f"事实        : {s['facts_total']} 条（本地验证通过 {s['facts_verified']}）")
        print(f"输出        : {result['jsonl']}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
