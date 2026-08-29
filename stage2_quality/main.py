"""
阶段 2：质量判断 CLI 入口

用法示例：
    python stage2_quality/main.py                          # 全量检查，输出到 output/<时间戳>/
    python stage2_quality/main.py --limit 20              # 只检查前 20 场
    python stage2_quality/main.py --league-id 628         # 只检查某联赛
    python stage2_quality/main.py --match-id 3055644      # 只检查某场比赛
    python stage2_quality/main.py --db-path data/football.db
    python stage2_quality/main.py --history-index output/<ts>/history_index.json  # 复用索引缓存
"""
import argparse
import json
import logging
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

# 允许从任意工作目录运行：把项目根加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stage2_quality.config import load_config, CONFIG_FILE  # noqa: E402
from stage2_quality.checks import run_all_checks, now_beijing  # noqa: E402
from stage2_quality.verdict import (  # noqa: E402
    aggregate_verdict, build_record, summarize, write_outputs,
    VERDICTS,
)
from stage2_quality.history_index import (  # noqa: E402
    build_history_index, load_history_index, save_history_index,
)

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "football.db"

_MATCH_COLUMNS = (
    "match_id, league_name, sclass_id, home_team, away_team, "
    "match_date, match_time_str, match_year, match_state, is_neutral"
)


def open_db(db_path: str | Path) -> sqlite3.Connection:
    """只读打开临时库（质量判断不写库）。"""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _matches_has_neutral_col(conn: sqlite3.Connection) -> bool:
    """旧库兼容：is_neutral 列由 crawler 迁移，旧 football.db 可能没有。"""
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(matches)").fetchall()]
        return "is_neutral" in cols
    except sqlite3.Error:
        return False


def load_matches(conn: sqlite3.Connection, match_id: Optional[str] = None,
                 league_id: Optional[str] = None, limit: Optional[int] = None) -> list[dict]:
    """读取活动窗口的比赛列表，支持按场/按联赛过滤。"""
    has_neutral = _matches_has_neutral_col(conn)
    columns = _MATCH_COLUMNS if has_neutral else _MATCH_COLUMNS.replace(", is_neutral", "")
    sql = f"SELECT {columns} FROM matches"
    where, params = [], []
    if match_id:
        where.append("match_id = ?")
        params.append(match_id)
    if league_id:
        where.append("sclass_id = ?")
        params.append(league_id)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY match_year, match_date, match_time_str, match_id"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    rows = conn.execute(sql, params).fetchall()
    recs = [dict(r) for r in rows]
    if not has_neutral:
        # 旧库无该列：补默认非中立（与 crawler 迁移后语义一致）
        for r in recs:
            r["is_neutral"] = 0
    return recs


def print_summary(records: list[dict], summary: dict) -> None:
    """控制台输出中文汇总报告。"""
    vc = summary["verdict_counts"]
    total = summary["total_matches"]
    passable = summary["passable_count"]
    print("\n阶段 2 质量判断完成")
    print("─" * 46)
    print(f"比赛总数     : {total}")
    for v in VERDICTS:
        n = vc[v]
        pct = f" ({n / total:.1%})" if total else ""
        print(f"{v:<12}: {n}{pct}")
    print(f"可传入阶段 3 : {passable} ({passable / total:.1%})" if total else "可传入阶段 3 : 0")
    print(f"FAIL 检查项  : " + (", ".join(f"{k}={n}" for k, n in summary["check_fail_counts"].items()) or "无"))
    print("─" * 46)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段 2：对临时库比赛做质量判断，输出 PASS / CONDITIONAL / FAIL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="临时库路径（默认 data/football.db）")
    parser.add_argument("--config", default=str(CONFIG_FILE), help="配置文件路径")
    parser.add_argument("--output-dir", default=None, help="输出目录（默认 output/<时间戳>/）")
    parser.add_argument("--history-index", default=None, help="复用历史索引缓存 JSON（默认全量扫描）")
    parser.add_argument("--limit", type=int, default=None, help="只检查前 N 场")
    parser.add_argument("--match-id", default=None, help="只检查指定比赛")
    parser.add_argument("--league-id", default=None, help="只检查指定联赛（sclass_id）")
    parser.add_argument("--verbose", action="store_true", help="逐场打印判定与风险")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"错误: 数据库不存在 {db_path}（请先运行爬虫 main.py --all）", file=sys.stderr)
        return 1

    # 历史索引：优先复用缓存，否则扫描历史数据库
    history_index = load_history_index(args.history_index)
    if history_index is None:
        history_index = build_history_index(cfg["history_db_root"])
    logger.info("历史索引: %d 个联赛/杯赛", len(history_index))

    conn = open_db(db_path)
    try:
        matches = load_matches(conn, match_id=args.match_id,
                               league_id=args.league_id, limit=args.limit)
        if not matches:
            print("没有可检查的比赛（matches 表为空或过滤条件无结果）", file=sys.stderr)
            return 1

        now = now_beijing()
        records = []
        for match in matches:
            sclass_id = match.get("sclass_id")
            history = history_index.get(str(sclass_id)) if sclass_id else None
            checks = run_all_checks(conn, match, cfg, history, now=now)
            verdict, risks = aggregate_verdict(checks)
            records.append(build_record(match, checks, verdict, risks, history))
    finally:
        conn.close()

    out_dir = Path(args.output_dir) if args.output_dir else \
        cfg["output_root"] / datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = write_outputs(records, out_dir)
    save_history_index(history_index, Path(paths["output_dir"]) / "history_index.json")

    summary = summarize(records)
    print_summary(records, summary)
    print(f"输出文件   : {paths['jsonl']}")
    print(f"             {paths['summary']}")

    if args.verbose:
        print("\n逐场明细：")
        for r in records:
            risk_txt = "；".join(r["risks"][:3]) if r["risks"] else "-"
            print(f"  {r['match_id']} {r['home_team']} vs {r['away_team']}  "
                  f"{r['verdict']:<12} {risk_txt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
