"""
质量判断 — 判定聚合与输出

聚合规则（多级判定，非二元）：
    FAIL        任一 critical 级检查 fail（如欧赔缺失、公司不足、赔率严重过期）
    CONDITIONAL critical 全 ok，但存在 normal 级 fail 或非 info 级 warn
                → 可传入阶段 3，携带风险提示列表
    PASS        全部检查 ok（info 级仅提示，不参与判定）

输出（写入 output/<时间戳>/）：
    quality.jsonl     每场比赛一行 JSON（含全部检查明细 + 判定 + 风险提示）
    summary.json      总体统计（各判定数量、按联赛分布、各检查项 fail 计数）
    history_index.json  历史数据库索引缓存
"""
import json
import logging
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .checks import CheckResult, run_all_checks

logger = logging.getLogger(__name__)

VERDICTS = ("PASS", "CONDITIONAL", "FAIL")

# 传入阶段 3 的判定白名单
PASSABLE_VERDICTS = ("PASS", "CONDITIONAL")


def aggregate_verdict(checks: list[CheckResult]) -> tuple[str, list[str]]:
    """
    聚合检查结果 → (verdict, risk_messages)。

    risk_messages 包含所有非 ok 检查项的中文提示（含 info 级），
    供阶段 3 与人工复核参考；info 级不参与降级。
    """
    risks: list[str] = []
    for c in checks:
        if c.status != "ok":
            risks.append(f"[{c.severity}][{c.name}] {c.detail}")

    critical_fail = [c for c in checks if c.severity == "critical" and c.status == "fail"]
    if critical_fail:
        return "FAIL", risks

    non_info_problem = [
        c for c in checks
        if c.severity != "info" and (c.status == "fail" or c.status == "warn")
    ]
    if non_info_problem:
        return "CONDITIONAL", risks
    return "PASS", risks


def build_record(match: dict, checks: list[CheckResult], verdict: str,
                 risks: list[str], history: Optional[dict]) -> dict:
    """构造一条完整的 jsonl 记录（阶段 3 直接消费的契约）。"""
    return {
        "match_id": str(match["match_id"]),
        "league_name": match.get("league_name"),
        "sclass_id": match.get("sclass_id"),
        "home_team": match.get("home_team"),
        "away_team": match.get("away_team"),
        "match_date": match.get("match_date"),
        "match_time_str": match.get("match_time_str"),
        "match_year": match.get("match_year"),
        "match_state": match.get("match_state"),
        # 中立场标记透传（缺失 → 0：保持默认非中立语义，供模型侧决策）
        "is_neutral": int(match.get("is_neutral") or 0),
        "verdict": verdict,
        "passable": verdict in PASSABLE_VERDICTS,
        "risks": risks,
        "history": history,  # 索引条目或 None（阶段 3 可能需要联赛基线）
        "checks": [c.to_dict() for c in checks],
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def summarize(records: list[dict]) -> dict:
    """总体统计。"""
    verdict_counter = Counter(r["verdict"] for r in records)
    by_league: dict[str, Counter] = {}
    check_fail_counter: Counter[str] = Counter()
    for r in records:
        by_league.setdefault(r["league_name"] or "(未知联赛)", Counter())[r["verdict"]] += 1
        for c in r["checks"]:
            if c["status"] == "fail":
                check_fail_counter[c["check_id"]] += 1

    return {
        "total_matches": len(records),
        "verdict_counts": {v: verdict_counter.get(v, 0) for v in VERDICTS},
        "passable_count": sum(1 for r in records if r["passable"]),
        "by_league": {
            name: {v: counter.get(v, 0) for v in VERDICTS}
            for name, counter in sorted(by_league.items())
        },
        "check_fail_counts": dict(sorted(check_fail_counter.items())),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def write_outputs(records: list[dict], output_dir: str | Path) -> dict:
    """写 quality.jsonl / summary.json，返回 output_dir 路径字典。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    jsonl_path = out / "quality.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = summarize(records)
    summary_path = out / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("输出完成: %s（%d 场比赛）", out, len(records))
    return {"output_dir": str(out), "jsonl": str(jsonl_path), "summary": str(summary_path)}


def load_quality_jsonl(jsonl_path: str | Path) -> list[dict]:
    """读取 quality.jsonl（供阶段 3 消费 / 测试复用）。"""
    records: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def filter_passable(records: list[dict]) -> list[dict]:
    """过滤具备分析资格（PASS / CONDITIONAL）的比赛记录。"""
    return [r for r in records if r["verdict"] in PASSABLE_VERDICTS]
