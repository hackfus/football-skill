"""
回填管道 — 解析 agent 结果 → 校验 → 来源级别标注 → research.jsonl

- 按 match_id 与任务清单对齐（任务里的标识字段回填到结果）
- 校验失败/解析失败的行跳过并计数（容错）
- 输出 research.jsonl：每场一条，含 facts（带 source_level/verified）、
  uncertainties、risks、notes、searched_at；**无任何概率字段**
"""
import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

from .schema import validate_result, SchemaError, infer_favorable_to
from .evidence import evaluate_coverage, failure_reason, is_complete
from .team_entity import normalize_name
from .source_policy import judge_source_level
from .tasks import load_tasks

logger = logging.getLogger(__name__)


def _freshness(fact: dict, searched_at: str, cfg: dict) -> str:
    """情报时效三态（诊断/计数用）。"""
    from .evidence import freshness_status
    return freshness_status(fact, searched_at,
                            float(cfg.get("evidence_max_age_hours", 24)))


def _fact_fresh(fact: dict, searched_at: str, cfg: dict) -> bool:
    """evidence 时效：只有 FRESH（published_at 存在且未过期）算 fresh。

    2026-08-16（B2）：published_at 缺失 → UNKNOWN_FRESHNESS → 不算 fresh。
    """
    from .evidence import freshness_status
    return freshness_status(fact, searched_at,
                            float(cfg.get("evidence_max_age_hours", 24))) == "FRESH"


def _align_results(raw_lines: list[dict], tasks_by_id: dict, has_tasks: bool,
                   records: list[dict], summary_counters: dict) -> list[dict]:
    """严格 task/result 对齐（C4，2026-08-16）：

      - tasks_path 提供（正式链路）：未知 match_id 的 result → 拒绝并计数
        （不属于当前 run 的 result 禁止静默 ingest）
      - 重复 match_id：显式 merge policy = 后到者覆盖（last-wins），
        重复次数计入 diagnostic，绝不静默
    返回按原顺序过滤后的 rows（每行含 match_id 与 parse 阶段标记）。
    """
    out = []
    seen: dict[str, int] = {}
    for row in raw_lines:
        match_id = row.get("match_id") or (row.get("data") or {}).get("match_id")
        if not match_id:
            summary_counters["no_match_id"] += 1
            continue
        match_id = str(match_id)
        if has_tasks and match_id not in tasks_by_id:
            logger.warning("结果 match_id=%s 不在当前任务清单（跨 run/未知）→ 拒绝",
                           match_id)
            summary_counters["unknown_task_rejected"] += 1
            continue
        seen[match_id] = seen.get(match_id, 0) + 1
        out.append(row)
    summary_counters["duplicate_match_ids"] = sum(
        1 for v in seen.values() if v > 1)
    return out

# 失败模板标记：agent 未实际搜索时可能批量填入的内容，不得当作正常情报展示
_EMPTY_INTEL_CLAIMS = ("未获取到可靠情报", "未获取到情报", "无法获取信息")

# risk 类型 → coverage 维度映射（关键风险判定用）
_RISK_DIM = {"injury": "injuries", "suspension": "suspensions",
             "lineup": "lineup"}


def _has_key_risks(risks: list[dict], coverage: dict) -> bool:
    """关键风险统一判定（2026-08-16 审计 F14 修复）：
    空 facts / 空模板 / 正常分支共用——明确负面（project_config.is_key_risk
    正负词过滤，含 suspension）且对应 coverage 维度有证据才算；
    无证据的 agent 声称保留在 risks（渲染标"未证实"），不构成关键风险。
    """
    from project_config import is_key_risk
    return any(
        is_key_risk(r.get("type"), r.get("detail"))
        and coverage.get(_RISK_DIM.get(str(r.get("type", "")).lower()))
        in ("FOUND_RELIABLE", "FOUND_LOW_CONFIDENCE", "CONFLICTING")
        for r in risks)


# 2026-08-17 架构重构：联网结果只能是 Annotation。
# 禁止回写量化字段（base_score/base_stars/EV/p_model/decision/
# is_executable/edge_pp）——research 是信息增强，不是量化裁决。
# 从 schema 层阻止：ingest 时显式剥离这些键（quant_decision 与
# research_annotation 两个独立对象）。
QUANT_PROTECTED_FIELDS = ("base_score", "base_stars", "ev", "p_model",
                          "decision", "is_executable", "edge_pp",
                          "score_components", "hard_gates")


def ingest_results(results_path: str | Path, cfg: dict,
                   tasks_path: Optional[str | Path] = None,
                   output_dir: Optional[str | Path] = None) -> dict:
    """
    回填 agent 的结构化结果。

    results_path：agent 输出的结果文件（每行一个 JSON：{match_id, ...情报}）。
    tasks_path：可选，任务清单（用于回填比赛标识）；缺省时从输出里已有字段取。
    """
    results_path = Path(results_path)
    if not results_path.exists():
        raise SystemExit(f"结果文件不存在: {results_path}")

    tasks_by_id = {}
    if tasks_path and Path(tasks_path).exists():
        for t in load_tasks(tasks_path):
            tasks_by_id[str(t["match_id"])] = t

    # 读取 agent 结果：每行 {match_id, 情报 JSON} 或直接是情报 JSON（需 match_id 字段）
    raw_lines = [l for l in results_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    records = []
    n_ok = n_bad = 0
    n_failed = 0
    # C4：严格 task/result 对齐（2026-08-16）
    #   1. 行级容错解析
    #   2. _align_results：tasks_path 提供时未知 match_id → 拒绝；
    #      重复 match_id → 显式 last-wins（计数进 diagnostic）
    counters = {"no_match_id": 0, "unknown_task_rejected": 0,
                "duplicate_match_ids": 0}
    parsed_rows = []
    for line in raw_lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("行 JSON 解析失败，跳过: %.80s", line)
            n_bad += 1
            continue
        if not isinstance(row, dict):
            n_bad += 1
            continue
        parsed_rows.append(row)
    rows = _align_results(parsed_rows, tasks_by_id,
                          bool(tasks_path and Path(tasks_path).exists()),
                          records, counters)
    _record_pos: dict[str, int] = {}   # C4 last-wins：match_id → records 位置

    def _record_append(rec: dict) -> None:
        """显式 merge policy：重复 match_id 后到者覆盖（last-wins，顺序保持）。"""
        mid = str(rec["match_id"])
        if mid in _record_pos:
            records[_record_pos[mid]] = rec
        else:
            _record_pos[mid] = len(records)
            records.append(rec)

    for row in rows:
        # match_id 可能在外层或情报内层（对齐层已保证存在）
        match_id = row.get("match_id") or (row.get("data") or {}).get("match_id")

        try:
            payload = row.get("data") if isinstance(row.get("data"), dict) else row
            parsed = validate_result(payload, cfg)
        except SchemaError as e:
            logger.warning("结果校验失败，跳过: %s", e)
            n_bad += 1
            # 校验失败但能定位比赛 → 记录 FAILED（决策层按 WAIT 处理，
            # 不把"搜索失败"误解释为球队负面因素）
            if match_id:
                n_failed += 1
                _record_append({
                    "match_id": str(match_id),
                    "searched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "status": "FAILED",
                    "facts": [], "uncertainties": [], "risks": [], "notes": "",
                    "has_key_risks": False, "has_intel": False,
                    "error": str(e)[:200],
                    "failure_reason": "SEARCH_PROVIDER_ERROR",
                    "diagnostics": {"failure_reason": "SEARCH_PROVIDER_ERROR"},
                })
            continue
        if not match_id:
            logger.warning("结果缺少 match_id，跳过")
            n_bad += 1
            continue
        match_id = str(match_id)

        # 来源级别（本地判定，2026-08-15 语义拆分）：
        # source_recognized = 域名白名单匹配（attribution，≠ 证据验证）；
        # evidence_verified 当前工具链无法自动验证 → 恒 False；
        # "verified" 保留为 source_recognized 别名（旧消费方兼容），
        # 绝不再被解读为"事实已验证"
        facts = []
        seen_sources: set = set()
        # favorable_to（2026-08-16）：agent 未显式填写时按 claim + 队名
        # 推断利好主队/客队/中性（渲染标识用，不改变证据判定）
        _task_teams = tasks_by_id.get(match_id) or {}
        _fav_home = _task_teams.get("home_team") or ""
        _fav_away = _task_teams.get("away_team") or ""
        for f in parsed["facts"]:
            level, recognized, detail = judge_source_level(f["source"], f["source_type"])
            # evidence 去重：同一 claim+来源 只算一次（同文多 query 命中不重复）
            src_key = normalize_name(f["claim"]) + "|" + normalize_name(f["source"])
            if src_key in seen_sources:
                continue
            seen_sources.add(src_key)
            fav = f.get("favorable_to")
            if fav is None:
                fav = infer_favorable_to(f["claim"], _fav_home, _fav_away)
            facts.append({**f, "source_level": level, "verified": recognized,
                          "favorable_to": fav, **detail})

        # 失败模板识别：全部事实为"未获取到可靠情报"等 → 视为无情报（has_intel=False）
        is_empty_template = bool(facts) and all(
            f["claim"].strip() in _EMPTY_INTEL_CLAIMS for f in facts)
        # 无搜索结果（agent 返回空 facts）→ NO_SEARCH_RESULTS 判定
        if not facts:
            coverage = {d: "NO_EVIDENCE" for d in
                        ("injuries", "suspensions", "lineup", "rotation",
                         "press_conference", "schedule", "motivation")}
            rec = {
                "match_id": match_id,
                "searched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "status": "INSUFFICIENT",
                "facts": [], "uncertainties": parsed["uncertainties"],
                "risks": parsed["risks"], "notes": parsed["notes"],
                # F14 修复：与主分支同款判定（coverage 全 NO_EVIDENCE → False）
                "has_key_risks": _has_key_risks(parsed["risks"], coverage),
                "has_intel": False,
                "failure_reason": "NO_SEARCH_RESULTS",
                "coverage": coverage,
                "diagnostics": {"queries_planned": len((tasks_by_id.get(match_id) or {})
                                                        .get("query_plan") or []),
                                "queries_executed": len((tasks_by_id.get(match_id) or {})
                                                        .get("query_plan") or []),
                                "elapsed_seconds": None,
                                "results_found": 0, "results_after_dedup": 0,
                                "tier1_count": 0, "tier2_count": 0, "tier3_count": 0,
                                "tier4_count": 0, "rejected_count": 0,
                                "stale_reliable_count": 0,
                                "coverage": coverage,
                                "failure_reason": "NO_SEARCH_RESULTS",
                                "coverage_complete": False},
            }
            task0 = tasks_by_id.get(match_id)
            if task0:
                rec["league_name"] = task0.get("league_name")
                rec["home_team"] = task0.get("home_team")
                rec["away_team"] = task0.get("away_team")
                rec["kickoff"] = task0.get("kickoff")
                rec["competition_key"] = ((task0.get("locale") or {})
                                          .get("competition_key"))
            _record_append(rec)
            n_ok += 1
            continue
        # 来源可识别门槛（2026-08-16 tier 化）：至少一条事实来自
        # TIER 1-3（官方/主流媒体/专业媒体）——TIER 4（社媒/聚合/球迷站）
        # 只用于发现线索，不单独构成可用情报（不降低可信度门槛）。
        # 旧 facts（无 tier）回退：official/media 可识别；social 收紧。
        def _attributable(f: dict) -> bool:
            tier = f.get("source_tier")
            if tier is not None:
                return tier in (1, 2, 3)
            return f.get("source_level") in ("official", "media")

        has_attributable = any(
            _attributable(f) for f in facts if
            f["claim"].strip() not in _EMPTY_INTEL_CLAIMS)

        # B4（2026-08-16）：status 必须准确表达情报覆盖程度——
        # 只有 coverage 达标（核心维度可靠 + tier_min 满足）才 COMPLETE；
        # 只有积分榜/H2H 但伤停/首发覆盖不足 → INSUFFICIENT。
        # 注意：INSUFFICIENT ≠ 阻塞下注（Stage 7 require_research=False，
        # 状态准确性与候选策略严格分离）。
        # 2026-08-16 全链路审计（F13 修复）：空模板（"未获取到可靠情报"）
        # 识别后记录 facts 被清空，但 coverage 必须用**同一份过滤后**事实
        # 计算——否则空模板 claim 带 intent+tier 会把 lineup 等维度误判为
        # FOUND_*（Stage 7 lineup_covered 随之误判"阵容已确认"）。
        cov_facts = [] if is_empty_template else facts
        rec = {
            "match_id": match_id,
            "searched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "status": "PENDING",   # 占位，coverage 计算后覆写
            "facts": cov_facts,
            "uncertainties": parsed["uncertainties"],
            "risks": parsed["risks"],
            "notes": parsed["notes"],
            "has_key_risks": any(r["type"] in ("injury", "lineup")
                                 for r in parsed["risks"]),
            "has_intel": not is_empty_template and has_attributable,
        }
        # ── Evidence Coverage 评估与结构化诊断（2026-08-16） ──
        task = tasks_by_id.get(match_id)
        plan = (task or {}).get("query_plan") or []
        # 杯赛判定：从 task 的 locale/联赛名推导（与 query_planner 同源）
        from .query_planner import _is_cup_competition
        task_is_cup = _is_cup_competition(
            ((task or {}).get("locale") or {}).get("competition_key"),
            (task or {}).get("league_name"))
        searched_intents = {q.get("query_intent") for q in plan if q.get("query_intent")}
        coverage = evaluate_coverage(cov_facts, cfg, rec["searched_at"],
                                     searched_intents=searched_intents)
        tier_n = {f"tier{n}_count": sum(
            1 for x in cov_facts if x.get("source_tier") == n) for n in (1, 2, 3)}
        tier_n["tier4_count"] = sum(1 for x in cov_facts if x.get("source_tier") == 4)
        rejected = sum(1 for x in cov_facts if x.get("source_tier") is None)
        # 时效三态互斥（2026-08-16 B2）：
        #   STALE（published_at 存在但过期）/ UNKNOWN_FRESHNESS（无 published_at）
        #   绝不把"今天刚搜"当 fresh
        fresh_states = [_freshness(x, rec["searched_at"], cfg)
                        for x in cov_facts if x.get("source_tier") in (1, 2, 3)]
        stale = sum(1 for s in fresh_states if s == "STALE")
        unknown_fresh = sum(1 for s in fresh_states if s == "UNKNOWN_FRESHNESS")
        complete, complete_detail = is_complete(
            coverage, cfg.get("research_level", "STANDARD"),
            cfg, competition_ctx={"is_cup": task_is_cup}, facts=cov_facts)
        diagnostics = {
            "queries_planned": len(plan),
            "elapsed_seconds": None,   # provider 侧耗时（外部 agent 执行，需回填）
            "queries_executed": len(plan),   # 当前流程为整单执行（provider 可回填）
            "languages_used": sorted({q.get("query_language") for q in plan
                                      if q.get("query_language")}),
            "results_found": len(parsed["facts"]),
            "results_after_dedup": len(facts),
            **tier_n,
            "rejected_count": rejected,
            "stale_reliable_count": stale,
            "unknown_freshness_count": unknown_fresh,
            "coverage": coverage,
            "failure_reason": failure_reason(
                coverage, cfg, cfg.get("research_level", "STANDARD"),
                competition_ctx={"is_cup": task_is_cup},
                diagnostics={"results_after_dedup": len(facts), **tier_n,
                             "stale_reliable_count": stale,
                             "unknown_freshness_count": unknown_fresh,
                             "alias_missing": (task or {}).get("alias_missing", False),
                             "locale_fallback": bool((task or {}).get("locale", {})
                                                     .get("locale_resolution_fallback"))}),
            "coverage_complete": complete,
        }
        rec["coverage"] = coverage
        rec["diagnostics"] = diagnostics
        # 关键风险（2026-08-16 修复，F14 统一判定）：明确负面（伤缺/停赛/
        # 缺席等，见 project_config.is_key_risk）且有对应 coverage 证据才
        # 算"关键风险"。详细情报（首发公布/轮换可能/状态）≠ 关键风险；
        # 无证据的保留在 risks（渲染标"未证实"）。
        rec["has_key_risks"] = _has_key_risks(parsed["risks"], coverage)
        # B4：status 由真实 coverage 决定（COVERAGE_COMPLETE/INSUFFICIENT/
        # FAILED；空模板/无来源 → INSUFFICIENT；有来源但覆盖不足 → INSUFFICIENT）
        if is_empty_template or not has_attributable:
            rec["status"] = "INSUFFICIENT"
        else:
            rec["status"] = "COMPLETE" if complete else "INSUFFICIENT"
        if is_empty_template:
            logger.info("match %s: 识别为无情报（agent 失败模板）", match_id)
        elif not has_attributable:
            logger.info("match %s: 情报来源不可识别，不构成可用情报", match_id)
        # 任务清单回填比赛标识
        task = tasks_by_id.get(match_id)
        if task:
            rec["league_name"] = task.get("league_name")
            rec["home_team"] = task.get("home_team")
            rec["away_team"] = task.get("away_team")
            rec["kickoff"] = task.get("kickoff")
            # dossier：canonical competition key（与 locale 解析一致）
            rec["competition_key"] = ((task.get("locale") or {})
                                      .get("competition_key"))
        _record_append(rec)
        n_ok += 1

    # 输出
    out = Path(output_dir) if output_dir else \
        cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_research"
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "research.jsonl"
    # Annotation 隔离（2026-08-17）：剥离 agent 结果中任何量化字段——
    # 禁止联网结果回写 base_score/base_stars/EV/decision 等
    n_stripped_quant = 0
    for rec in records:
        for key in QUANT_PROTECTED_FIELDS:
            if key in rec:
                del rec[key]
                n_stripped_quant += 1
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + chr(10))
    summary = {
        "total_lines": len(raw_lines),
        "quant_fields_stripped": n_stripped_quant,
        "ingested": n_ok,
        # rejected = 解析失败 + 无 match_id + 未知 task（C4 对齐拒绝）
        "rejected": n_bad + counters["no_match_id"] + counters["unknown_task_rejected"],
        "matches": len(records),
        "tasks_completed": sum(1 for r in records if r["status"] == "COMPLETE"),
        "tasks_insufficient": sum(1 for r in records if r["status"] == "INSUFFICIENT"),
        "tasks_failed": n_failed,
        "with_key_risks": sum(1 for r in records if r["has_key_risks"]),
        "with_intel": sum(1 for r in records if r["has_intel"]),
        "empty_intel": sum(1 for r in records if not r["has_intel"]),
        # C4：严格 task/result 对齐诊断
        "unknown_task_rejected": counters["unknown_task_rejected"],
        "duplicate_match_ids": counters["duplicate_match_ids"],
        "no_match_id": counters["no_match_id"],
        "facts_total": sum(len(r["facts"]) for r in records),
        # 2026-08-15 起用准确指标（facts_verified 保留为 sources_recognized 别名）：
        "claims_total": sum(len(r["facts"]) for r in records),
        "sources_recognized": sum(
            1 for r in records for f in r["facts"] if f.get("source_recognized")),
        "claims_with_evidence": sum(
            1 for r in records for f in r["facts"] if f.get("evidence_verified")),
        "claims_verified": sum(
            1 for r in records for f in r["facts"]
            if f.get("verification") == "ATTRIBUTED"
            and f.get("evidence_verified")),
        "facts_verified": sum(
            1 for r in records for f in r["facts"] if f.get("source_recognized")),
        # ── 生产指标（2026-08-16）：query/语言/early stop/来源/失败分布 ──
        "queries_planned": sum(
            r.get("diagnostics", {}).get("queries_planned", 0) for r in records),
        "queries_executed": sum(
            r.get("diagnostics", {}).get("queries_executed", 0) for r in records),
        "early_stopped_tasks": sum(
            1 for r in records
            if r.get("diagnostics", {}).get("coverage_complete")),
        "sources_tier1": sum(
            r.get("diagnostics", {}).get("tier1_count", 0) for r in records),
        "sources_tier2": sum(
            r.get("diagnostics", {}).get("tier2_count", 0) for r in records),
        "sources_rejected": sum(
            r.get("diagnostics", {}).get("rejected_count", 0) for r in records),
        "failure_reason_distribution": dict(
            Counter(str(r.get("diagnostics", {}).get("failure_reason"))
                    for r in records)),
        "average_queries_per_task": round(
            sum(r.get("diagnostics", {}).get("queries_planned", 0)
                for r in records) / len(records), 2) if records else 0,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    summary_path = out / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("回填完成: %d 场（拒绝 %d 行）→ %s", n_ok, n_bad, out)
    return {"records": records, "summary": summary,
            "jsonl": str(jsonl_path), "summary_path": str(summary_path),
            "output_dir": str(out)}
