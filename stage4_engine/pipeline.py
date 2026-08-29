"""
Pipeline — 阶段 4 编排：quality.jsonl → 队伍 ID 映射 → 三引擎 → analysis.jsonl

三引擎完全隔离（模块间不互相 import），本模块负责：
1. 读阶段 2 质量结果（过滤 passable）或 --skip-quality 直接读 football.db
2. 队伍 ID 映射：analysis 表（titan007 球队 ID）优先 → TeamResolver 名称
   scoped 解析兜底（多候选 → ambiguous，宁降级 unknown 不 first-win）
3. 逐场运行 Context / Model / Market 引擎，聚合记录
4. 输出 analysis.jsonl + summary.json（阶段 5 消费；含 champion 审计元数据）
"""
import json
import logging
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

from .context_engine import ContextEngine
from .model_engine import ModelEngine
from .market_engine import MarketEngine
from .team_resolver import TeamResolver

logger = logging.getLogger(__name__)


def _kickoff_str(match: dict) -> Optional[str]:
    """match_year + match_date(M-D) + match_time_str(HH:MM) → 'YYYY-MM-DD HH:MM'。"""
    year, date, t = match.get("match_year"), match.get("match_date"), match.get("match_time_str")
    if not (year and date and t):
        return None
    try:
        month, day = (int(x) for x in str(date).split("-"))
        return f"{int(year)}-{month:02d}-{day:02d} {t}"
    except ValueError:
        return None


def load_quality_records(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def resolve_team_ids(fb_conn: sqlite3.Connection, resolver: "TeamResolver",
                     match: dict) -> tuple[Optional[str], Optional[str], str,
                                           str, str]:
    """返回 (home_id, away_id, source, home_status, away_status)。

    analysis 表 ID 优先（来源可信）；缺失时走名称解析（scoped，禁止 first-win）。
    status：analysis / exact / scoped / ambiguous / unresolved。
    ambiguous 与 unresolved → team_id None（宁降级 unknown，不把 A 队历史套 B 队）。
    """
    row = fb_conn.execute(
        "SELECT home_team_id, away_team_id FROM analysis WHERE match_id = ?",
        (str(match["match_id"]),),
    ).fetchone()
    if row:
        h, a = row["home_team_id"], row["away_team_id"]
        if h and a and str(h) not in ("", "0") and str(a) not in ("", "0"):
            return str(h), str(a), "analysis", "analysis", "analysis"
    competition_id = str(match.get("sclass_id") or match.get("competition_id") or "")
    country = resolver.competition_country(competition_id) if competition_id else None
    h_id, h_status = resolver.resolve(match.get("home_team") or "",
                                      competition_id, country)
    a_id, a_status = resolver.resolve(match.get("away_team") or "",
                                      competition_id, country)
    if h_id or a_id:
        return h_id, a_id, "name", h_status, a_status
    return None, None, "none", h_status, a_status


def run_pipeline(cfg: dict, quality_path: Optional[str | Path] = None,
                 skip_quality: bool = False, limit: Optional[int] = None,
                 output_dir: Optional[str | Path] = None) -> dict:
    """执行分析流水线，返回输出路径字典。"""
    fb_path = cfg["football_db_path"]
    tr_path = cfg["training_db_path"]
    if not Path(fb_path).exists():
        raise SystemExit(f"临时库不存在 {fb_path}（请先运行爬虫 main.py --all）")
    if not Path(tr_path).exists():
        raise SystemExit(f"训练库不存在 {tr_path}（请先运行阶段 3 --prep）")

    # ── 输入比赛列表 ─────────────────────────────────────
    if skip_quality:
        matches = _load_matches_from_db(cfg, limit)
        quality_by_id: dict[str, dict] = {}
        logger.info("--skip-quality：直接处理 football.db 全部比赛（%d 场）", len(matches))
    else:
        if quality_path is None:
            quality_path = _latest_quality_jsonl(cfg)
        records = load_quality_records(quality_path)
        matches = [r for r in records if r.get("passable")]
        quality_by_id = {r["match_id"]: r for r in records}
        logger.info("质量结果 %s: %d 场可分析（passable）", quality_path, len(matches))
        if limit:
            matches = matches[:limit]

    if not matches:
        logger.warning("没有可分析的比赛（passable 为 0），输出空结果")
        return _write_outputs(cfg, [], output_dir, champion_info={}, model_source=None)

    fb_conn = sqlite3.connect(str(fb_path))
    fb_conn.row_factory = sqlite3.Row
    tr_conn = sqlite3.connect(str(tr_path))
    tr_conn.row_factory = sqlite3.Row
    try:
        resolver = TeamResolver(tr_conn)
        ctx_engine = ContextEngine(tr_conn, cfg)
        model_engine, champion = ModelEngine.load_defaults(cfg)
        mkt_engine = MarketEngine(fb_conn, cfg)

        # ── 赛事验证 gate 数据（2026-08-17 P0）──
        # 从最新 validation.json 读逐赛事验证状态；训练库赛事集合用于
        # OUT_OF_DOMAIN 判定（不在训练库 → OOD）。单一事实来源：与
        # champion 同一验证路径（stage3 validate）。
        comp_status = _load_competition_validation(cfg)
        trained_comps = _load_trained_competitions(tr_conn)

        def _comp_validation_status(cid: str) -> tuple[str, int]:
            """返回 (status, sample_n)：
            validation 产物有 → 其 status；无 → 训练库有则 INSUFFICIENT_SAMPLE
            （已训练未验证），否则 OUT_OF_DOMAIN。"""
            info = comp_status.get(str(cid))
            if info is not None:
                return info["status"], info.get("n", 0)
            if str(cid) in trained_comps:
                return "INSUFFICIENT_SAMPLE", 0
            return "OUT_OF_DOMAIN", 0

        records_out = []
        n_missing_neutral = 0   # 2026-08-16 日志降噪：缺失 is_neutral 逐场 debug，汇总一条 warning
        n_prob_sanity_fail = 0  # 2026-08-17 Release Gate：概率 sanity 失败场次
        for m in matches:
            home_id, away_id, id_source, h_status, a_status = \
                resolve_team_ids(fb_conn, resolver, m)
            kickoff = _kickoff_str(m)
            # neutral venue 数据链（2026-08-15）：matches → quality → pipeline → model_engine。
            # 在线赛程源无中立场标记 → 默认 0（保持现有 home advantage 语义）；
            # 缺失时给出可观测 warning，绝不静默假设
            if "is_neutral" not in m:
                n_missing_neutral += 1
                logger.debug("match %s 缺少 is_neutral 字段（数据源未提供中立场标记），"
                             "按默认非中立处理", m.get("match_id"))
            is_neutral = int(m.get("is_neutral") or 0)
            engine_match = {
                "competition_id": str(m.get("sclass_id") or m.get("competition_id") or ""),
                "home_team_id": home_id,
                "away_team_id": away_id,
                # 开赛时间缺失时传空串：context 的 time < '' 自然无历史 → 基线 None，
                # 绝不使用未来哨兵时间（会泄漏"该场之后"的训练数据）
                "time": kickoff or "",
                "is_neutral": is_neutral,
            }
            rec = {
                "match_id": str(m["match_id"]),
                "league_name": m.get("league_name"),
                "sclass_id": m.get("sclass_id"),
                "home_team": m.get("home_team"),
                "away_team": m.get("away_team"),
                "kickoff": kickoff,
                "match_state": m.get("match_state"),
                "quality": {"verdict": m.get("verdict"),
                            "passable": m.get("passable"),
                            "risks": m.get("risks", [])} if not skip_quality else None,
                "team_ids": {"home": home_id, "away": away_id, "source": id_source,
                             "resolution": {"home": h_status, "away": a_status}},
                "context": ctx_engine.run(engine_match),
                "model": model_engine.run(engine_match["competition_id"],
                                          home_id, away_id,
                                          is_neutral=bool(is_neutral)),
                "market": mkt_engine.run(str(m["match_id"])),
                # 2026-08-17 P0：赛事验证状态（Stage 7/8 gate 消费）——
                # VALIDATED/WEAK_VALIDATION/INSUFFICIENT_SAMPLE/OUT_OF_DOMAIN
                "competition_validation_status": _comp_validation_status(
                    str(m.get("sclass_id") or m.get("competition_id") or ""))[0],
                "competition_validation_n": _comp_validation_status(
                    str(m.get("sclass_id") or m.get("competition_id") or ""))[1],
            }
            # 2026-08-17 Release Gate：模型概率 sanity check（fail-closed）——
            # p_1x2 / score_matrix 必须归一（|sum-1| ≤ 1e-4）且有限；
            # 非法概率（NaN/inf/非归一）→ 跳过该场，绝不带病进决策链
            # （结算的 lose 互补会"静默归一化"，不能依赖它兜底）。
            if not _probability_sane(rec["model"]):
                n_prob_sanity_fail += 1
                logger.warning(
                    "match %s 模型概率 sanity 失败（p_1x2/matrix 非归一或非有限）"
                    "——跳过（fail-closed）", str(m["match_id"]))
                continue
            records_out.append(rec)

        summary = _summarize(records_out, matches, skip_quality)
        if n_missing_neutral:
            logger.warning("%d 场缺少 is_neutral 字段（数据源未提供中立场标记），"
                           "按默认非中立处理", n_missing_neutral)
        if n_prob_sanity_fail:
            logger.warning("%d 场模型概率 sanity 失败被跳过（fail-closed）",
                           n_prob_sanity_fail)
        return _write_outputs(cfg, records_out, output_dir,
                              champion_info=champion,
                              model_source=summary["sources"]["model"])
    finally:
        fb_conn.close()
        tr_conn.close()


def _load_matches_from_db(cfg: dict, limit: Optional[int]) -> list[dict]:
    """--skip-quality：直接读 football.db 比赛列表。"""
    fb_path = cfg["football_db_path"]
    conn = sqlite3.connect(str(fb_path))
    conn.row_factory = sqlite3.Row
    try:
        sql = ("SELECT match_id, league_name, sclass_id, home_team, away_team, "
               "match_date, match_time_str, match_year, match_state FROM matches")
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [dict(r) for r in conn.execute(sql).fetchall()]
    finally:
        conn.close()


def _latest_quality_jsonl(cfg: dict) -> Path:
    candidates = sorted(cfg["output_root"].glob("*_*/quality.jsonl"), reverse=True)
    if not candidates:
        raise SystemExit("未找到质量结果（output/*/quality.jsonl），请先运行阶段 2 或显式传 --quality")
    return candidates[0]


def _summarize(records: list[dict], matches: list[dict], skip_quality: bool) -> dict:
    def ok(rec: dict, group: str, subgroup: str) -> bool:
        """子组可用 = 存在且未标 unavailable。"""
        sub = rec.get(group, {}).get(subgroup)
        return sub is not None and not sub.get("unavailable", False)

    model_ok = sum(1 for r in records if r["model"].get("p_1x2") is not None)
    market_ok = sum(1 for r in records if ok(r, "market", "current_market"))
    context_ok = sum(1 for r in records if r["context"].get("league") is not None)
    id_ok = sum(1 for r in records if r["team_ids"]["source"] != "none")
    n = len(records)
    return {
        "total": n,
        "passable": sum(1 for r in records if (r.get("quality") or {}).get("passable")),
        "coverage": {
            "context_league": round(context_ok / n, 4) if n else None,
            "model_p_1x2": round(model_ok / n, 4) if n else None,
            "market_current": round(market_ok / n, 4) if n else None,
            "team_ids": round(id_ok / n, 4) if n else None,
        },
        "by_league": dict(Counter(r["league_name"] or "(未知)" for r in records)),
        "sources": {"model": Counter(r["model"]["sources"]["model"] for r in records),
                    "team_id_source": Counter(r["team_ids"]["source"] for r in records)},
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _write_outputs(cfg: dict, records: list[dict], output_dir: Optional[str | Path],
                   champion_info: dict, model_source) -> dict:
    out = Path(output_dir) if output_dir else \
        cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_analysis"
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "analysis.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = _summarize(records, records, skip_quality=False)
    # champion 审计元数据（2026-08-16）：model_mode/champion_id/weight_elo/
    # champion_version——mixed 权重的真实来源可追溯，杜绝 silent fallback
    summary["champion"] = {
        "model_mode": champion_info.get("model_mode"),
        "model_id": champion_info.get("champion_id"),
        "weight_elo": champion_info.get("weight_elo"),
        "champion_version": champion_info.get("champion_version"),
        "champion_trained_until": champion_info.get("champion_trained_until"),
        "champion_validation_passed": champion_info.get("champion_validation_passed"),
        "elo_sha256": champion_info.get("elo_sha256"),
        "poisson_sha256": champion_info.get("poisson_sha256"),
        "poisson_form_estimator": champion_info.get("poisson_form_estimator"),
    }
    summary_path = out / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("分析输出: %s（%d 场）", out, len(records))
    return {"output_dir": str(out), "jsonl": str(jsonl_path), "summary": str(summary_path)}


def _load_competition_validation(cfg: dict) -> dict:
    """读最新 validation.json 的 by_competition（2026-08-17 P0 gate）。

    返回 {competition_id: {"status": ..., "n": ..., ...}}；无产物 → {}。
    单一事实来源：stage3 validate（与 champion 同验证路径）。
    """
    out_root = Path(cfg.get("output_root", "output"))
    vfiles = sorted(out_root.glob("*validation*/validation.json"), reverse=True)
    if not vfiles:
        logger.info("未找到 validation.json——全部赛事按训练库覆盖判定")
        return {}
    try:
        vd = json.loads(vfiles[0].read_text(encoding="utf-8"))
        bc = vd.get("by_competition") or {}
        return {str(cid): info for cid, info in bc.items()
                if isinstance(info, dict) and info.get("status")}
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("validation.json 解析失败（%s）——按训练库覆盖判定", e)
        return {}


def _load_trained_competitions(tr_conn) -> set[str]:
    """训练库已覆盖的 competition_id 集合（OUT_OF_DOMAIN 判定用）。"""
    try:
        rows = tr_conn.execute(
            "SELECT DISTINCT competition_id FROM matches_train").fetchall()
        return {str(r[0]) for r in rows}
    except (sqlite3.Error, TypeError, ValueError):
        return set()


def _probability_sane(model_out: Optional[dict]) -> bool:
    """模型概率 sanity（2026-08-17 Release Gate，fail-closed）。

    p_1x2 / score_matrix 必须有限且归一（|sum-1| ≤ 1e-4）——结算的
    lose 互补会把非规范矩阵"静默归一化"，不能依赖它兜底。
    只校验存在的字段（elo_only 无 score_matrix 属正常）。
    """
    import math
    if not model_out:
        return True
    p12 = model_out.get("p_1x2")
    matrix = model_out.get("score_matrix")
    if p12 is not None:
        try:
            if not all(math.isfinite(float(x)) for x in p12):
                return False
            if abs(sum(float(x) for x in p12) - 1.0) > 1e-4:
                return False
        except (TypeError, ValueError):
            return False
    if matrix:
        try:
            flat = [float(x) for row in matrix for x in row]
            if not flat or not all(math.isfinite(x) for x in flat):
                return False
            if abs(sum(flat) - 1.0) > 1e-4:
                return False
        except (TypeError, ValueError):
            return False
    return True
