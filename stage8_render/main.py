"""
阶段 8：HTML 渲染 CLI

用法示例：
    python stage8_render/main.py --render                        # 读最近 analysis/value/research/decision
    python stage8_render/main.py --render --limit 20             # 只渲染前 N 场
    python stage8_render/main.py --render --output-dir output/xxx
"""
import argparse
import json
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))
from project_config import DECISION_EV_EXTREME  # noqa: E402
from stage8_render.config import load_config, CONFIG_FILE  # noqa: E402
from stage8_render.renderer import render_index, render_detail  # noqa: E402
from stage4_engine.model_engine import ah_settlement, ou_probability  # noqa: E402

logger = logging.getLogger(__name__)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _latest(cfg: dict, suffix: str, filename: str) -> Optional[Path]:
    candidates = sorted(cfg["output_root"].glob(f"*_{suffix}/{filename}"), reverse=True)
    return candidates[0] if candidates else None


def _stability(ana: dict, selection_prob: float) -> dict:
    """
    信号稳定度评分（0-5，展示与过滤用）：
      样本量 min(主客 n_games)：≥15 → 2 / ≥10 → 1 / 其余 0
      联赛基线 n_matches ≥ 500 → 1
      方向一致（Poisson λ 与混合 1X2 同向）→ 1
      候选概率 ∈ [0.22, 0.78] → 1（中间区估计稳）
    等级：≥4 高 / 2-3 中 / ≤1 低。
    冷门修正：候选概率 < 0.22 → 等级封顶"中"（低概率方向的高赔率会把
    小差距放大成高 EV——"冷门放大"信号不展示为最佳 EV）。
    """
    ctx = ana.get("context") or {}
    teams = ctx.get("teams") or {}
    min_games = min((teams.get("home") or {}).get("n_games", 0),
                    (teams.get("away") or {}).get("n_games", 0))
    s = 0
    if min_games >= 15:
        s += 2
    elif min_games >= 10:
        s += 1
    league = ctx.get("league")
    if league and league.get("n_matches", 0) >= 500:
        s += 1
    lam = (ana.get("model") or {}).get("lambda")
    p = (ana.get("model") or {}).get("p_1x2")
    agree = False
    if lam and p:
        agree = (lam["lam_home"] >= lam["lam_away"]) == (p[0] >= p[2])
        if agree:
            s += 1
    prob_ok = 0.22 <= selection_prob <= 0.78
    if prob_ok:
        s += 1

    if s >= 4:
        level = "高"
    elif s >= 2:
        level = "中"
    else:
        level = "低"
    if not prob_ok:  # 冷门方向封顶
        level = "中" if level == "高" else level
    return {"score": s, "level": level,
            "min_games": min_games,
            "league_n": (league or {}).get("n_matches"),
            "direction_agree": agree,
            "prob_zone_ok": prob_ok}


def _fair_price(best: dict, ana: dict) -> Optional[float]:
    """
    公平赔率（EV=0 的价格）：
      1X2：1 / P_model
      亚盘/大小球：P_lose / P_win（水位盘，EV = P_win×w − P_lose = 0）
    仅视图计算（基于已有产物字段 + stage4 纯结算函数），不修改分析结果。
    """
    sel = best.get("selection")
    if sel in ("home", "draw", "away"):
        p = (ana.get("model") or {}).get("p_1x2")
        k = {"home": 0, "draw": 1, "away": 2}[sel]
        if p and p[k] and p[k] > 0:
            return round(1.0 / p[k], 2)
    elif ana:
        matrix = (ana.get("model") or {}).get("score_matrix")
        # best 可能是 value 候选（executable_quote）或已构造的 best_ev（quote）
        q = best.get("executable_quote") or best.get("quote") or {}
        line = q.get("line")
        if matrix and line is not None:
            try:
                if sel in ("home_cover", "away_cover"):
                    st = ah_settlement(matrix, float(line))
                    pw = st["p_win"] if sel == "home_cover" else st["p_lose"]
                    pl = st["p_lose"] if sel == "home_cover" else st["p_win"]
                    return round(pl / pw, 2) if pw > 0 else None
                if sel in ("over", "under"):
                    po, pu = ou_probability(matrix, float(line))
                    pw = po if sel == "over" else pu
                    pl = pu if sel == "over" else po
                    return round(pl / pw, 2) if pw > 0 else None
            except (TypeError, ValueError):
                return None
    return None


def self_key(kr):
    """key_risks 去重键（dict 元素不可哈希）——type+detail 稳定键。"""
    if isinstance(kr, dict):
        return (kr.get("type"), kr.get("detail"), kr.get("confirmed"))
    return ("str", str(kr))


# ── 精选下注清单（2026-08-16 定位转变：挑选有把握的比赛直接下注） ──
# 可下注性打分（2026-08-17 P0 修复：组件化，总分 = 各 component 求和）：
#   contract_confidence    40 —— 当前合同自身的赢盘概率（selection_prob：
#                               1x2 = P(selection)；AH/OU = 结算加权赢率）
#   ev                    15 —— 理论回报（严格 cap：5%→0，15%→15，封顶 15）
#   stability             10 —— 市场特定三态（STABLE +10 / UNSTABLE 0 /
#                               UNKNOWN 0——未知不拿正向奖励）
#   competition_validation 10 —— priority 联赛（情报/数据质量高）
#   research              10 —— 有联网情报 +10；已搜索无情报 −5
#   edge                   5 —— 模型-市场边际（3pp→0，8pp→5，>8pp 封顶 5：
#                               高 raw edge 不自动等于高质量）
#   market_quality        10 —— 报价平台层级 + 支持数 + 异常/孤立否决
_SEL_CN = {"home": "主胜", "draw": "平局", "away": "客胜",
           "home_cover": "主让", "away_cover": "客让",
           "over": "大球", "under": "小球"}

import math as _math


def _safe_float(v, default: float = 0.0) -> float:
    """fail-safe 数值转换：None/NaN/inf/非数值 → default（不得产生高分）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if _math.isnan(f) or _math.isinf(f):
        return default
    return f


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# ── 2026-08-17 架构重构 ──────────────────────────────────
# 评分（base_score/base_stars/score_components/hard_gates）已迁移至
# Stage 7B Quant Ranking（stage7_decision/ranking.py）——Renderer 只做
# 展示映射，绝不重算评分。旧 shortlist_score/shortlist_stars/
# _research_quality 等函数已删除（research 曾进入评分，现彻底移除）。

def aggregate(analysis_records: list[dict], value_records: list[dict],
              research_records: list[dict], decision_records: list[dict],
              ev_extreme_threshold: float = DECISION_EV_EXTREME,
              ranking_records: Optional[list[dict]] = None) -> list[dict]:
    """聚合渲染数据（展示层，不改变 Stage7 决策语义）。

    ev_extreme_threshold：best EV 展示过滤阈值（与 Stage5/7 同源）；
    默认 project_config.DECISION_EV_EXTREME，main() 可传 cfg 覆盖。

    2026-08-17 架构重构：评分（base_score/base_stars/hard_gates）由
    Stage 7B Quant Ranking 一次性生成，aggregate 只做展示映射——
    绝不在此重算评分；无 ranking 记录 → 无星级（fail-closed）。
    """
    """按 match_id 聚合五个产物（无业务逻辑：只分组、计数、取最大）。"""
    research_by_id = {str(r["match_id"]): r for r in research_records}
    decisions_by_id: dict[str, list[dict]] = {}
    for d in decision_records:
        decisions_by_id.setdefault(str(d["match_id"]), []).append(d)
    value_by_id: dict[str, list[dict]] = {}
    for v in value_records:
        value_by_id.setdefault(str(v["match_id"]), []).append(v)
    ranking_by_contract: dict[tuple, dict] = {}
    for rk in ranking_records or []:
        ranking_by_contract[(str(rk.get("match_id")), rk.get("market_type"),
                             rk.get("selection"), rk.get("line"))] = rk

    matches = []
    for ana in analysis_records:
        mid = str(ana["match_id"])
        decs = decisions_by_id.get(mid, [])
        vals = value_by_id.get(mid, [])
        cnt = Counter(d["decision"] for d in decs)
        # 2026-08-17 Release P1（D4 修复）：verdict 必须反映阶段 4 冲突解析后
        # 的最终状态，不再只看原始 decision——被 REJECTED_CONFLICT /
        # ARBITRAGE_DIAGNOSTIC 的候选仍保留 decision="CANDIDATE"，按 decision
        # 判 verdict 会把已解析出局的场次虚报为候选（首页 KPI/卡片虚高）。
        # 真实候选 = 存在可执行合同；冲突未决/WAIT 次之；SKIP；其余 NONE。
        has_exec = any(d.get("is_executable") for d in decs)
        fs_wait = any(d.get("final_status") in ("WAIT", "CONFLICT_UNRESOLVED")
                      for d in decs)
        fs_rejected = any(d.get("final_status") in ("REJECTED_CONFLICT",
                                                    "ARBITRAGE_DIAGNOSTIC")
                          for d in decs)
        if has_exec:
            verdict = "CANDIDATE"
        elif fs_wait:
            verdict = "WAIT"
        elif cnt.get("CANDIDATE") and not fs_rejected:
            verdict = "CANDIDATE"     # 旧产物（无 final_status）兼容
        elif cnt.get("WAIT"):
            verdict = "WAIT"
        elif cnt.get("SKIP"):
            verdict = "SKIP"
        else:
            verdict = "NONE"
        # 原因只取"属于最终 verdict 的 selection"的 reasons：
        # 同一场多 selection（1X2/AH/OU）的 SKIP 原因（如 ev_insufficient、
        # model_market_conflict）不得挂在 CANDIDATE/WAIT 主判定上——
        # 否则卡片显示"CANDIDATE + EV不足 + 模型市场冲突"自相矛盾，
        # 首页高风险统计（len>=2）也会虚高。
        verdict_decs = [d for d in decs if d.get("decision") == verdict]
        reasons = list(dict.fromkeys(
            r for d in verdict_decs for r in d.get("reasons", [])))
        all_reasons = list(dict.fromkeys(
            r for d in decs for r in d.get("reasons", [])))  # 调试用（含其他 selection）

        # 视图统计（只对已有字段 count/max，不重算任何分析数值）
        # best_ev：优先取 CANDIDATE → WAIT 决策的候选，且需满足
        #   ① 稳定度 ≥ 中（样本量/联赛基线/方向一致/概率区间综合评分）
        #   ② EV ≤ 30%（真实市场几乎不可能更高）
        #   ③ 非冷门方向（概率 <22% 的"冷门放大"信号不展示为最佳 EV）
        # 关联键含 bookmaker + line（quote identity）：防止展示另一家公司/另一盘口的报价
        best_ev = None
        best_ev_source = None
        best_ev_stability = None
        if vals:
            for pref in ("CANDIDATE", "WAIT"):
                sel_set = {
                    (d.get("market_type"), d.get("selection"),
                     (d.get("quote_snapshot") or {}).get("bookmaker"),
                     d.get("line"))
                    for d in decs if d.get("decision") == pref}
                pool = []
                for v in vals:
                    q = v.get("executable_quote") or {}
                    if (v.get("market_type"), v.get("selection"),
                            q.get("bookmaker"), v.get("line")) not in sel_set:
                        continue
                    if (v.get("ev") or 0) > float(ev_extreme_threshold):
                        continue
                    sel_prob = v.get("p_model") or 0
                    st = _stability(ana, sel_prob)
                    if st["level"] in ("高", "中"):
                        pool.append((v, st))
                if pool:
                    best, best_st = max(pool, key=lambda x: x[0].get("ev") or 0)
                    best_ev = {"ev": best.get("ev"), "selection": best.get("selection"),
                               "market_type": best.get("market_type"),
                               "quote": best.get("executable_quote"),
                               "fair": _fair_price(best, ana)}
                    best_ev_source = pref
                    best_ev_stability = best_st
                    break
        max_edge = None
        if vals:
            edges = [abs(v["edge_pp"]) for v in vals if v.get("edge_pp") is not None]
            if edges:
                max_edge = max(edges)

        research = research_by_id.get(mid)
        key_risk = bool(research and research.get("has_key_risks"))
        high_risk = key_risk or len(reasons) >= 2

        # 当前盘口线的模型精确结算（view 预计算，renderer 禁止 nearest-line 冒充）
        market_lines = {"ah": None, "ou": None}
        model_data = ana.get("model") or {}
        matrix = model_data.get("score_matrix")
        market_data = ana.get("market") or {}
        ah_line = (market_data.get("asian_handicap") or {}).get("current_line")
        ou_line = (market_data.get("overdown") or {}).get("current_total")
        if matrix:
            if ah_line is not None:
                try:
                    st = ah_settlement(matrix, float(ah_line))
                    market_lines["ah"] = {"line": ah_line, "p_win": st["p_win"],
                                          "p_push": st["p_push"], "p_lose": st["p_lose"]}
                except (TypeError, ValueError):
                    pass
            if ou_line is not None:
                try:
                    po, pp, pu = ou_probability(matrix, float(ou_line))
                    market_lines["ou"] = {"line": ou_line, "p_over": po,
                                          "p_push": pp, "p_under": pu}
                except (TypeError, ValueError):
                    pass

        # 每条候选附加稳定度等级（视图增强，不改源产物字段）
        val_enhanced = []
        for v in vals:
            vv = dict(v)
            vv["stability"] = _stability(ana, vv.get("p_model") or 0)["level"]
            val_enhanced.append(vv)

        # 精选下注清单（2026-08-17 架构重构：Stage 7B Quant Ranking 已生成
        # base_score/base_stars/hard_gates——Renderer 只做展示映射，绝不重算评分）。
        # fail-closed：无 ranking 记录 → 无星级（不伪造）。
        shortlist = None
        executable_decs = [d for d in decs
                           if d.get("is_executable") is True
                           and d.get("decision") == "CANDIDATE"]
        if executable_decs:
            best_d, best_rank = None, None
            for d in executable_decs:
                rank = ranking_by_contract.get(
                    (mid, d.get("market_type"), d.get("selection"),
                     d.get("line")))
                if rank is not None and (best_rank is None
                                         or rank["base_score"] > best_rank["base_score"]):
                    best_d, best_rank = d, rank
            if best_d is not None and best_rank is not None:
                q = best_d.get("quote_snapshot") or {}
                n_stars = int(best_rank.get("base_stars") or 0)
                shortlist = {
                    # 兼容旧 renderer 契约（score/stars 字符串）
                    "score": best_rank["base_score"],
                    "stars": ("★" * n_stars) if n_stars > 0 else "无评级",
                    # 2026-08-17 架构重构：不可变量化输出（Stage 7B 一次性生成）
                    "base_score": best_rank["base_score"],
                    "base_stars": n_stars,
                    "score_components": best_rank["score_components"],
                    "hard_gates": best_rank["hard_gates"],
                    "diagnostics": best_rank["diagnostics"],
                    "decision_reason": best_rank["decision_reason"],
                    "reason": "；".join(best_rank["decision_reason"]) or "模型价值信号",
                    "market_type": best_d.get("market_type"),
                    "selection": best_d.get("selection"),
                    "line": best_d.get("line"),
                    "price": q.get("odds") or q.get("water"),
                    "bookmaker": q.get("bookmaker"),
                    "ev": best_d.get("ev"),
                    "p_model": best_d.get("p_model"),
                    "stability": best_rank["diagnostics"].get("stability"),
                    "contract_probability": {},
                }

        matches.append({
            "match_id": mid,
            "analysis": ana,
            "value": val_enhanced,
            "research": research,
            "decisions": decs,
            "decision_summary": {
                "verdict": verdict,
                "reasons": reasons[:5],          # 仅最终 verdict 的 selection 原因
                "all_reasons": all_reasons[:10], # 调试：全部 selection 原因
                # Stage 7 实际批准的 contract（2026-08-17 P0：仅 is_executable
                # 的 EXECUTABLE contract）——Stage 8 执行候选标记的唯一来源，
                # 禁止用 match 级 verdict 或全部正 EV CANDIDATE 打 executable。
                # 附冷门/背离诊断 + final_status/execution_blockers（可审计）。
                "candidate_contracts": [
                    {"market_type": d.get("market_type"),
                     "selection": d.get("selection"), "line": d.get("line"),
                     "direction_divergence": d.get("direction_divergence"),
                     "long_shot": d.get("long_shot"),
                     "model_top_direction": d.get("model_top_direction"),
                     "model_top_prob": d.get("model_top_prob"),
                     "breakeven_prob": d.get("breakeven_prob"),
                     "prob_margin_pp": d.get("prob_margin_pp"),
                     "ev": d.get("ev"), "p_model": d.get("p_model"),
                     "final_status": d.get("final_status"),
                     "execution_blockers": d.get("execution_blockers") or []}
                    for d in decs if d.get("is_executable") is True],
                "executable_count": sum(1 for d in decs
                                        if d.get("is_executable") is True),
                "candidate_count": len(decs),
                "n_candidate": cnt.get("CANDIDATE", 0),
                "n_wait": cnt.get("WAIT", 0),
                "n_skip": cnt.get("SKIP", 0),
                # 情报状态标记（同场候选共享同一 research 状态）：
                "research_gap": bool(decs and decs[0].get("research_gap")),
                "key_risks": [kr for kr in
                              {self_key(kr): kr
                               for d in decs for kr in d.get("key_risks", [])}.values()
                              ][:5],
            },
            "view": {
                "has_positive_ev": best_ev is not None,
                "best_ev": best_ev,
                "best_ev_source": best_ev_source,   # CANDIDATE / WAIT / None
                "best_ev_stability": best_ev_stability,  # 稳定度 {score, level, ...}
                "max_edge_pp": max_edge,
                "high_risk": high_risk,
                "key_risk": key_risk,
                "market_lines": market_lines,  # 当前盘口线精确结算（ah/ou）
            },
            "shortlist": shortlist,  # 精选下注条目（CANDIDATE 打分最高 contract）
        })
    return matches


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段 8：HTML 渲染（无业务逻辑，只根据产物生成页面）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=str(CONFIG_FILE), help="配置文件路径")
    parser.add_argument("--render", action="store_true", help="渲染 HTML 报告")
    parser.add_argument("--analysis", default=None, help="analysis.jsonl 路径")
    parser.add_argument("--value", default=None, help="value.jsonl 路径")
    parser.add_argument("--research", default=None, help="research.jsonl 路径")
    parser.add_argument("--decision", default=None, help="decision.jsonl 路径")
    parser.add_argument("--ranking", default=None,
                        help="ranking.jsonl 路径（Stage 7B Quant Ranking 产物；"
                             "缺失 → 无星级，fail-closed 不伪造）")
    parser.add_argument("--limit", type=int, default=None, help="只渲染前 N 场")
    parser.add_argument("--output-dir", default=None, help="输出目录")
    # 2026-08-17 lineage：正式编排 run 的 run_id + manifest——
    # render 前跨 artifact 一致性校验（fail-closed），禁止 latest 串 run
    parser.add_argument("--run-id", default=None,
                        help="编排 run_id（正式模式必填；与 decision/manifest 校验）")
    parser.add_argument("--manifest", default=None,
                        help="run_manifest.json 路径（正式模式必填；校验同 run artifact）")
    parser.add_argument("--debug", action="store_true",
                        help="调试模式：允许 latest fallback + 跳过 lineage 校验（显式警告）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    if not args.render:
        parser.print_help()
        return 0

    cfg = load_config(args.config)
    ranking_path = Path(args.ranking) if args.ranking else None
    if ranking_path and not ranking_path.exists():
        raise SystemExit(f"ranking.jsonl 不存在: {ranking_path}（Stage 7B 未运行？）")

    # ── 2026-08-17 lineage gate（正式编排禁止 latest 串 run） ──
    # 正式模式（非 --debug）：必须显式 --run-id + --manifest（或全部显式
    # artifact 路径），且各 artifact run_id 一致；否则 fail-closed。
    debug_mode = bool(args.debug)
    if debug_mode:
        logger.warning("调试模式：允许 latest fallback + 跳过 lineage 校验——"
                       "产物可能跨 run 混合，仅限手动排查使用")
    elif args.run_id is None:
        raise SystemExit(
            "正式编排模式必须传 --run-id（lineage gate）：请从 master.py 的 "
            "orchestrated run 调用，禁止手动 latest 渲染（--debug 仅限排查）")
    elif args.manifest is None:
        # 显式路径无法证明"同 run"——正式模式必须 manifest 交叉校验
        raise SystemExit(
            "正式编排模式必须传 --manifest（lineage gate）：显式 artifact 路径"
            "无法证明同 run，禁止手动拼路径渲染（--debug 仅限排查）")
    if not debug_mode and args.manifest:
        # manifest 校验：run_id 一致 + 各 artifact 路径来自 manifest
        try:
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise SystemExit(f"manifest 读取失败: {args.manifest}（{e}）")
        if manifest.get("run_id") != args.run_id:
            raise SystemExit(
                f"lineage mismatch: manifest.run_id={manifest.get('run_id')} "
                f"≠ --run-id={args.run_id}——禁止跨 run 渲染")
        # 显式 artifact 与 manifest 交叉校验（必须指向 manifest 记录的同一 run 产物）
        for key, flag in (("analysis", args.analysis), ("value", args.value),
                          ("research", args.research), ("decision", args.decision)):
            man_path = manifest.get(key)
            if flag and man_path and str(Path(flag).resolve()) != \
                    str(Path(man_path).resolve()):
                raise SystemExit(
                    f"lineage mismatch: --{key} 指向 {flag}，但 manifest 记录 "
                    f"{man_path}——同 run 产物必须一致")
            if flag is None and key in ("analysis", "value", "decision",
                                        "research") \
                    and man_path and Path(man_path).exists():
                # 从 manifest 补全缺失的显式路径（正式模式唯一合法来源）
                args.__dict__[key] = man_path

    def resolve(suffix: str, filename: str, explicit: Optional[str]) -> Optional[Path]:
        if explicit:
            p = Path(explicit)
            if not p.exists():
                raise SystemExit(f"显式指定的 {suffix} 产物不存在: {p}")
            return p
        if not debug_mode:
            # 正式模式：显式路径或 manifest 补全后仍缺 → fail-closed
            raise SystemExit(
                f"正式编排模式缺少 {suffix} 显式路径——禁止 latest fallback "
                f"（--debug 仅限手动排查）")
        return _latest(cfg, suffix, filename)

    analysis_path = resolve("analysis", "analysis.jsonl", args.analysis)
    if analysis_path is None:
        raise SystemExit("未找到 analysis 产物（请先运行阶段 4）")
    value_path = resolve("value", "value.jsonl", args.value)
    # research 可选（require_research=False 设计）：正式模式允许缺失——
    # 空 research 渲染（research_gap 标记），不 fail-closed
    try:
        research_path = resolve("research", "research.jsonl", args.research)
    except SystemExit:
        research_path = None
    decision_path = resolve("decision", "decision.jsonl", args.decision)

    # ── decision artifact 的 run_id 一致性（2026-08-17 lineage） ──
    if decision_path is not None:
        dec_rows = _load_jsonl(decision_path)
        run_ids = {d.get("run_id") for d in dec_rows if d.get("run_id") is not None}
        if debug_mode:
            if len(run_ids) > 1:
                logger.warning("调试模式：decision 含多个 run_id=%s——仅排查",
                               sorted(run_ids)[:5])
        else:
            if not dec_rows:
                # 2026-08-17 边界修复：空 decision（合法 0 下注日，全部
                # STALE/WAIT/SKIP）无记录可标记——平凡安全（manifest 路径
                # 交叉校验仍生效），不得按"旧产物"拒绝渲染。
                logger.info("decision.jsonl 为空（0 候选）——平凡安全，放行")
            elif not run_ids:
                raise SystemExit(
                    "lineage gate: decision.jsonl 无 run_id 记录（旧产物）——"
                    "正式编排禁止渲染未标记 lineage 的决策")
            elif len(run_ids) > 1:
                raise SystemExit(
                    f"lineage mismatch: decision.jsonl 混合多个 run_id="
                    f"{sorted(run_ids)[:5]}——禁止跨 run 渲染")
            elif args.run_id and run_ids != {args.run_id}:
                raise SystemExit(
                    f"lineage mismatch: decision.run_id={run_ids} ≠ "
                    f"--run-id={args.run_id}")
    elif not debug_mode:
        raise SystemExit("正式编排模式缺少 decision 产物（lineage gate）")

    matches = aggregate(
        _load_jsonl(analysis_path),
        _load_jsonl(value_path) if value_path else [],
        _load_jsonl(research_path) if research_path else [],
        _load_jsonl(decision_path) if decision_path else [],
        ev_extreme_threshold=float(cfg.get("ev_extreme_threshold",
                                           DECISION_EV_EXTREME)),
        ranking_records=(_load_jsonl(ranking_path)
                         if ranking_path else []),
    )
    if args.limit:
        matches = matches[:args.limit]

    out = Path(args.output_dir) if args.output_dir else \
        cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_render"
    out.mkdir(parents=True, exist_ok=True)

    # index.html + 每场详情页
    (out / "index.html").write_text(render_index(matches, cfg), encoding="utf-8")
    n_detail = 0
    for m in matches:
        (out / f"detail_{m['match_id']}.html").write_text(
            render_detail(m), encoding="utf-8")
        n_detail += 1

    # 2026-08-18：主流联赛监控 + 异常监控 + research 关联校验（renderer 不
    # 重算任何量化结果——只分类统计已生成的 base_stars 与 annotation 状态）
    monitor = _monitor_summary(matches, research_path, decision_path, cfg)
    for w in monitor["warnings"]:
        logger.warning("render monitor: %s", w)
    for e in monitor["errors"]:
        logger.error("render monitor: %s", e)

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "matches": len(matches),
            "detail_pages": n_detail,
            "monitor": monitor["stats"],
            "anomalies": {"warnings": monitor["warnings"],
                          "errors": monitor["errors"]},
            "sources": {"analysis": str(analysis_path),
                        "value": str(value_path) if value_path else None,
                        "research": str(research_path) if research_path else None,
                        "decision": str(decision_path) if decision_path else None,
                        "ranking": str(ranking_path) if ranking_path else None},
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }, f, ensure_ascii=False, indent=2)

    print(f"HTML 渲染完成: {len(matches)} 场（index.html + {n_detail} 个详情页）→ {out}")
    return 0


def _monitor_summary(matches: list[dict], research_path, decision_path,
                     cfg: dict) -> dict:
    """渲染监控（2026-08-18）：主流联赛表现 + 异常检测 + research 关联校验。

    只读取已生成的量化结果（base_stars/base_score/score_components）与
    annotation（research_status）——Renderer 不重算任何业务结果。
    """
    warnings: list[str] = []
    errors: list[str] = []
    # top_tier 判定（仅用于监控分类；league 名单不参与任何评分）
    try:
        from stage6_research.tasks import _league_rank
        from stage6_research.config import load_config as _s6c
        _cfg6 = _s6c()
    except Exception:   # noqa: BLE001 — 监控缺失时降级为全部非 top_tier
        _cfg6 = None

    def _is_top(ana) -> bool:
        if _cfg6 is None:
            return False
        lr = _league_rank(ana.get("league_name"), _cfg6,
                          competition_id=str(ana.get("sclass_id") or "") or None)
        return lr is not None and lr >= 0

    top = {"league_count": 0, "three_star": 0, "two_star": 0,
           "research_selected": 0, "eligible": 0}
    non_top_three = 0
    per_league: dict[str, dict] = {}
    for m in matches:
        ana = m.get("analysis") or {}
        sl = m.get("shortlist") or {}
        stars = int(sl.get("base_stars") or 0)
        decs = m.get("decisions") or []
        # annotation 按 match 关联：从全部 decision 记录取 research 状态
        # （SKIP/WAIT 的联网异常也必须可检测——不能只看 executable）
        rstat = next((d.get("research_status") for d in decs
                      if d.get("research_status")), None)
        lg = ana.get("league_name") or "?"
        pl = per_league.setdefault(lg, {"eligible": 0, "candidate": 0,
                                        "3-star": 0, "2-star": 0,
                                        "research-selected": 0})
        pl["eligible"] += 1
        if m.get("decision_summary", {}).get("verdict") == "CANDIDATE":
            pl["candidate"] += 1
        if stars >= 3:
            pl["3-star"] += 1
        elif stars == 2:
            pl["2-star"] += 1
        if rstat in ("COMPLETE", "FAILED", "PENDING"):
            pl["research-selected"] += 1
        # 异常 1：★★★ 且 research NOT_REQUIRED → warning
        if stars >= 3 and rstat == "NOT_REQUIRED":
            warnings.append(
                f"match {m['match_id']} ★★★ research NOT_REQUIRED"
                f"（三星原则上应联网——选择侧异常）")
        # 异常 2：SKIP 被联网（research annotation 存在）→ error
        if m.get("decision_summary", {}).get("verdict") == "SKIP"                 and rstat in ("COMPLETE", "FAILED", "PENDING"):
            errors.append(
                f"match {m['match_id']} SKIP 却被选中联网（research_status="
                f"{rstat}）——选择侧严重异常")
        if _is_top(ana):
            top["league_count"] += 1
            top["eligible"] += 1
            if stars >= 3:
                top["three_star"] += 1
            elif stars == 2:
                top["two_star"] += 1
            if rstat in ("COMPLETE", "FAILED", "PENDING"):
                top["research_selected"] += 1
        elif stars >= 3:
            non_top_three += 1
    stats = {
        "top_tier_league_count": top["league_count"],
        "top_tier_three_star_count": top["three_star"],
        "top_tier_two_star_count": top["two_star"],
        "top_tier_research_selected": top["research_selected"],
        "non_top_tier_three_star_count": non_top_three,
        "per_league": per_league,
        "research_annotation_count": 0,
        "research_run_mismatch": 0,
    }
    # research 关联校验（annotation 只能挂到本 run 量化产物存在的比赛）
    if research_path and Path(research_path).exists():
        try:
            r_rows = [json.loads(l) for l in
                      open(research_path, encoding="utf-8") if l.strip()]
        except (OSError, json.JSONDecodeError):
            r_rows = []
        stats["research_annotation_count"] = len(r_rows)
        dec_mids = {str(m["match_id"]) for m in matches}
        orphan = [r.get("match_id") for r in r_rows
                  if str(r.get("match_id")) not in dec_mids]
        if orphan:
            stats["research_run_mismatch"] = len(orphan)
            warnings.append(
                f"{len(orphan)} 条 research annotation 的 match_id 不在本 run "
                f"decision 产物中（可能串 run，已不展示）: {orphan[:3]}")
    return {"stats": stats, "warnings": warnings, "errors": errors}


if __name__ == "__main__":
    sys.exit(main())
