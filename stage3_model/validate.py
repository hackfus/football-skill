"""
Validation — 前向验证（无泄漏 holdout，2026-08-17 重构）

核心原则（P0 修复）：**预测模型验证 ≠ 下注策略验证**。

  model_validation：模型概率校准（分市场 1X2 / AH / OU）——只用赛果，
    不涉及赔率。优于历史频率 baseline 只说明"预测优于弱参照"。

  market_edge：模型 vs 去水市场概率（bookmaker consensus）——强 baseline。
    无市场赔率数据 → NO_VERIFIED_MARKET_EDGE（绝不因优于历史频率自称
    betting edge / betting champion）。

  betting_strategy_validation：下注策略验证（预测 EV 分桶 vs 实际
    settlement return）——需要历史赔率；无则 NOT_VERIFIED。

- 对每个 competition：最新 holdout_seasons 个完整赛季作验证集，
  之前的比赛作训练集（严格无未来泄漏）
- Elo 全局训练（排除所有验证场次）；Poisson 按 competition 训练
- walk-forward：predict BEFORE update（每个预测只使用 match.time 之前
  真实发生的数据）
- AH/OU 验证：用模型 score_matrix（模型方法，单一事实来源）重演
  fixed line 集的结算分布，与 stage4 outcome_distribution（复用）对比
  实际比分结算结果——**1X2 validated ≠ AH/OU validated**，分市场输出

输出：output/<ts>/validation.json
"""
import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from stage4_engine.market_engine import _devig_prob

from .elo import EloModel
from .poisson import PoissonModel
from .backtest import logloss, accuracy, brier

logger = logging.getLogger(__name__)

# 分市场验证的固定盘口线集（可配置；用常见线）
DEFAULT_AH_LINES = (-0.5, -1.0, 0.5, 1.0)
DEFAULT_OU_LINES = (2.0, 2.5, 3.0)

# market edge 状态
MARKET_EDGE_UNAVAILABLE = "NO_VERIFIED_MARKET_EDGE"
MARKET_EDGE_BETTER = "BETTER_THAN_MARKET"
MARKET_EDGE_WORSE = "WORSE_THAN_MARKET"


def split_holdout(matches: list[dict], holdout_seasons: int = 1
                  ) -> tuple[list[dict], list[dict]]:
    """
    按 competition 切分训练/验证集：每个 competition 的最新 holdout_seasons 个
    完整赛季为验证集，其余为训练集。matches 需按 (time, match_key) 排序。
    返回 (train_matches, holdout_matches)。
    """
    by_comp: dict[str, list[dict]] = {}
    for m in matches:
        by_comp.setdefault(m["competition_id"], []).append(m)

    train, holdout = [], []
    for comp_matches in by_comp.values():
        seasons = sorted({m["season"] for m in comp_matches})
        if len(seasons) <= holdout_seasons:
            train.extend(comp_matches)
            continue
        holdout_season_set = set(seasons[-holdout_seasons:])
        for m in comp_matches:
            if m["season"] in holdout_season_set:
                holdout.append(m)
            else:
                train.append(m)
    train.sort(key=lambda m: (m["time"], m["match_key"]))
    holdout.sort(key=lambda m: (m["time"], m["match_key"]))
    return train, holdout


# ── 校准指标（reliability bins / ECE） ─────────────────────

def reliability_bins(preds: list[tuple[float, int]], n_bins: int = 10
                     ) -> list[dict]:
    """二元校准分桶：[(pred_prob, actual_01), ...] → bins。

    bin 边界 [i/n, (i+1)/n)；每桶输出 {low, high, n, mean_pred, mean_actual}。
    非有限概率（NaN/inf，数据异常）防御性跳过——绝不崩溃、绝不参与统计。
    """
    bins = [{"low": i / n_bins, "high": (i + 1) / n_bins, "n": 0,
             "sum_pred": 0.0, "sum_actual": 0}
            for i in range(n_bins)]
    for p, y in preds:
        if not math.isfinite(p):
            continue      # 2026-08-17：非有限概率 → 数据异常，跳过（fail-safe）
        p = min(max(p, 0.0), 1.0)
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx]["n"] += 1
        bins[idx]["sum_pred"] += p
        bins[idx]["sum_actual"] += y
    out = []
    for b in bins:
        if b["n"] == 0:
            continue
        out.append({
            "low": round(b["low"], 3), "high": round(b["high"], 3),
            "n": b["n"],
            "mean_pred": round(b["sum_pred"] / b["n"], 4),
            "mean_actual": round(b["sum_actual"] / b["n"], 4),
        })
    return out


def ece(preds: list[tuple[float, int]], n_bins: int = 10) -> float:
    """Expected Calibration Error（样本加权 |pred − actual|）。"""
    if not preds:
        return float("nan")
    total = 0.0
    for b in reliability_bins(preds, n_bins):
        total += b["n"] * abs(b["mean_pred"] - b["mean_actual"])
    return total / len(preds)


def brier_binary(preds: list[tuple[float, int]]) -> float:
    """二元 Brier（选中的概率 vs 实际）。"""
    if not preds:
        return float("nan")
    return sum((p - y) ** 2 for p, y in preds) / len(preds)


# 1X2 三分类 outcome 顺序（与 model_validation 输出同口径）
OUTCOME_NAMES = ("home", "draw", "away")


def multiclass_calibration(preds: list[tuple], n_bins: int = 10) -> dict:
    """1X2 多分类概率校准（2026-08-17 修复，单一事实来源）。

    preds: [(p_1x2 三元组, result)]。合法做法：每个 outcome k 独立收集
    (p_k, y_k=1{result==k}) 二元校准样本（旧 (p_actual, 1) 实现使 target
    恒为 1、mean_actual 全部≈1、ECE 失真——已废弃）。

    返回：
      by_outcome: {home/draw/away: {bins, ece, brier}}——每类的校准分箱、
                  ECE、Brier component
      aggregate:  {bins, ece}——三类样本合并的二元展开（aggregate ECE）
      brier_multiclass: sum_k (p_k − y_k)²（复用 backtest.brier，三类全参与）
    """
    by_outcome = {name: [] for name in OUTCOME_NAMES}
    for p, r in preds:
        if r is None or not all(math.isfinite(x) for x in p):
            continue      # 非有限概率/缺失结果 → 数据异常，不进入校准统计
        for k, name in enumerate(OUTCOME_NAMES):
            by_outcome[name].append((p[k], 1.0 if r == k else 0.0))
    agg = [s for name in OUTCOME_NAMES for s in by_outcome[name]]
    return {
        "by_outcome": {
            name: {"bins": reliability_bins(samples, n_bins),
                   "ece": ece(samples, n_bins),
                   "brier": brier_binary(samples)}
            for name, samples in by_outcome.items()},
        "aggregate": {"bins": reliability_bins(agg, n_bins),
                      "ece": ece(agg, n_bins)},
        "brier_multiclass": brier([{"p": p, "result": r} for p, r in preds]),
    }


# ── 分市场结算重演（复用 stage4 settlement，单一事实来源） ──

def _settle_score_diff(home_score: Optional[int], away_score: Optional[int],
                       line: float) -> Optional[str]:
    """实际比分对 AH 线的结算标签（'W'/'P'/'L'，整盘判定——与
    stage4 _settle_dist 同语义：d > line 赢 / d == line 走水）。"""
    if home_score is None or away_score is None:
        return None
    d = int(home_score) - int(away_score)
    if d > line:
        return "W"
    if d == line:
        return "P"
    return "L"


def _settle_total(home_score: Optional[int], away_score: Optional[int],
                  line: float) -> Optional[str]:
    if home_score is None or away_score is None:
        return None
    t = int(home_score) + int(away_score)
    if t > line:
        return "W"
    if t == line:
        return "P"
    return "L"


def _market_devig_1x2(odds: Optional[tuple]) -> Optional[tuple]:
    """欧赔三元组 → 去水市场概率（2026-08-17 P0 审查修复：复用
    stage4.market_engine._devig_prob——单一事实来源，禁止复制数学）。"""
    if not odds:
        return None
    try:
        return _devig_prob(tuple(odds))
    except (TypeError, ValueError):
        return None


def run_validation(cfg: dict, matches: list[dict], weight_elo: float,
                   holdout_seasons: Optional[int] = None,
                   market_odds_provider: Optional[Callable] = None,
                   ah_lines: tuple = DEFAULT_AH_LINES,
                   ou_lines: tuple = DEFAULT_OU_LINES) -> dict:
    """
    前向验证（prequential）。返回 model_validation（分市场）+ 
    betting_strategy_validation + market_edge。

    market_odds_provider：可选 callable(match) -> (home_odds, draw_odds,
    away_odds) 或 None——提供历史场次的市场赔率（当前训练库无赔率字段，
    默认 None → market_edge = NO_VERIFIED_MARKET_EDGE）。
    """
    holdout_seasons = holdout_seasons or int(cfg["validate"]["holdout_seasons"])
    train, holdout = split_holdout(matches, holdout_seasons)
    if not holdout:
        logger.warning("无验证集（所有联赛赛季数不足 %d），验证跳过", holdout_seasons + 1)
        return {"summary": {
                    "passed": False, "reason": "no_holdout",
                    "weight_elo": weight_elo,
                    "n_train": len(train), "n_holdout": 0,
                    "metrics": {}, "by_competition": {},
                    # 2026-08-17：无验证集 → forecast/betting edge 均不可验证
                    "forecast_model_validated": False,
                    "betting_edge_validated": False,
                    "betting_edge_status": MARKET_EDGE_UNAVAILABLE,
                    "data_freshness": {
                        "local_training_db_has_new_results": False,
                        "training_data_latest": None,
                        "validation_window_latest": None,
                        "source_data_freshness": "UNKNOWN",
                        "note": "无验证集（no_holdout）",
                    },
                    "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                },
                "records": []}

    from .model_factory import build_elo_model, build_poisson_model
    elo = build_elo_model(cfg)
    pois = build_poisson_model(cfg)

    # 真正 prequential：全局 chronological stream，predict BEFORE update
    stream = sorted(train + holdout, key=lambda m: (m["time"], m["match_key"]))
    holdout_keys = {(m["time"], m.get("match_key") or "", m["competition_id"])
                    for m in holdout}

    def _is_holdout(m):
        return (m["time"], m.get("match_key") or "", m["competition_id"]) in holdout_keys

    # baseline：验证窗口开始前的 1X2 频率（每个 competition 独立）
    comp_freq: dict[str, list[float]] = {}
    for m in train:
        freqs = comp_freq.setdefault(m["competition_id"], [0.0, 0.0, 0.0])
        freqs[m["result"]] += 1.0
    for freqs in comp_freq.values():
        total = sum(freqs)
        for i in range(3):
            freqs[i] /= total

    def _logloss_of(preds: list[tuple]) -> float:
        if not preds:
            return float("nan")
        total = 0.0
        for p, result in preds:
            total += -math.log(min(max(p[result], 1e-9), 1 - 1e-9))
        return total / len(preds)

    mixed_preds, baseline_preds, market_preds = [], [], []
    # AH/OU 结算校准（二元：选中结算概率 vs 实际结算结果）
    ah_preds: list[tuple[float, int]] = []   # (p_win, 实际是否赢盘)
    ou_preds: list[tuple[float, int]] = []
    by_comp: dict[str, dict] = {}
    n_market = 0

    for m in stream:
        p_elo = elo.predict(m["home_team_id"], m["away_team_id"],
                            bool(m.get("is_neutral")))
        probs = pois.probs(m["competition_id"], m["home_team_id"],
                           m["away_team_id"], bool(m.get("is_neutral")))
        p_poi = probs["p_1x2"] if probs else None
        base = tuple(comp_freq.get(m["competition_id"], [0.4, 0.25, 0.35]))
        p_mix = tuple(weight_elo * p_elo[k] + (1 - weight_elo) * (p_poi or base)[k]
                      for k in range(3))
        if _is_holdout(m):
            mixed_preds.append((p_mix, m["result"]))
            baseline_preds.append((base, m["result"]))
            # 市场 baseline（去水 consensus；无赔率 → 跳过，计数 n_market=0）
            if market_odds_provider is not None:
                odds = market_odds_provider(m)
                p_mkt = _market_devig_1x2(odds)
                if p_mkt is not None:
                    market_preds.append((p_mkt, m["result"]))
                    n_market += 1
            # AH/OU 结算校准：用模型 score_matrix 重演 fixed line 集
            if probs is not None:
                lam_h, lam_a = probs["lam_home"], probs["lam_away"]
                matrix = pois.score_matrix(lam_h, lam_a)
                for line in ah_lines:
                    from stage4_engine.model_engine import ah_outcome_distribution
                    od = ah_outcome_distribution(matrix, line)
                    # home_cover 视角：加权赢率 vs 实际（让球方）
                    p_win = od["full_win"] + 0.5 * od["half_win"]
                    tag = _settle_score_diff(m.get("home_score"),
                                             m.get("away_score"), line)
                    if tag is not None:
                        ah_preds.append((p_win, 1 if tag == "W" else 0))
                for line in ou_lines:
                    from stage4_engine.model_engine import ou_outcome_distribution
                    od = ou_outcome_distribution(matrix, line)
                    p_over = od["full_win"] + 0.5 * od["half_win"]
                    tag = _settle_total(m.get("home_score"), m.get("away_score"),
                                        line)
                    if tag is not None:
                        ou_preds.append((p_over, 1 if tag == "W" else 0))
            by_comp.setdefault(m["competition_id"], []).append(
                {"time": m["time"], "season": m["season"],
                 "home_team_id": m["home_team_id"], "away_team_id": m["away_team_id"],
                 "result": m["result"], "home_score": m["home_score"],
                 "away_score": m["away_score"],
                 "p_elo": tuple(round(x, 6) for x in p_elo),
                 "p_poi": tuple(round(x, 6) for x in p_poi) if p_poi else None,
                 "p_mix": tuple(round(x, 6) for x in p_mix),
                 "p_baseline": tuple(round(x, 6) for x in base)})
        # predict BEFORE update：赛果只用于事后更新
        elo.update(m["home_team_id"], m["away_team_id"], m["result"],
                   m["time"], bool(m.get("is_neutral")))
        pois.fit([m])

    # ── 指标 ──
    mixed_ll = _logloss_of(mixed_preds)
    baseline_ll = _logloss_of(baseline_preds)
    # 1X2 模型验证状态（分市场判定；市场 baseline 独立）
    n_1x2 = len(mixed_preds)
    from .competition_diagnostics import model_validation_status
    status_1x2 = model_validation_status(
        n_1x2, mixed_ll, baseline_ll,
        min_sample=int(cfg.get("validate", {}).get("min_sample", 100)))
    # 市场 baseline 对比
    market_status = MARKET_EDGE_UNAVAILABLE
    market_metrics = None
    if n_market and market_preds:
        market_ll = _logloss_of(market_preds)
        market_metrics = {"n": n_market, "logloss": round(market_ll, 6)}
        if mixed_ll < market_ll:
            market_status = MARKET_EDGE_BETTER
        else:
            market_status = MARKET_EDGE_WORSE
    # 1X2 校准（2026-08-17 修复）：合法多分类二元展开（见 multiclass_calibration）。
    # 旧实现 calib_preds = [(p[r], 1)] 使 target 恒为 1——每个 bin 的
    # mean_actual 全部 ≈1，ECE 失真为 |mean_pred − 1|，且 Brier 变成
    # (1−p_actual)² 的下界（缺失其余两类的惩罚项）。
    mc_calib = multiclass_calibration(mixed_preds)
    ece_1x2 = mc_calib["aggregate"]["ece"]
    ece_by_outcome = {k: v["ece"] for k, v in mc_calib["by_outcome"].items()}
    bins_by_outcome = {k: v["bins"] for k, v in mc_calib["by_outcome"].items()}
    brier_by_outcome = {k: v["brier"] for k, v in mc_calib["by_outcome"].items()}
    brier_1x2 = mc_calib["brier_multiclass"]
    # deprecated 审计保留：旧 (p_actual, 1) 口径的值（仅对比用，不再消费）
    legacy_calib = [(p[r], 1) for p, r in mixed_preds]
    # AH/OU 校准
    ece_ah = ece(ah_preds)
    ece_ou = ece(ou_preds)

    model_validation = {
        "1x2": {
            "n": n_1x2,
            "logloss": round(mixed_ll, 6),
            # 2026-08-17 修复：brier/ece/calibration 改为合法 multiclass 口径。
            # 旧 (p_actual, 1) 口径值见 brier_legacy_target1 / ece_legacy_target1
            # （deprecated，仅审计对比用，下游不得消费）。
            "brier": round(brier_1x2, 6),
            "brier_multiclass": round(brier_1x2, 6),
            "brier_by_outcome": {k: round(v, 6)
                                 for k, v in brier_by_outcome.items()},
            "brier_legacy_target1": round(brier_binary(legacy_calib), 6),
            "ece": round(ece_1x2, 6),
            "ece_by_outcome": {k: round(v, 6)
                               for k, v in ece_by_outcome.items()},
            "ece_legacy_target1": round(ece(legacy_calib), 6),
            "calibration": mc_calib["aggregate"]["bins"],
            "calibration_by_outcome": bins_by_outcome,
            "vs_baseline_freq": {
                "logloss": round(baseline_ll, 6),
                "better": mixed_ll < baseline_ll,
            },
            "vs_market": {"status": market_status,
                          **({} if market_metrics is None else market_metrics)},
            "status": status_1x2,
        },
        "ah": {
            "n": len(ah_preds),
            "brier": round(brier_binary(ah_preds), 6) if ah_preds else None,
            "ece": round(ece_ah, 6) if ah_preds else None,
            "calibration": reliability_bins(ah_preds) if ah_preds else [],
            "lines": list(ah_lines),
            # AH 结算校准只验证概率（无历史赔率 → 无 EV 验证）
            "settlement_calibration_only": True,
        },
        "ou": {
            "n": len(ou_preds),
            "brier": round(brier_binary(ou_preds), 6) if ou_preds else None,
            "ece": round(ece_ou, 6) if ou_preds else None,
            "calibration": reliability_bins(ou_preds) if ou_preds else [],
            "lines": list(ou_lines),
            "settlement_calibration_only": True,
        },
    }
    # 分市场状态：AH/OU 只用校准（无市场赔率 → 不判 VALIDATED 的 betting 语义；
    # 结算校准 ece < 0.05 视为"结算概率校准通过"，否则 WEAK）
    for mk in ("ah", "ou"):
        mv = model_validation[mk]
        if mv["n"] and mv["ece"] is not None and mv["ece"] < 0.05:
            mv["status"] = "VALIDATED"
        elif mv["n"]:
            mv["status"] = "WEAK_VALIDATION"
        else:
            mv["status"] = "INSUFFICIENT_SAMPLE"

    # 逐赛事验证状态（2026-08-17：供 Stage 4 pipeline 附加到 analysis，
    # 进入 Stage 7/8 决策 gate——单一事实来源，与 champion 同路径）
    # 2026-08-17 增强：每 competition 增加 multiclass Brier、按 outcome 的
    # ECE/校准分箱、baseline 改善量、数据新鲜度；训练数据过旧 → STALE。
    min_sample = int(cfg.get("validate", {}).get("min_sample", 100))
    stale_after_days = int(cfg.get("validate", {}).get("stale_after_days", 30))
    now_dt = datetime.now()
    comp_stats = {}
    for cid, recs in by_comp.items():
        preds = [(r["p_mix"], r["result"]) for r in recs]
        ll = _logloss_of(preds)
        freqs = comp_freq.get(cid, [0.4, 0.25, 0.35])
        # 2026-08-17 修复：per-comp baseline 与全局/competition_diagnostics
        # 同口径——实际频率 logloss（-avg log(freq[result])），而非熵
        # （熵是不可达下界，两种口径并存导致同库 comp/全局状态不一致）。
        base_ll = -sum(math.log(max(freqs[r["result"]], 1e-12))
                       for r in recs) / len(recs)
        # per-outcome 校准（与 1X2 全局同口径，单一事实来源）
        mc = multiclass_calibration(preds)
        c_brier = mc["brier_multiclass"]
        c_ece = {k: v["ece"] for k, v in mc["by_outcome"].items()}
        c_bins = {k: v["bins"] for k, v in mc["by_outcome"].items()}
        # 数据新鲜度（2026-08-17）：训练库无外部 source 时间戳可确认 →
        # source_data_freshness 恒 UNKNOWN；本地库最新赛时 → stale_days
        latest_t = max((str(r["time"]) for r in recs), default="")
        stale_days = None
        if latest_t:
            try:
                stale_days = max(
                    0, (now_dt - datetime.strptime(latest_t[:16],
                                                    "%Y-%m-%d %H:%M")).days)
            except ValueError:
                stale_days = None
        status = model_validation_status(len(recs), ll, base_ll, min_sample)
        if status == "VALIDATED" and stale_days is not None \
                and stale_days > stale_after_days:
            status = "STALE"     # 概率质量达标但训练数据过旧 → 降级（决策层 WAIT）
        comp_stats[cid] = {
            "n": len(recs),
            "logloss": round(ll, 6),
            "baseline_logloss": round(base_ll, 6),
            "brier": round(c_brier, 6),
            "ece_by_outcome": {k: round(v, 6) for k, v in c_ece.items()},
            "aggregate_ece": round(mc["aggregate"]["ece"], 6),
            "calibration_by_outcome": c_bins,
            "model_vs_baseline": round(ll - base_ll, 6),
            "freshness": {
                "training_data_latest": latest_t or None,
                "stale_days": stale_days,
                "stale_after_days": stale_after_days,
                "source_data_freshness": "UNKNOWN",  # 无外部 source 时间戳可确认
            },
            "status": status,
        }

    # 数据新鲜度（全局，2026-08-17）：区分"本地训练库是否含新结果"与
    # "外部数据源新鲜度"。无外部 source 时间戳 → source_data_freshness=UNKNOWN，
    # 绝不写成 fresh。local_training_db_has_new_results 语义：训练库是否含
    # 本次验证窗口（holdout 最新赛时）之外更新的完赛——窗口即库内最新时恒 false。
    all_times = [str(m["time"]) for m in holdout] or [str(m["time"]) for m in train]
    window_latest = max(all_times, default="")
    db_latest = max((str(m["time"]) for m in train + holdout), default="")
    local_has_new = bool(db_latest and window_latest and db_latest > window_latest)
    data_freshness = {
        "local_training_db_has_new_results": local_has_new,
        "training_data_latest": db_latest or None,
        "validation_window_latest": window_latest or None,
        "source_data_freshness": "UNKNOWN",
        "note": ("训练库无外部 source 刷新时间戳可确认——source_data_freshness "
                 "= UNKNOWN，不得据此判定 fresh；本地库是否含新结果由 "
                 "local_training_db_has_new_results 单独表达；相对 champion "
                 "trained_until 的判定见 registry.get_freshness"),
    }

    # betting strategy validation：需要历史赔率 + 实际结算回报计算
    # EV 分桶（预测 EV vs 实际 ROI）。2026-08-17 P0 审查修复：
    # 只有 provider 但无分桶数据 → 不得标 VERIFIED（虚假验证状态）——
    # VERIFIED 必须基于实际 ev_buckets 内容。
    betting = {
        "status": "NOT_VERIFIED",
        "reason": ("no_market_odds_for_historical_period"
                   if market_odds_provider is None
                   else "ev_buckets_not_computed_yet"),
        "ev_buckets": [],
        "n_with_odds": n_market,
    }
    # 未来实现 EV 分桶（provider + settlement return）后在此填充并置 VERIFIED

    summary = {
        "passed": mixed_ll < baseline_ll,   # 保持 registry 兼容（历史频率对比）
        "weight_elo": weight_elo,
        "n_train": len(train),
        "n_holdout": len(holdout),
        "holdout_seasons": holdout_seasons,
        "metrics": {   # 兼容旧 consumer（render 底部卡读 mixed.logloss）
            "mixed": {"logloss": round(mixed_ll, 6)},
            "baseline": {"logloss": round(baseline_ll, 6)},
        },
        "model_validation": model_validation,
        "market_edge": {
            "status": market_status,
            "logloss": (market_metrics or {}).get("logloss"),
            "n_market": n_market,
            "note": ("无历史市场赔率数据（训练库无 odds 字段）——模型优于历史"
                     "频率不等于有下注 edge；champion 不得自称 betting edge"),
        },
        # 2026-08-17：显式拆分"预测模型有效"与"投注 Edge 有效"——
        # forecast 依据 OOS logloss/multiclass Brier/校准；betting edge 依据
        # event-time 历史赔率 EV/ROI/CLV（当前训练库无赔率 → 恒 false）。
        # 禁止因 forecast logloss 优于 baseline 就宣称 betting edge 已验证。
        "forecast_model_validated": status_1x2 == "VALIDATED",
        "betting_edge_validated": False,
        "betting_edge_status": market_status,
        "data_freshness": data_freshness,
        "betting_strategy_validation": betting,
        "by_competition": comp_stats,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    logger.info("验证: 1X2 %s（LL %.4f vs 频率 %.4f, 市场 %s, AH-ECE %.4f, "
                "OU-ECE %.4f）",
                status_1x2, mixed_ll, baseline_ll, market_status,
                ece_ah if ah_preds else float("nan"),
                ece_ou if ou_preds else float("nan"))
    return {"summary": summary, "records": [r for recs in by_comp.values() for r in recs]}


def save_validation(result: dict, output_dir: str | Path) -> dict:
    """写 validation.json + validation_records.jsonl。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "validation.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, ensure_ascii=False, indent=2)
    jsonl_path = out / "validation_records.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in result["records"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("验证输出: %s（%d 场验证记录）", out, len(result["records"]))
    return {"output_dir": str(out), "summary": str(summary_path),
            "jsonl": str(jsonl_path)}
