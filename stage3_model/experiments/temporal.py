"""
Temporal outer validation（7B，2026-08-16）——promotion-grade 时间稳健性

背景：62,029 场全量流已被参数比较/候选选择多次使用，其 bootstrap CI
不是独立 promotion evidence。本模块按时间建立多个 outer folds：

  每个 outer fold k：
    HISTORY   = 所有 time < fold_start 的比赛（模型在此前初始化）
    OUTER TEST= [fold_start, fold_end) 的比赛
    模型只允许在 fold_start 前初始化，然后在 test 窗口内按已修复的
    walk-forward（predict-before-update）逐场预测并更新

严格约束：
  - 模型参数完全冻结（HL12 已冻结：half_life=12, k=3, n_eff=Σw），
    绝不在 fold 内重选参数
  - outer test 开始前不能访问任何 test period 结果
  - 报告准确表述为 "temporal robustness / nested-like promotion
    validation"，不是 "完全 untouched holdout"（HL12 参数曾通过全量实验
    观察过）

输出：逐 fold n / LogLoss / Brier / accuracy / ECE / ΔLogLoss /
ΔBrier / acc diff + HL12 win/loss fold count + 最近 folds 单独呈现。
"""
import logging
from datetime import datetime
from typing import Callable, Optional

from .benchmark import metrics, walk_forward, fit_stream

logger = logging.getLogger(__name__)

_TIME_FMT = "%Y-%m-%d %H:%M:%S"


def _parse_ts(value: str) -> datetime:
    try:
        return datetime.strptime(value, _TIME_FMT)
    except ValueError:
        return datetime.strptime(value, "%Y-%m-%d %H:%M")


def make_folds(matches: list[dict], warmup_until: str = "2020-12-31 23:59:59",
               fold_days: int = 365, min_fold_matches: int = 1000,
               max_folds: Optional[int] = None) -> list[dict]:
    """按时间切 chronological outer folds。

    从 warmup_until 之后开始，每个 fold = [start, start+fold_days)。
    场次不足 min_fold_matches 的 fold 跳过（保留在后续 history 中）。
    """
    stream = sorted(matches, key=lambda m: (m["time"], m.get("match_key") or ""))
    warmup_end = _parse_ts(warmup_until)
    folds = []
    cursor = warmup_end
    limit = max_folds or 20
    while len(folds) < limit:
        fold_start = cursor
        fold_end = _fold_plus(fold_start, fold_days)
        test = [m for m in stream if fold_start <= _parse_ts(m["time"]) < fold_end]
        if not test:
            break  # 已超出数据范围
        if len(test) >= min_fold_matches:
            folds.append({
                "start": fold_start.strftime(_TIME_FMT),
                "end": fold_end.strftime(_TIME_FMT),
                "test": test,
            })
        cursor = fold_end
    # 计算每 fold 的 history（时间上全部早于 fold start）
    for f in folds:
        f_start = _parse_ts(f["start"])
        f["history"] = [m for m in stream if _parse_ts(m["time"]) < f_start]
        f["n_history"] = len(f["history"])
        f["n_test"] = len(f["test"])
    return folds


def _fold_plus(dt: datetime, days: int) -> datetime:
    from datetime import timedelta
    return dt + timedelta(days=days)


def run_temporal_validation(matches: list[dict],
                            factories: dict[str, Callable],
                            warmup_until: str = "2020-12-31 23:59:59",
                            fold_days: int = 365,
                            min_fold_matches: int = 1000) -> dict:
    """对多个 outer folds 比较固定模型集（如 production W10 vs frozen HL12）。

    factories: {name: callable() → 全新模型实例}。参数必须完全冻结。
    返回逐 fold 报告 + 汇总。
    """
    folds = make_folds(matches, warmup_until=warmup_until,
                       fold_days=fold_days, min_fold_matches=min_fold_matches)
    names = list(factories)
    if len(names) != 2:
        raise ValueError("temporal validation 目前支持两模型对比")
    base_name, exp_name = names[0], names[1]

    per_fold = []
    for fi, fold in enumerate(folds):
        base = factories[base_name]()
        exp = factories[exp_name]()
        # history 预热（只 fit，不预测）
        fit_stream(fold["history"], base)
        fit_stream(fold["history"], exp)
        # outer test：walk-forward（predict-before-update）
        rec_base = walk_forward(fold["test"], base)
        rec_exp = walk_forward(fold["test"], exp)
        keys_b = [r["match_key"] or r["time"] for r in rec_base]
        keys_e = [r["match_key"] or r["time"] for r in rec_exp]
        assert keys_b == keys_e, f"fold {fi}: 流身份不一致"
        mb, me = metrics(rec_base), metrics(rec_exp)
        per_fold.append({
            "fold": fi,
            "start": fold["start"],
            "end": fold["end"],
            "n_history": fold["n_history"],
            "n_test": fold["n_test"],
            "baseline_logloss": mb["logloss"],
            "experimental_logloss": me["logloss"],
            "delta_logloss": (me["logloss"] - mb["logloss"])
            if mb["logloss"] is not None and me["logloss"] is not None else None,
            "baseline_brier": mb["brier"],
            "experimental_brier": me["brier"],
            "delta_brier": (me["brier"] - mb["brier"])
            if mb["brier"] is not None and me["brier"] is not None else None,
            "baseline_accuracy": mb["accuracy"],
            "experimental_accuracy": me["accuracy"],
            "delta_accuracy": (me["accuracy"] - mb["accuracy"])
            if mb["accuracy"] is not None and me["accuracy"] is not None else None,
            "baseline_ece": mb["calibration"],
            "experimental_ece": me["calibration"],
            "coverage": me["coverage"],
        })

    wins = [f for f in per_fold
            if f["delta_logloss"] is not None and f["delta_logloss"] < 0]
    losses = [f for f in per_fold
              if f["delta_logloss"] is not None and f["delta_logloss"] > 0]
    return {
        "folds": per_fold,
        "summary": {
            "n_folds": len(per_fold),
            "hl12_win_folds": len(wins),
            "hl12_loss_folds": len(losses),
            "pooled_delta_logloss": round(
                sum(f["delta_logloss"] for f in per_fold
                    if f["delta_logloss"] is not None) / len(per_fold), 6)
            if per_fold else None,
            # 最近两个 fold 的 Δ（时间序列末尾）
            "recent_folds_delta_logloss": [
                {"fold": f["fold"], "start": f["start"],
                 "delta_logloss": f["delta_logloss"]}
                for f in per_fold[-2:]],
        },
        "note": ("temporal robustness / nested-like promotion validation——"
                 "HL12 参数曾通过全量实验观察，非严格 untouched holdout"),
    }
