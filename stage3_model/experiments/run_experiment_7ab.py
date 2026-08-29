"""
Experiment 7A/7B CLI（2026-08-16）

7A：HL12 改善来源拆解（同一 62,029 场流）：
  7A-0 W10_K3（production 逐预测一致）
  7A-1 HL12_CURRENT（冻结：half_life=12, n_eff=Σw, k=3；与上一阶段逐位一致）
  7A-2 HL12_FIXED_MASS10（加权均值同 HL12，shrink mass=min(10, 历史场次)）
  7A-3 W20_K3（上一阶段定义不变）
  + strength 偏差诊断 / W10-实验强度相关 / sum_w & ESS_Kish / λ 极端归因

7B：promotion-grade temporal outer validation（W10 vs frozen HL12）

用法：
  python -m stage3_model.experiments.run_experiment_7ab [--out DIR] [--limit N]
"""
import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from ..config import DEFAULT_CONFIG
from ..main import load_matches
from ..poisson import PoissonModel
from .benchmark import (benchmark, compare, render_table, build_market_index,
                        strength_correlation, form_usage_diagnostics,
                        extreme_lambda_attribution)
from .poisson_form import ExpFormPoissonModel
from .run_experiment import BENCHMARK_SET
from .temporal import run_temporal_validation

logger = logging.getLogger(__name__)

# 上一阶段产物（HL12 逐位一致校验参考）
PREV_PHASE_DIR = Path("output/experiments/20260816_120625_form")


def _w10(cfg):
    return PoissonModel(window_size=cfg["poisson"]["window_size"],
                        lambda_floor=cfg["poisson"]["lambda_floor"],
                        max_goals=cfg["poisson"]["max_goals"],
                        shrink_k=cfg["poisson"].get("shrink_k", 3.0))


def _w20(cfg):
    return PoissonModel(window_size=20,
                        lambda_floor=cfg["poisson"]["lambda_floor"],
                        max_goals=cfg["poisson"]["max_goals"],
                        shrink_k=cfg["poisson"].get("shrink_k", 3.0))


def _hl12(cfg, fixed_mass=None):
    return ExpFormPoissonModel(window_size=cfg["poisson"]["window_size"],
                               lambda_floor=cfg["poisson"]["lambda_floor"],
                               max_goals=cfg["poisson"]["max_goals"],
                               shrink_k=cfg["poisson"].get("shrink_k", 3.0),
                               form_half_life=12.0,
                               shrink_fixed_mass=fixed_mass)


def _check_prev_consistency(name, report, prev_json: Path, field="overall"):
    """与上一阶段保存的输出逐位一致（metric 级 raw 值）。"""
    if not prev_json.exists():
        logger.warning("%s: 上一阶段产物不存在 %s（跳过一致性校验）", name, prev_json)
        return
    prev = json.loads(prev_json.read_text(encoding="utf-8"))
    for key in ("logloss", "brier", "accuracy", "coverage"):
        a, b = report[field][key], prev[field][key]
        assert a == b, f"{name} 与上一阶段不一致: {key} {a} != {b}"
    lh = report["diagnostics"]["lambda"]["lam_home"]
    plh = prev["diagnostics"]["lambda"]["lam_home"]
    assert lh["pct_gt_3.5"] == plh["pct_gt_3.5"], f"{name} λ 诊断漂移"
    logger.info("%s: 与上一阶段 metric 逐位一致 ✓", name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bootstrap-iter", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["training_db_path"] = Path("data/training.db")
    cfg["football_db_path"] = Path("data/football.db")

    comps = [c for group in BENCHMARK_SET.values() for c in group]
    matches = load_matches(cfg, competitions=comps, limit=args.limit)
    logger.info("benchmark 比赛集: %d 场（与上一阶段相同集合）", len(matches))
    market_index = build_market_index(cfg["football_db_path"])

    out = Path(args.out) if args.out else \
        Path("output/experiments") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_7ab")
    out.mkdir(parents=True, exist_ok=True)

    # ══ 7A：attribution variants ════════════════════════════
    variants = {
        "W10_K3": lambda: _w10(cfg),
        "W20_K3": lambda: _w20(cfg),
        "HL12_FIXED_MASS10": lambda: _hl12(cfg, fixed_mass=10.0),
        "HL12_CURRENT": lambda: _hl12(cfg),
    }
    reports, records = {}, {}
    baseline_keys = baseline_mask = None
    for name, factory in variants.items():
        t0 = time.perf_counter()
        rep, rec = benchmark(cfg, matches, factory(), market_index,
                             return_records=True)
        rep["elapsed_s"] = round(time.perf_counter() - t0, 1)
        reports[name], records[name] = rep, rec
        keys = [r["match_key"] or r["time"] for r in rec]
        mask = [r["p_1x2"] is not None for r in rec]
        if baseline_keys is None:
            baseline_keys, baseline_mask = keys, mask
        else:
            assert keys == baseline_keys, f"{name}: 流身份不一致"
            assert mask == baseline_mask, f"{name}: 预测掩码不一致"
        (out / f"7A_{name}.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("7A %s 完成: logloss=%.6f（%.0fs）", name,
                    rep["overall"]["logloss"], rep["elapsed_s"])

    # 逐位一致性校验（7A-0 vs 上一阶段 baseline；7A-1 vs 上一阶段 HL12）
    _check_prev_consistency("W10_K3", reports["W10_K3"],
                            PREV_PHASE_DIR / "6A_window/baseline_W10.json")
    _check_prev_consistency("HL12_CURRENT", reports["HL12_CURRENT"],
                            PREV_PHASE_DIR / "6C_form/HL12.json")

    # 对比表（vs W10_K3，含 paired block bootstrap）
    comparisons = {}
    for name in ("W20_K3", "HL12_FIXED_MASS10", "HL12_CURRENT"):
        d = compare(reports["W10_K3"], reports[name],
                    records["W10_K3"], records[name])
        comparisons[name] = d
        (out / f"comparison_{name}.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    # strength 相关 + form 用量 + 极端归因
    extra = {
        "strength_correlation_vs_w10": {
            name: strength_correlation(records["W10_K3"], records[name])
            for name in ("W20_K3", "HL12_FIXED_MASS10", "HL12_CURRENT")},
        "form_usage_hl12_current": form_usage_diagnostics(records["HL12_CURRENT"]),
        "extreme_lambda_attribution": {
            name: extreme_lambda_attribution(records["W10_K3"], records[name])
            for name in ("W20_K3", "HL12_FIXED_MASS10", "HL12_CURRENT")},
    }
    (out / "attribution_diagnostics.json").write_text(
        json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 7A: attribution（Δ 相对 W10_K3，raw 6 位） ===")
    rows = []
    for name in ("W10_K3", "W20_K3", "HL12_FIXED_MASS10", "HL12_CURRENT"):
        o = reports[name]["overall"]
        cal = o["calibration"]
        b = (comparisons.get(name) or {}).get("paired_block_bootstrap") or {}
        rows.append({
            "name": name, "logloss": o["logloss"], "brier": o["brier"],
            "accuracy": o["accuracy"],
            "ece_home": cal["home"]["ece"], "ece_draw": cal["draw"]["ece"],
            "ece_away": cal["away"]["ece"], "coverage": o["coverage"],
            "delta_logloss": (comparisons.get(name) or {}).get("overall", {}).get("logloss"),
            "ci95_d_logloss": b.get("ci95_d_logloss"),
            "p_d_ll_lt_0": b.get("p_d_logloss_lt_0"),
        })
    print(render_table(rows))

    # ══ 7B：temporal outer validation（W10 vs frozen HL12）═══
    logger.info("── 7B: temporal outer validation ──")
    tv = run_temporal_validation(
        matches,
        factories={"W10_K3": lambda: _w10(cfg), "HL12_CURRENT": lambda: _hl12(cfg)})
    (out / "temporal_validation.json").write_text(
        json.dumps(tv, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 7B: temporal outer folds（W10 vs HL12_CURRENT） ===")
    print(f"{'fold':<6}{'period':<24}{'n_hist':>8}{'n_test':>8}{'ll_base':>11}"
          f"{'ll_hl12':>11}{'Δll':>11}{'Δbr':>10}{'Δacc':>9}{'hl12_wins':>9}")
    for f in tv["folds"]:
        win = "✓" if (f["delta_logloss"] is not None and f["delta_logloss"] < 0) else "✗"
        def g(v):
            return f"{v:>11.6f}" if isinstance(v, float) else f"{'':>11}"
        print(f"{f['fold']:<6}{f['start'][:10] + '..':<24}{f['n_history']:>8}"
              f"{f['n_test']:>8}{g(f['baseline_logloss']):>11}"
              f"{g(f['experimental_logloss']):>11}{g(f['delta_logloss']):>11}"
              f"{g(f['delta_brier']):>10}{g(f['delta_accuracy']):>9}{win:>9}")
    s = tv["summary"]
    print(f"\nHL12 win/loss folds: {s['hl12_win_folds']}/{s['hl12_loss_folds']} "
          f"(共 {s['n_folds']})；recent folds Δll: "
          f"{[x['delta_logloss'] for x in s['recent_folds_delta_logloss']]}")

    print(f"\n输出目录: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
