"""
Experiment 8 CLI — Final Form Estimator Gate（2026-08-16）

5 个 estimator 在同一 62,029 场流上的最终 gate：
  8A-0 W10_EQUAL_MASS10     = production（逐预测一致）
  8A-1 EXP12_TRUNC10_MASS10 = 最近 ≤10 场 + 指数权重（hl=12）+ mass=min(10,L)
                              —— weighting-shape 纯隔离（support/mass 与 W10 相同）
  8A-2 HL12_FIXED_MASS10    = 完整历史指数 + mass=min(10,L)（与 Exp7 逐位一致）
  8A-3 HL12_CURRENT         = 完整历史指数 + mass=Σw（与 Exp7 逐位一致）
  8A-4 W20_K3               = 已有 reference，不改

直接配对（candidate − reference，Δ<0 = candidate better）：
  D1 EXP12_TRUNC10 vs W10        → within-10 weighting
  D2 HL12_FM10 vs EXP12_TRUNC10  → long-tail support
  D3 HL12_CURRENT vs HL12_FM10   → shrink-mass（最重要）
  全部 paired block bootstrap（competition-season, seed=42, 2000）

Temporal：与 Exp7 相同 6 folds（2021..2026 partial），
  FM10 vs W10 / CURRENT vs W10 / CURRENT vs FM10 逐 fold。

用法：python -m stage3_model.experiments.run_experiment_8 [--out DIR]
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
                        strength_diagnostics, lambda_diagnostics)
from .poisson_form import ExpFormPoissonModel
from .run_experiment import BENCHMARK_SET
from .temporal import run_temporal_validation

logger = logging.getLogger(__name__)

# Experiment 7 产物（逐位一致校验参考）
EXP7_DIR = Path("output/experiments/20260816_123835_7ab")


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


def _hl12(cfg, fixed_mass=None, max_history=None):
    return ExpFormPoissonModel(window_size=cfg["poisson"]["window_size"],
                               lambda_floor=cfg["poisson"]["lambda_floor"],
                               max_goals=cfg["poisson"]["max_goals"],
                               shrink_k=cfg["poisson"].get("shrink_k", 3.0),
                               form_half_life=12.0,
                               shrink_fixed_mass=fixed_mass,
                               form_max_history=max_history)


def _check_bit_identical(name, report, prev_json: Path):
    if not prev_json.exists():
        logger.warning("%s: Exp7 产物不存在（跳过）", name)
        return
    prev = json.loads(prev_json.read_text(encoding="utf-8"))
    for key in ("logloss", "brier", "accuracy", "coverage"):
        a, b = report["overall"][key], prev["overall"][key]
        assert a == b, f"{name} 与 Exp7 不一致: {key} {a} != {b}"
    logger.info("%s: 与 Exp7 metric 逐位一致 ✓", name)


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
    logger.info("benchmark 比赛集: %d 场", len(matches))
    market_index = build_market_index(cfg["football_db_path"])

    out = Path(args.out) if args.out else \
        Path("output/experiments") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_8")
    out.mkdir(parents=True, exist_ok=True)

    # ══ 5 estimators ════════════════════════════════════════
    estimators = {
        "W10_EQUAL_MASS10": lambda: _w10(cfg),
        "EXP12_TRUNC10_MASS10": lambda: _hl12(cfg, fixed_mass=10.0, max_history=10),
        "HL12_FIXED_MASS10": lambda: _hl12(cfg, fixed_mass=10.0),
        "HL12_CURRENT": lambda: _hl12(cfg),
        "W20_K3": lambda: _w20(cfg),
    }
    reports, records = {}, {}
    baseline_keys = baseline_mask = None
    for name, factory in estimators.items():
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
        (out / f"8A_{name}.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("8A %s: logloss=%.6f（%.0fs）", name,
                    rep["overall"]["logloss"], rep["elapsed_s"])

    # 逐位一致性（8A-0 vs production；8A-2/8A-3 vs Exp7）
    _check_bit_identical("HL12_FIXED_MASS10", reports["HL12_FIXED_MASS10"],
                         EXP7_DIR / "7A_HL12_FIXED_MASS10.json")
    _check_bit_identical("HL12_CURRENT", reports["HL12_CURRENT"],
                         EXP7_DIR / "7A_HL12_CURRENT.json")

    # ══ 直接配对（candidate − reference） ══════════════════
    pairs = [
        ("EXP12_TRUNC10_MASS10", "W10_EQUAL_MASS10", "D1_within10_weighting"),
        ("HL12_FIXED_MASS10", "EXP12_TRUNC10_MASS10", "D2_longtail_support"),
        ("HL12_CURRENT", "HL12_FIXED_MASS10", "D3_shrink_mass"),
        ("HL12_CURRENT", "W10_EQUAL_MASS10", "D0_current_vs_w10"),
    ]
    comparisons = {}
    for cand, ref, tag in pairs:
        d = compare(reports[ref], reports[cand], records[ref], records[cand])
        comparisons[tag] = d
        (out / f"direct_{tag}.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

    def _fmt_ci(d):
        b = d.get("paired_block_bootstrap") or {}
        ci = b.get("ci95_d_logloss")
        return f"[{ci[0]:.6f},{ci[1]:.6f}]" if ci else "n/a"

    print("\n=== Experiment 8: 5 estimators ===")
    rows = []
    for name in ("W10_EQUAL_MASS10", "EXP12_TRUNC10_MASS10",
                 "HL12_FIXED_MASS10", "HL12_CURRENT", "W20_K3"):
        o = reports[name]["overall"]
        cal = o["calibration"]
        rows.append({"name": name, "logloss": o["logloss"], "brier": o["brier"],
                     "accuracy": o["accuracy"],
                     "ece_home": cal["home"]["ece"], "ece_draw": cal["draw"]["ece"],
                     "ece_away": cal["away"]["ece"], "coverage": o["coverage"]})
    print(render_table(rows))

    print("\n=== Direct paired comparisons（Δ = candidate − reference，Δ<0 更优）===")
    for cand, ref, tag in pairs:
        d = comparisons[tag]
        o = d["overall"]
        b = d["paired_block_bootstrap"]
        print(f"{tag:<22} {cand:<24} vs {ref:<22} "
              f"Δll={o['logloss']:+.6f} CI={_fmt_ci(d)} P<0={b['p_d_logloss_lt_0']:.3f} "
              f"Δbr={o['brier']:+.6f} Δacc={o['accuracy']:+.6f} "
              f"Δece(h/d/a)=({o['ece.home']:+.4f}/{o['ece.draw']:+.4f}/{o['ece.away']:+.4f})")

    # ══ sanity（最终两候选） ════════════════════════════════
    sanity = {}
    for name in ("HL12_FIXED_MASS10", "HL12_CURRENT"):
        d = reports[name]["diagnostics"]
        st = d["strength"]["atk_home"]
        lh = d["lambda"]["lam_home"]
        sanity[name] = {
            "strength_atk_home": {k: st[k] for k in
                                  ("mean_abs_dev", "std", "median_abs_dev",
                                   "pct_abs_dev_gt_0.25", "pct_gt_2.0")},
            "lambda_home": {k: lh[k] for k in ("pct_gt_3", "pct_gt_3.5", "max")},
        }
    (out / "sanity.json").write_text(json.dumps(sanity, ensure_ascii=False,
                                                indent=2), encoding="utf-8")

    # ══ Temporal（与 Exp7 相同 6 folds；3 组配对） ══════════
    temporal = {}
    for name, factories in (
        ("fm10_vs_w10", {"W10": lambda: _w10(cfg),
                         "FM10": lambda: _hl12(cfg, fixed_mass=10.0)}),
        ("current_vs_w10", {"W10": lambda: _w10(cfg),
                            "CURRENT": lambda: _hl12(cfg)}),
        ("current_vs_fm10", {"FM10": lambda: _hl12(cfg, fixed_mass=10.0),
                             "CURRENT": lambda: _hl12(cfg)}),
    ):
        temporal[name] = run_temporal_validation(matches, factories=factories)
    (out / "temporal.json").write_text(json.dumps(temporal, ensure_ascii=False,
                                                  indent=2), encoding="utf-8")

    print("\n=== Temporal folds（与 Exp7 相同 6 个时期） ===")
    for key, tv in temporal.items():
        s = tv["summary"]
        print(f"{key:<18} win/loss={s['hl12_win_folds']}/{s['hl12_loss_folds']} "
              f"(共 {s['n_folds']}) recent Δll="
              f"{[round(x['delta_logloss'], 6) if x['delta_logloss'] is not None else None for x in s['recent_folds_delta_logloss']]}")

    print(f"\n输出目录: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
