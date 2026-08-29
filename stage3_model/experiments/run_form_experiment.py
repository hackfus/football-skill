"""
Team Form Sensitivity 实验 CLI（2026-08-16）

严格顺序（禁止先看结果再扩 grid）：
  6A window size（W10=baseline / W15 / W20）→ 保存
  6B shrink_k（K3=baseline / K5 / K8 / K12）→ 保存
  6C exponential team form（hard=baseline / HL5 / HL8 / HL12）→ 保存

固定约束：
  - league baseline = production full-history（6A/6B 直接用 production 类；
    6C 继承父类 lambdas，不触碰 baseline）
  - 与上一阶段完全相同的比赛集与 walk-forward 流（BENCHMARK_SET 同源）
  - 单变量；不搜 w_elo；不写 production
  - 指标 raw 精度（≥6 位小数），Δ 由 raw 相减；paired block bootstrap
    （competition-season block，固定 seed）给出 95% CI 与 P(Δ<0)

用法：
  python -m stage3_model.experiments.run_form_experiment [--out DIR] [--limit N]
"""
import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import DEFAULT_CONFIG
from ..main import load_matches
from ..poisson import PoissonModel
from .benchmark import benchmark, compare, render_table
from .poisson_form import ExpFormPoissonModel
from .run_experiment import BENCHMARK_SET

logger = logging.getLogger(__name__)


def _poisson(cfg: dict, window_size: Optional[int] = None,
             shrink_k: Optional[float] = None) -> PoissonModel:
    """production 同参构造（仅覆盖指定单变量）。"""
    return PoissonModel(
        window_size=window_size or cfg["poisson"]["window_size"],
        lambda_floor=cfg["poisson"]["lambda_floor"],
        max_goals=cfg["poisson"]["max_goals"],
        shrink_k=shrink_k if shrink_k is not None
        else cfg["poisson"].get("shrink_k", 3.0))


def _exp_form(cfg: dict, half_life: float) -> ExpFormPoissonModel:
    return ExpFormPoissonModel(
        window_size=cfg["poisson"]["window_size"],
        lambda_floor=cfg["poisson"]["lambda_floor"],
        max_goals=cfg["poisson"]["max_goals"],
        shrink_k=cfg["poisson"].get("shrink_k", 3.0),
        form_half_life=half_life)


def _run(cfg, matches, model, market_index):
    t0 = time.perf_counter()
    report, records = benchmark(cfg, matches, model, market_index,
                                return_records=True)
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return report, records


def _check_stream_identity(name, records, baseline_keys, baseline_mask):
    """A/B 公平性硬断言：同一比赛流 + 同一预测掩码。"""
    keys = [r["match_key"] or r["time"] for r in records]
    mask = [r["p_1x2"] is not None for r in records]
    assert keys == baseline_keys, f"{name}: 流顺序与 baseline 不一致"
    assert mask == baseline_mask, f"{name}: 预测掩码与 baseline 不一致（coverage 差异）"


def _variant_row(name, rep, diff, nd=6) -> dict:
    o = rep["overall"]
    cal = o.get("calibration") or {}
    b = (diff or {}).get("paired_block_bootstrap") or {}
    row = {
        "name": name,
        "logloss": o.get("logloss"),
        "brier": o.get("brier"),
        "accuracy": o.get("accuracy"),
        "ece_home": (cal.get("home") or {}).get("ece"),
        "ece_draw": (cal.get("draw") or {}).get("ece"),
        "ece_away": (cal.get("away") or {}).get("ece"),
        "coverage": o.get("coverage"),
        "delta_logloss": (diff or {}).get("overall", {}).get("logloss"),
        "delta_brier": (diff or {}).get("overall", {}).get("brier"),
        "ci95_d_logloss": b.get("ci95_d_logloss"),
        "ci95_d_brier": b.get("ci95_d_brier"),
        "p_d_ll_lt_0": b.get("p_d_logloss_lt_0"),
    }
    return row


def _print_rows(rows, nd=6):
    hdr = (f"{'name':<20}{'logloss':>12}{'brier':>11}{'acc':>9}"
           f"{'Δll':>11}{'CI_ll':>26}{'P<0':>7}")
    print(hdr)
    for r in rows:
        def f(v):
            return f"{v:>{10}.{nd}f}" if isinstance(v, float) else f"{'':>10}"
        ci = r.get("ci95_d_logloss")
        ci_s = f"[{ci[0]:.{nd}f},{ci[1]:.{nd}f}]" if ci else ""
        p = f"{r['p_d_ll_lt_0']:.3f}" if isinstance(r.get("p_d_ll_lt_0"), float) else ""
        print(f"{str(r['name']):<20}{f(r.get('logloss')):>12}{f(r.get('brier')):>11}"
              f"{f(r.get('accuracy')):>9}{f(r.get('delta_logloss')):>11}"
              f"{ci_s:>26}{p:>7}")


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
    logger.info("benchmark 比赛集: %d 场（%d 个联赛）——与上一阶段相同集合",
                len(matches), len({m["competition_id"] for m in matches}))

    from .benchmark import build_market_index
    market_index = build_market_index(cfg["football_db_path"])

    out = Path(args.out) if args.out else \
        Path("output/experiments") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_form")
    out.mkdir(parents=True, exist_ok=True)
    meta = {"benchmark_set": BENCHMARK_SET, "n_matches": len(matches),
            "bootstrap_iter": args.bootstrap_iter, "bootstrap_seed": args.bootstrap_seed,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")

    # ══ 6A：window size ══════════════════════════════════════
    logger.info("── Experiment 6A: window size ──")
    d6a = out / "6A_window"; d6a.mkdir(exist_ok=True)
    base_rep, base_rec = _run(cfg, matches, _poisson(cfg), market_index)
    baseline_keys = [r["match_key"] or r["time"] for r in base_rec]
    baseline_mask = [r["p_1x2"] is not None for r in base_rec]
    reports = {"W10_baseline": base_rep}
    recs = {"W10_baseline": base_rec}
    for w in (15, 20):
        name = f"W{w}"
        rep, rec = _run(cfg, matches, _poisson(cfg, window_size=w), market_index)
        _check_stream_identity(name, rec, baseline_keys, baseline_mask)
        reports[name] = rep; recs[name] = rec
    (d6a / "baseline_W10.json").write_text(json.dumps(base_rep, ensure_ascii=False),
                                           encoding="utf-8")
    diffs_6a = {}
    for name in ("W15", "W20"):
        d = compare(reports["W10_baseline"], reports[name], recs["W10_baseline"], recs[name])
        diffs_6a[name] = d
        (d6a / f"{name}.json").write_text(json.dumps(reports[name], ensure_ascii=False),
                                          encoding="utf-8")
        (d6a / f"comparison_{name}.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n== 6A: window size（Δ 相对 W10）==")
    _print_rows([_variant_row("W10_baseline", reports["W10_baseline"], None)] +
                [_variant_row(n, reports[n], diffs_6a[n]) for n in ("W15", "W20")])

    # ══ 6B：shrink_k ═════════════════════════════════════════
    logger.info("── Experiment 6B: shrink_k ──")
    d6b = out / "6B_shrink"; d6b.mkdir(exist_ok=True)
    reports_b = {"K3_baseline": base_rep}
    recs_b = {"K3_baseline": base_rec}
    for k in (5, 8, 12):
        name = f"K{k}"
        rep, rec = _run(cfg, matches, _poisson(cfg, shrink_k=float(k)), market_index)
        _check_stream_identity(name, rec, baseline_keys, baseline_mask)
        reports_b[name] = rep; recs_b[name] = rec
    diffs_6b = {}
    for name in ("K5", "K8", "K12"):
        d = compare(reports_b["K3_baseline"], reports_b[name], recs_b["K3_baseline"], recs_b[name])
        diffs_6b[name] = d
        (d6b / f"{name}.json").write_text(json.dumps(reports_b[name], ensure_ascii=False),
                                          encoding="utf-8")
        (d6b / f"comparison_{name}.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n== 6B: shrink_k（Δ 相对 K3）==")
    _print_rows([_variant_row("K3_baseline", reports_b["K3_baseline"], None)] +
                [_variant_row(n, reports_b[n], diffs_6b[n]) for n in ("K5", "K8", "K12")])

    # ══ 6C：exponential team form ════════════════════════════
    logger.info("── Experiment 6C: exponential team form ──")
    d6c = out / "6C_form"; d6c.mkdir(exist_ok=True)
    reports_c = {"hard_baseline": base_rep}
    recs_c = {"hard_baseline": base_rec}
    for hl in (5, 8, 12):
        name = f"HL{hl}"
        rep, rec = _run(cfg, matches, _exp_form(cfg, float(hl)), market_index)
        _check_stream_identity(name, rec, baseline_keys, baseline_mask)
        reports_c[name] = rep; recs_c[name] = rec
    diffs_6c = {}
    for name in ("HL5", "HL8", "HL12"):
        d = compare(reports_c["hard_baseline"], reports_c[name], recs_c["hard_baseline"], recs_c[name])
        diffs_6c[name] = d
        (d6c / f"{name}.json").write_text(json.dumps(reports_c[name], ensure_ascii=False),
                                          encoding="utf-8")
        (d6c / f"comparison_{name}.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n== 6C: exponential form（Δ 相对 hard baseline）==")
    _print_rows([_variant_row("hard_baseline", reports_c["hard_baseline"], None)] +
                [_variant_row(n, reports_c[n], diffs_6c[n]) for n in ("HL5", "HL8", "HL12")])

    print(f"\n输出目录: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
