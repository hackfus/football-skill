"""
实验 CLI — baseline vs rolling/decayed Poisson A/B walk-forward（2026-08-16）

用法：
  python -m stage3_model.experiments.run_experiment [--out DIR] [--limit N]
                                                  [--competitions c1,c2]
                                                  [--quick]

行为：
  1. 用 production PoissonModel（cfg 参数）跑固定 walk-forward benchmark，
     保存 poisson_baseline_current.json（指标）+ 模型文件快照副本
  2. 实验版 RollingPoissonModel（不覆盖 production）：
       A1: rolling_seasons K=1
       A2: rolling_seasons K=2
       B : time_decay tau=365d
     全部同一比赛流（相同 (time, match_key) 序），coverage 单独报告
  3. 输出 comparison.json（Δ 表）+ 控制台表格 + 建议

约束：绝不写 production 模型文件/registry/config；market 数据仅诊断。
"""
import argparse
import json
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import DEFAULT_CONFIG
from ..main import load_matches
from ..poisson import PoissonModel
from .benchmark import (benchmark, compare, render_table, build_market_index)
from .poisson_rolling import (RollingPoissonModel, BASELINE_FULL,
                              BASELINE_ROLLING_SEASONS, BASELINE_TIME_DECAY)

logger = logging.getLogger(__name__)

# 代表性子集（A/B 同集合；组 = major/small/cups）
BENCHMARK_SET = {
    "major": ["36", "31", "8", "34", "11", "4", "21", "22", "26", "15", "25", "13"],
    "small": ["35", "37", "39", "33", "2", "5", "40", "17", "284", "1413"],
    "cups": ["90", "103", "89", "70", "263"],
}


def _build_poisson(cfg: dict) -> PoissonModel:
    """production 同参构造（与 build_poisson_model 一致）。"""
    return PoissonModel(window_size=cfg["poisson"]["window_size"],
                        lambda_floor=cfg["poisson"]["lambda_floor"],
                        max_goals=cfg["poisson"]["max_goals"],
                        shrink_k=cfg["poisson"].get("shrink_k", 3.0))


def _exp(mode: str, k: int = 2, tau: float = 365.0) -> RollingPoissonModel:
    return RollingPoissonModel(baseline_mode=mode,
                               baseline_window_seasons=k,
                               baseline_decay_tau_days=tau,
                               baseline_prior_games=25.0)


def _row(name: str, report: dict) -> dict:
    o = report["overall"]
    cal = o.get("calibration") or {}
    return {
        "name": name,
        "logloss": o.get("logloss"),
        "brier": o.get("brier"),
        "accuracy": o.get("accuracy"),
        "ece_home": (cal.get("home") or {}).get("ece"),
        "ece_draw": (cal.get("draw") or {}).get("ece"),
        "ece_away": (cal.get("away") or {}).get("ece"),
        "coverage": o.get("coverage"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="输出目录（默认 output/experiments/<ts>）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--competitions", default=None, help="逗号分隔，覆盖 BENCHMARK_SET")
    ap.add_argument("--quick", action="store_true", help="仅跑 baseline+A2（快速冒烟）")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["training_db_path"] = Path("data/training.db")
    cfg["football_db_path"] = Path("data/football.db")

    comps = None
    if args.competitions:
        comps = [c.strip() for c in args.competitions.split(",")]
    else:
        comps = [c for group in BENCHMARK_SET.values() for c in group]
    matches = load_matches(cfg, competitions=comps, limit=args.limit)
    logger.info("benchmark 比赛集: %d 场（%d 个联赛）", len(matches),
                len({m["competition_id"] for m in matches}))

    out = Path(args.out) if args.out else \
        Path("output/experiments") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    market_index = build_market_index(cfg["football_db_path"])

    # ── baseline ────────────────────────────────────────────
    t0 = time.perf_counter()
    base = benchmark(cfg, matches, _build_poisson(cfg), market_index)
    base["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out / "poisson_baseline_current.json").write_text(
        json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    # 模型文件快照（参考用途，不修改任何 production 产物）
    prod_path = Path("stage3_model/models/poisson_models.json")
    if prod_path.exists():
        shutil.copy2(prod_path, out / "poisson_baseline_current_model.json")
    logger.info("baseline 完成: logloss=%.4f acc=%.4f（%.0fs）",
                base["overall"].get("logloss"), base["overall"].get("accuracy"),
                base["elapsed_s"])

    # ── experimental ────────────────────────────────────────
    variants = [
        ("A1_rolling_k1", lambda: _exp(BASELINE_ROLLING_SEASONS, k=1)),
        ("A2_rolling_k2", lambda: _exp(BASELINE_ROLLING_SEASONS, k=2)),
        ("B_time_decay_365d", lambda: _exp(BASELINE_TIME_DECAY, tau=365.0)),
    ]
    if args.quick:
        variants = variants[1:2]
    reports = {"baseline": base}
    for name, factory in variants:
        t0 = time.perf_counter()
        rep = benchmark(cfg, matches, factory(), market_index)
        rep["elapsed_s"] = round(time.perf_counter() - t0, 1)
        reports[name] = rep
        (out / f"poisson_experimental_{name}.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("%s 完成: logloss=%.4f acc=%.4f（%.0fs）",
                    name, rep["overall"].get("logloss"),
                    rep["overall"].get("accuracy"), rep["elapsed_s"])

    # ── 对比报告 ────────────────────────────────────────────
    comparison = {"benchmark_set": BENCHMARK_SET, "n_matches": len(matches),
                  "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "deltas": {}}
    rows = [_row("baseline_current", base)]
    for name in ("A1_rolling_k1", "A2_rolling_k2", "B_time_decay_365d"):
        if name in reports:
            comparison["deltas"][name] = compare(base, reports[name])
            rows.append(_row(name, reports[name]))
    (out / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Poisson baseline vs experimental（相同 walk-forward 流） ===")
    print(render_table(rows))
    print(f"\n输出目录: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
