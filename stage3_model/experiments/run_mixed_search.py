"""
Stage 11 — Mixed Elo / New Poisson weight search CLI（2026-08-16）

流程（selection/validation 严格分离）：
  1. 加载 Stage10 候选 Poisson（hash 校验）+ production Elo 工厂（同参）
  2. 62,029 场 benchmark 流 mixed walk-forward（predict-before-update）
  3. 按项目 backtest/validate split 切 development / validation
  4. development 上跑预定义 grid（0.0..1.0 step 0.1）→ LogLoss 选权
  5. validation 用冻结权重评价一次（不再调整）
  6. paired block bootstrap：best mixed vs Poisson-only / Elo-only
  7. 互补性诊断 + 与 current production champion（w=0.5）对比
  8. 写 CANDIDATE_CHAMPION metadata（validation status=pending）

用法：python -m stage3_model.experiments.run_mixed_search [--out DIR]
"""
import argparse
import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from stage3_model.config import DEFAULT_CONFIG
from stage3_model.main import load_matches
from stage3_model.model_factory import build_elo_model
from stage3_model.poisson import PoissonModel
from stage3_model.registry import get_champion
from stage3_model.experiments.mixed_search import (
    mixed_walk_forward, split_dev_val, weight_grid, select_weight,
    freeze_evaluate, complementarity, weight_metrics, loss_rows,
    paired_bootstrap)
from stage3_model.experiments.run_experiment import BENCHMARK_SET

CAND_DIR = PROJECT_ROOT / "stage3_model/models/candidates/20260816_133129_fm10"
PROD_MODEL_PATH = PROJECT_ROOT / "stage3_model/models/poisson_models.json"
ELO_PATH = PROJECT_ROOT / "stage3_model/models/elo_ratings.json"
REGISTRY_PATH = PROJECT_ROOT / "data/model_registry.db"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _elo_trained_until():
    """production Elo 模型文件的 trained_until（version 审计用）。"""
    import json as _json
    if not ELO_PATH.exists():
        return None
    try:
        return _json.loads(ELO_PATH.read_text(encoding="utf-8")).get("trained_until")
    except Exception:
        return None


def _load_candidate_poisson() -> tuple[PoissonModel, str]:
    """加载 Stage10 候选并校验 hash；返回 (参数模板, hash)。"""
    cand_path = CAND_DIR / "poisson_models.json"
    assert cand_path.exists(), f"Stage10 候选不存在: {cand_path}"
    model = PoissonModel.load(cand_path)
    assert model.form_estimator == "exp_long_tail"
    assert model.form_half_life == 12.0
    assert model.shrink_fixed_mass == 10.0
    assert model.shrink_k == 3.0
    meta = json.loads((CAND_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert _sha256(cand_path) == meta["model_sha256"], "候选文件 hash 与 metadata 不符"
    # walk-forward 需要全新状态（候选的已训状态与 benchmark 流重叠会造成
    # 未来泄漏）——用候选的冻结参数构建 estimator（同一实现同一定义）
    fresh = PoissonModel(
        window_size=model.window, lambda_floor=model.lambda_floor,
        max_goals=model.max_goals, shrink_k=model.shrink_k,
        form_estimator=model.form_estimator, form_half_life=model.form_half_life,
        shrink_fixed_mass=model.shrink_fixed_mass)
    return fresh, meta["model_sha256"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-bootstrap", action="store_true")
    ap.add_argument("--bootstrap-iter", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["training_db_path"] = PROJECT_ROOT / "data/training.db"

    # ── 基线 hash（审计） ──────────────────────────────────
    prod_hash = _sha256(PROD_MODEL_PATH)
    registry_hash = _sha256(REGISTRY_PATH)
    champion_before = get_champion(cfg["registry_db_path"]) \
        if Path(cfg["registry_db_path"]).exists() else None

    # ── 模型 parity 确认 ───────────────────────────────────
    elo = build_elo_model(cfg)          # production 工厂（draw_base=None 动态）
    pois, cand_hash = _load_candidate_poisson()
    logger.info("Elo: production 工厂同参（initial=%.0f K=%.0f home_adv=%.0f "
                "draw_base=%s 动态学习）", elo.initial, elo.k, elo.home_adv,
                elo.draw_base)
    logger.info("Poisson: Stage10 候选加载 ✓ hash=%s", cand_hash[:16])

    # ── benchmark 流 mixed walk-forward ─────────────────────
    comps = [c for g in BENCHMARK_SET.values() for c in g]
    matches = load_matches(cfg, competitions=comps, limit=args.limit)
    t0 = time.perf_counter()
    records = mixed_walk_forward(matches, elo, pois, weight_elo=0.5)
    logger.info("mixed walk-forward: %d 场（%.0fs）", len(records),
                time.perf_counter() - t0)

    # ── dev/val split（项目 backtest/validate 语义） ────────
    dev, val = split_dev_val(matches,
                             seasons=int(cfg["backtest"]["seasons"]),
                             holdout=int(cfg["backtest"]["exclude_latest_seasons"]))
    dev_keys = {r["match_key"] or r["time"] for r in dev}
    val_keys = {r["match_key"] or r["time"] for r in val}
    rec_dev = [r for r in records if (r["match_key"] or r["time"]) in dev_keys]
    rec_val = [r for r in records if (r["match_key"] or r["time"]) in val_keys]
    assert not (dev_keys & val_keys), "dev/val 重叠"
    logger.info("split: dev=%d val=%d（backtest 窗口 %d 赛季 + 最新 %d 赛季 holdout）",
                len(rec_dev), len(rec_val), cfg["backtest"]["seasons"],
                cfg["backtest"]["exclude_latest_seasons"])

    # ── grid（预定义，运行前固定） ──────────────────────────
    grid = weight_grid(cfg)
    out = Path(args.out) if args.out else \
        PROJECT_ROOT / "stage3_model/models/candidates" / \
        (datetime.now().strftime("%Y%m%d_%H%M%S") + "_mixed")
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.json").write_text(json.dumps(
        {"grid": grid, "note": "预定义 grid（backtest.weight_grid_step=0.1），"
                               "运行后不得修改",
         "mix_definition": "P_mix = w_elo*P_elo + (1-w_elo)*P_poisson_new"},
        ensure_ascii=False, indent=2), encoding="utf-8")

    # ── development 权重选择 ────────────────────────────────
    best_w, table = select_weight(rec_dev, grid)
    # 对照组：production champion 权重（仅 reference）
    champ_w = champion_before.get("weight_elo") if champion_before else None
    rows = []
    for w in grid:
        m = table[w]
        # P_mix = w·P_elo + (1−w)·P_poi → w=0=Poisson-only, w=1=Elo-only
        # （2026-08-16 审计修正：此前两列与 table[0.0]/table[1.0] 接反）
        d_elo = m["logloss"] - table[1.0]["logloss"] if m["logloss"] else None
        d_poi = m["logloss"] - table[0.0]["logloss"] if m["logloss"] else None
        ece = m.get("ece") or {}
        rows.append({"w_elo": w, "logloss": m["logloss"], "brier": m["brier"],
                     "accuracy": m["accuracy"],
                     "ece": {k: round(v, 6) for k, v in ece.items()},
                     "coverage": m["coverage"],
                     "d_ll_vs_elo_only": round(d_elo, 6) if d_elo is not None else None,
                     "d_ll_vs_poi_only": round(d_poi, 6) if d_poi is not None else None})
    logger.info("dev 最佳权重: w_elo=%.2f（LogLoss=%.6f）", best_w,
                table[best_w]["logloss"])

    # ── validation 冻结评价 ─────────────────────────────────
    val_best = freeze_evaluate(rec_val, best_w)
    val_poi = freeze_evaluate(rec_val, 1.0)
    val_elo = freeze_evaluate(rec_val, 0.0)
    champ_val = freeze_evaluate(rec_val, champ_w) if champ_w is not None else None

    # ── paired block bootstrap（dev，best mixed vs 两单模型） ──
    boot = {}
    if not args.skip_bootstrap:
        rows_mix = loss_rows(rec_dev, best_w)
        rows_poi = loss_rows(rec_dev, 1.0)
        rows_elo = loss_rows(rec_dev, 0.0)
        boot["best_mixed_vs_poisson_only"] = paired_bootstrap(
            rows_poi, rows_mix, n_iter=args.bootstrap_iter,
            seed=args.bootstrap_seed)
        boot["best_mixed_vs_elo_only"] = paired_bootstrap(
            rows_elo, rows_mix, n_iter=args.bootstrap_iter,
            seed=args.bootstrap_seed)
        boot["poisson_only_vs_elo_only"] = paired_bootstrap(
            rows_elo, rows_poi, n_iter=args.bootstrap_iter,
            seed=args.bootstrap_seed)

    # ── 互补性诊断（dev） ──────────────────────────────────
    comp_diag = complementarity(rec_dev)

    # ── CANDIDATE_CHAMPION metadata ─────────────────────────
    dev_time = (min(r["time"] for r in rec_dev), max(r["time"] for r in rec_dev)) \
        if rec_dev else (None, None)
    candidate = {
        "candidate_champion": True,
        "model_mode": "mixed" if 0 < best_w < 1 else
                      ("poisson_only" if best_w == 1.0 else "elo_only"),
        "w_elo": best_w,
        "poisson": {"model": "HL12_FIXED_MASS10", "path": str(CAND_DIR),
                    "hash": cand_hash, "trained_until": "2026-08-06 08:00"},
        "elo": {"algorithm": "production (draw_base=None dynamic)",
                "params": {"initial_rating": 1500, "k_factor": 20,
                           "home_advantage": 65},
                "model_path": str(ELO_PATH),
                "model_sha256": _sha256(ELO_PATH) if ELO_PATH.exists() else None,
                "trained_until": _elo_trained_until()},
        "selection": {"dataset": "benchmark 27 联赛流", "n_dev": len(rec_dev),
                      "time_range": list(dev_time),
                      "primary_metric": "logloss",
                      "dev_logloss": table[best_w]["logloss"],
                      "dev_brier": table[best_w]["brier"],
                      "dev_accuracy": table[best_w]["accuracy"]},
        "validation": {"status": "pending", "val_logloss": val_best["logloss"],
                       "val_brier": val_best["brier"],
                       "val_accuracy": val_best["accuracy"]},
        "production_champion_reference": {
            "model_id": champion_before["model_id"] if champion_before else None,
            "w_elo": champ_w,
            "val_logloss": champ_val["logloss"] if champ_val else None},
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (out / "candidate_champion.json").write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.json").write_text(json.dumps({
        "grid": grid, "best_w": best_w, "dev_table": rows,
        "val": {"best_mixed": val_best, "poisson_only": val_poi,
                "elo_only": val_elo, "champion_ref": champ_val},
        "bootstrap": boot, "complementarity": comp_diag,
        "n_dev": len(rec_dev), "n_val": len(rec_val),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 审计：production/registry 不变 ──────────────────────
    assert _sha256(PROD_MODEL_PATH) == prod_hash
    assert _sha256(REGISTRY_PATH) == registry_hash
    champion_after = get_champion(cfg["registry_db_path"]) \
        if Path(cfg["registry_db_path"]).exists() else None
    assert (champion_after or {}).get("model_id") == \
        (champion_before or {}).get("model_id")
    logger.info("production/registry/champion 未修改 ✓")

    print(f"\n输出目录: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
