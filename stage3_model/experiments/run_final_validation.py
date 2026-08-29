"""
Stage 12 — Frozen Mixed Champion Final Validation（2026-08-16）

只验证，禁止任何模型/权重修改：

  CURRENT PRODUCTION CHAMPION = production Elo + legacy Poisson + w=0.5
                               （registry model_id=29，现行 champion 配置）
  FROZEN CANDIDATE CHAMPION   = production Elo + Stage10 候选 Poisson
                               (HL12_FIXED_MASS10) + w=0.30（Stage 11 冻结）

流程：
  1. 验证开始前冻结双方 identity（hash/version/w_elo/config 指纹）→ identity.json
  2. 同一 benchmark 流分别 mixed walk-forward（predict-before-update）
  3. validation = 每联赛最新赛季（10,558 场，未被权重选择使用过）
  4. 双配置 metrics（overall / recent 2 赛季 / competition / major/small/cups /
     home-draw-away class / ECE）
  5. paired block bootstrap（candidate − current，competition-season block）
  6. 极端概率审计（max p>0.60/0.70/0.80、λ>3/3.5、market 诊断 n=0 如实报告）

用法：python -m stage3_model.experiments.run_final_validation [--out DIR]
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
    mixed_walk_forward, split_dev_val, weight_metrics, loss_rows,
    paired_bootstrap)
from stage3_model.experiments.run_experiment import BENCHMARK_SET

CAND_DIR = PROJECT_ROOT / "stage3_model/models/candidates/20260816_133129_fm10"
MIXED_DIR = PROJECT_ROOT / "stage3_model/models/candidates/20260816_134401_mixed"
PROD_MODEL_PATH = PROJECT_ROOT / "stage3_model/models/poisson_models.json"
ELO_PATH = PROJECT_ROOT / "stage3_model/models/elo_ratings.json"
CONFIG_PATH = PROJECT_ROOT / "stage3_model/config.json"
REGISTRY_PATH = PROJECT_ROOT / "data/model_registry.db"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _val_records(records: list[dict], val_keys: set) -> list[dict]:
    return [r for r in records if (r["match_key"] or r["time"]) in val_keys]


def _extreme_diagnostics(records: list[dict]) -> dict:
    """极端概率审计：max class prob 比例 + λ 极端（诊断，不参与选择）。"""
    probs = [r["p_mix"] for r in records if r["p_mix"] is not None]
    out = {}
    for thr in (0.60, 0.70, 0.80):
        out[f"pct_max_p_gt_{thr:.2f}"] = round(
            sum(1 for p in probs if max(p) > thr) / len(probs), 6) if probs else None
    lam_h = [r.get("lam_home") for r in records if r.get("lam_home") is not None]
    out["pct_lam_home_gt_3"] = round(sum(1 for x in lam_h if x > 3) / len(lam_h), 6) \
        if lam_h else None
    out["pct_lam_home_gt_3.5"] = round(sum(1 for x in lam_h if x > 3.5) / len(lam_h), 6) \
        if lam_h else None
    return out


def _class_metrics(records: list[dict], w: float) -> dict:
    """按真实结果类别（home/draw/away）的 LogLoss 与 accuracy。"""
    import math
    out = {}
    for cls, name in ((0, "home"), (1, "draw"), (2, "away")):
        sub = [r for r in records if r["result"] == cls and r["p_mix"] is not None]
        if not sub:
            out[name] = {"n": 0}
            continue
        ll = sum(-math.log(max(r["p_mix"][cls], 1e-12)) for r in sub) / len(sub)
        acc = sum(1 for r in sub
                  if max(range(3), key=lambda k: r["p_mix"][k]) == cls) / len(sub)
        out[name] = {"n": len(sub), "logloss": ll, "accuracy": acc}
    return out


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
    cfg["training_db_path"] = PROJECT_ROOT / "data/training.db"

    # ── 冻结 identity（validation 开始前记录，过程不得变化） ──
    champion = get_champion(cfg["registry_db_path"]) \
        if REGISTRY_PATH.exists() else None
    cand_meta = json.loads((CAND_DIR / "metadata.json").read_text(encoding="utf-8"))
    cand_cc = json.loads((MIXED_DIR / "candidate_champion.json")
                         .read_text(encoding="utf-8"))
    identity = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "current_production_champion": {
            "model_id": champion["model_id"] if champion else None,
            "version": champion["version"] if champion else None,
            "w_elo": champion["weight_elo"] if champion else None,
            "elo_sha256": champion["elo_sha256"] if champion else None,
            "poisson_sha256": champion["poisson_sha256"] if champion else None,
        },
        "frozen_candidate_champion": {
            "candidate": cand_cc["candidate_champion"],
            "w_elo": cand_cc["w_elo"],
            "poisson": {"model": "HL12_FIXED_MASS10",
                        "hash": cand_meta["model_sha256"],
                        "trained_until": cand_meta["trained_until"]},
            "elo": {"model_sha256": _sha256(ELO_PATH),
                    "trained_until": cand_cc["elo"].get("trained_until")},
            "selection": cand_cc["selection"],
        },
        "config_fingerprint": _sha256(CONFIG_PATH)[:16],
        "production_model_hash": _sha256(PROD_MODEL_PATH),
    }
    assert cand_cc["w_elo"] == 0.3
    assert identity["frozen_candidate_champion"]["poisson"]["hash"] == \
        cand_cc["poisson"]["hash"]

    # ── 双配置 walk-forward（同一流，predict-before-update） ──
    comps = [c for g in BENCHMARK_SET.values() for c in g]
    matches = load_matches(cfg, competitions=comps, limit=args.limit)

    def _legacy_poisson():
        return PoissonModel(window_size=cfg["poisson"]["window_size"],
                            lambda_floor=cfg["poisson"]["lambda_floor"],
                            max_goals=cfg["poisson"]["max_goals"],
                            shrink_k=cfg["poisson"].get("shrink_k", 3.0))

    def _new_poisson():
        m = PoissonModel.load(CAND_DIR / "poisson_models.json")
        return PoissonModel(window_size=m.window, lambda_floor=m.lambda_floor,
                            max_goals=m.max_goals, shrink_k=m.shrink_k,
                            form_estimator=m.form_estimator,
                            form_half_life=m.form_half_life,
                            shrink_fixed_mass=m.shrink_fixed_mass)

    w_current = float(champion["weight_elo"]) if champion else 0.5
    w_cand = 0.3
    t0 = time.perf_counter()
    recs_current = mixed_walk_forward(matches, build_elo_model(cfg),
                                      _legacy_poisson(), w_current)
    recs_cand = mixed_walk_forward(matches, build_elo_model(cfg),
                                   _new_poisson(), w_cand)
    logger.info("双配置 walk-forward 完成（%.0fs）", time.perf_counter() - t0)

    # ── validation split（最新赛季/联赛，未用于选择） ────────
    dev, val = split_dev_val(matches,
                             seasons=int(cfg["backtest"]["seasons"]),
                             holdout=int(cfg["backtest"]["exclude_latest_seasons"]))
    val_keys = {m["match_key"] or m["time"] for m in val}
    v_current = _val_records(recs_current, val_keys)
    v_cand = _val_records(recs_cand, val_keys)
    assert len(v_current) == len(v_cand) == len(val)
    logger.info("validation: %d 场（最新赛季/联赛 holdout）", len(v_current))

    m_current = weight_metrics(v_current, w_current)
    m_cand = weight_metrics(v_cand, w_cand)

    # ── paired block bootstrap（candidate − current，交集） ──
    rows_c = {r["match_key"]: r for r in loss_rows(v_current, w_current)}
    rows_k = {r["match_key"]: r for r in loss_rows(v_cand, w_cand)}
    common = sorted(set(rows_c) & set(rows_k))
    boot = paired_bootstrap([rows_c[k] for k in common],
                            [rows_k[k] for k in common],
                            n_iter=args.bootstrap_iter, seed=args.bootstrap_seed)

    # ── 分组指标 ────────────────────────────────────────────
    def _by(matches_, recs, w):
        keys = {m["match_key"] or m["time"] for m in matches_}
        return [r for r in recs if (r["match_key"] or r["time"]) in keys]

    major = set(str(x) for x in cfg["backtest"]["competitions"])
    groups = {"major": [], "small": [], "cups": []}
    by_comp = {}
    by_season = {}
    for m in val:
        g = "cups" if (m.get("route") or "") == "cups" else \
            ("major" if m["competition_id"] in major else "small")
        groups[g].append(m)
        by_comp.setdefault(m["competition_id"], []).append(m)
        by_season.setdefault(str(m.get("season") or ""), []).append(m)
    group_metrics = {g: {"current": weight_metrics(_by(v, recs_current, w_current), w_current),
                         "candidate": weight_metrics(_by(v, recs_cand, w_cand), w_cand)}
                     for g, v in groups.items()}
    comp_metrics = {cid: {"current": weight_metrics(_by(v, recs_current, w_current), w_current),
                          "candidate": weight_metrics(_by(v, recs_cand, w_cand), w_cand)}
                    for cid, v in by_comp.items()}
    season_metrics = {s: {"current": weight_metrics(_by(v, recs_current, w_current), w_current),
                          "candidate": weight_metrics(_by(v, recs_cand, w_cand), w_cand)}
                      for s, v in by_season.items()}
    # recent 2 赛季（val + 前一赛季）作为 recent period 补充
    recent2_keys = set()
    by_comp_all = {}
    for m in matches:
        by_comp_all.setdefault(m["competition_id"], []).append(m)
    for cid, ms in by_comp_all.items():
        seasons = sorted({m["season"] for m in ms})
        recent2_keys |= {(m["match_key"] or m["time"]) for m in ms
                         if m["season"] in seasons[-2:]}
    r2_current = [r for r in recs_current if (r["match_key"] or r["time"]) in recent2_keys]
    r2_cand = [r for r in recs_cand if (r["match_key"] or r["time"]) in recent2_keys]
    recent2_metrics = {"current": weight_metrics(r2_current, w_current),
                       "candidate": weight_metrics(r2_cand, w_cand)}

    # ── class-level + 极端诊断 + market ─────────────────────
    class_metrics = {"current": _class_metrics(v_current, w_current),
                     "candidate": _class_metrics(v_cand, w_cand)}
    extreme = {"current": _extreme_diagnostics(v_current),
               "candidate": _extreme_diagnostics(v_cand)}
    market = {"n_matches_with_market": 0,
              "note": "训练库 match_id 未回填，与 football.db 无交集 → 诊断不可用，"
                      "不伪造（模型比较只使用赛果）"}

    # ── 输出 ────────────────────────────────────────────────
    out = Path(args.out) if args.out else \
        PROJECT_ROOT / "stage3_model/models/candidates" / \
        (datetime.now().strftime("%Y%m%d_%H%M%S") + "_final_validation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "identity.json").write_text(json.dumps(identity, ensure_ascii=False,
                                                  indent=2), encoding="utf-8")
    report = {
        "n_val": len(v_current),
        "w_current": w_current, "w_candidate": w_cand,
        "overall": {"current": m_current, "candidate": m_cand},
        "paired_block_bootstrap": boot,
        "recent_2_seasons": recent2_metrics,
        "by_season": season_metrics,
        "by_group": group_metrics,
        "by_competition": comp_metrics,
        "class_metrics": class_metrics,
        "extreme_diagnostics": extreme,
        "market_diagnostic": market,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (out / "final_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 打印摘要 ────────────────────────────────────────────
    print("\n=== Stage 12 最终验证（validation=%d 场，frozen） ===" % len(v_current))
    print(f"{'':<14}{'current(w=%.1f)':<20}{'candidate(w=%.1f)':<20}{'Δ'}" % (w_current, w_cand))
    for k in ("logloss", "brier", "accuracy"):
        c, kd = m_current[k], m_cand[k]
        d = (kd - c) if c is not None and kd is not None else None
        print(f"{k:<14}{c if c is None else round(c,6):<20}"
              f"{kd if kd is None else round(kd,6):<20}"
              f"{'' if d is None else round(d,6)}")
    b = boot
    print(f"\npaired bootstrap: ΔLogLoss={b['mean_d_logloss']:+.6f} "
          f"CI={[round(x,6) for x in b['ci95_d_logloss']]} P<0={b['p_d_logloss_lt_0']:.3f}")
    print(f"                   ΔBrier  ={b['mean_d_brier']:+.6f} "
          f"CI={[round(x,6) for x in b['ci95_d_brier']]}")
    print(f"\n输出目录: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
