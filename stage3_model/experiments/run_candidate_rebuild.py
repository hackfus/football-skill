"""
Stage 10 — Poisson candidate rebuild & artifact validation（2026-08-16）

用正式 production Poisson 代码构建 HL12_FIXED_MASS10 候选模型：

  form_estimator = exp_long_tail
  form_half_life = 12 matches
  shrink_fixed_mass = 10
  shrink_k = 3
  league baseline = full-history production baseline
  其余参数与 production config 一致

约束：
  - 候选写入 stage3_model/models/candidates/<ts>_fm10/（绝不覆盖 production）
  - 训练数据入口与正式流程相同（load_matches，全量，chronological）
  - 不修改 registry / champion / w_elo / 训练频率
  - 三层 parity：
      1. production 实现 vs Experiment8 FM10（62,029 场 benchmark ↔ raw artifact）
      2. pre-save vs post-load（新进程 reload 后预测一致）
      3. full replay vs persisted + incremental（同一 cutoff 状态逐位一致）
  - 新鲜度只审计不动作

用法：
  python -m stage3_model.experiments.run_candidate_rebuild [--out DIR] [--limit N]
"""
import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from stage3_model.config import DEFAULT_CONFIG
from stage3_model.main import load_matches, _current_dataset_version
from stage3_model.poisson import (PoissonModel, FORM_EXP_LONG_TAIL,
                                  SCHEMA_VERSION)
from stage3_model.experiments.benchmark import walk_forward, metrics
from stage3_model.experiments.run_experiment import BENCHMARK_SET

EXP8_ARTIFACT = PROJECT_ROOT / "output/experiments/20260816_125614_8" \
    / "8A_HL12_FIXED_MASS10.json"
PROD_MODEL_PATH = PROJECT_ROOT / "stage3_model/models/poisson_models.json"
REGISTRY_PATH = PROJECT_ROOT / "data/model_registry.db"
CONFIG_PATH = PROJECT_ROOT / "stage3_model/config.json"
CAND_ROOT = PROJECT_ROOT / "stage3_model/models/candidates"


def _build_candidate(cfg: dict) -> PoissonModel:
    """生产代码 + 冻结参数构造候选（与 production 其余参数一致）。"""
    return PoissonModel(
        window_size=cfg["poisson"]["window_size"],
        lambda_floor=cfg["poisson"]["lambda_floor"],
        max_goals=cfg["poisson"]["max_goals"],
        shrink_k=cfg["poisson"].get("shrink_k", 3.0),
        form_estimator=FORM_EXP_LONG_TAIL,
        form_half_life=12.0,
        shrink_fixed_mass=10.0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_reload(cand_dir: Path, probe: dict, expected_lam) -> None:
    """新进程 reload：预测与 pre-save 一致（parity 2）。"""
    code = (
        "import sys, json; sys.path.insert(0, '.');\n"
        "from stage3_model.poisson import PoissonModel;\n"
        f"m = PoissonModel.load(r'{cand_dir / 'poisson_models.json'}');\n"
        f"lam = m.lambdas({probe['competition_id']!r}, {probe['home_team_id']!r}, "
        f"{probe['away_team_id']!r});\n"
        "print(json.dumps(lam))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, cwd=str(PROJECT_ROOT), timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"reload 子进程失败: {out.stderr[:500]}")
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert abs(got[0] - expected_lam[0]) < 1e-9 and \
        abs(got[1] - expected_lam[1]) < 1e-9, f"reload 预测不一致: {got} vs {expected_lam}"
    logger.info("reload（新进程）预测与 pre-save 一致 ✓")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-benchmark", action="store_true",
                    help="跳过 62,029 场 benchmark（仅构建+parity 2/3）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["training_db_path"] = PROJECT_ROOT / "data/training.db"
    cfg["football_db_path"] = PROJECT_ROOT / "data/football.db"

    # ── 基线 hash（审计：production 不得被修改） ────────────
    prod_hash_before = _sha256(PROD_MODEL_PATH)
    registry_hash_before = _sha256(REGISTRY_PATH) if REGISTRY_PATH.exists() else None

    # ── 训练数据入口与正式流程相同 ──────────────────────────
    matches = load_matches(cfg, limit=args.limit)
    logger.info("训练数据: %d 场（与 production 相同入口/过滤/chronological 序）",
                len(matches))
    ds_ver = _current_dataset_version(cfg)

    # ── 候选训练（全量，从零） ──────────────────────────────
    t0 = time.perf_counter()
    cand = _build_candidate(cfg)
    cand.fit(matches)
    cand.trained_db_count = len(matches)
    cand.dataset_version = ds_ver
    train_s = round(time.perf_counter() - t0, 1)
    logger.info("候选训练完成: %d 场, trained_until=%s（%.0fs）",
                len(matches), cand.trained_until, train_s)

    # ── 输出目录 + metadata ─────────────────────────────────
    out = Path(args.out) if args.out else \
        CAND_ROOT / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_fm10")
    out.mkdir(parents=True, exist_ok=True)
    cand_path = out / "poisson_models.json"
    cand.save(cand_path)
    probe = {"competition_id": "36", "home_team_id": "27", "away_team_id": "29"}
    lam_pre = cand.lambdas(probe["competition_id"], probe["home_team_id"],
                           probe["away_team_id"])
    max_time = matches[-1]["time"] if matches else None
    metadata = {
        "candidate": "HL12_FIXED_MASS10",
        "schema_version": SCHEMA_VERSION,
        "form_estimator": FORM_EXP_LONG_TAIL,
        "form_half_life": cand.form_half_life,
        "shrink_fixed_mass": cand.shrink_fixed_mass,
        "shrink_k": cand.shrink_k,
        "window_size": cand.window,
        "lambda_floor": cand.lambda_floor,
        "max_goals": cand.max_goals,
        "league_baseline": "full-history production",
        "trained_until": cand.trained_until,
        "trained_at": cand.trained_at,
        "trained_db_count": cand.trained_db_count,
        "n_matches": len(matches),
        "n_competitions": len({m["competition_id"] for m in matches}),
        "dataset_version": ds_ver,
        "dataset_max_result_time": max_time,
        "config_fingerprint": _sha256(CONFIG_PATH)[:16],
        "model_sha256": _sha256(cand_path),
        "code_version": "stage10-20260816",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False,
                                                  indent=2), encoding="utf-8")
    logger.info("候选 artifact: %s", out)

    # ── 新鲜度审计（不改变策略） ────────────────────────────
    logger.info("新鲜度审计: candidate trained_until=%s, dataset max=%s"
                "（仅审计，不触发重训/重抓）", cand.trained_until, max_time)

    # ── parity 2：新进程 reload ─────────────────────────────
    _verify_reload(out, probe, lam_pre)

    # ── parity 3：full replay vs persisted + incremental ────
    if args.limit is None and len(matches) > 10000:
        cut = int(len(matches) * 0.9)
        incr = _build_candidate(cfg)
        incr.fit(matches[:cut])
        p_incr = out.parent / "_incr_parity.json"
        incr.save(p_incr)
        loaded = PoissonModel.load(p_incr)
        cursor = (loaded.trained_until, loaded.trained_last_key or "")
        loaded.fit(matches[cut:], from_cursor=cursor)
        assert loaded._exp_form == cand._exp_form, "incremental 状态不一致"
        for cid, comp in cand.comps.items():
            for attr in ("sum_home", "n_home", "sum_away", "n_away",
                         "sum_all", "n_all"):
                assert getattr(loaded.comps[cid], attr) == getattr(comp, attr)
        assert loaded.lambdas(*probe.values()) == lam_pre
        p_incr.unlink()
        logger.info("parity 3: full replay == persisted+incremental ✓")
    else:
        logger.info("parity 3: 跳过（limit 模式/数据不足）")

    # ── parity 1：62,029 场 benchmark vs Exp8 raw artifact ──
    if not args.skip_benchmark and args.limit is None:
        comps = [c for g in BENCHMARK_SET.values() for c in g]
        bm_matches = load_matches(cfg, competitions=comps)
        recs = walk_forward(bm_matches, _build_candidate(cfg))
        m = metrics(recs)
        prev = json.loads(EXP8_ARTIFACT.read_text(encoding="utf-8"))["overall"]
        ok = True
        for key in ("logloss", "brier", "accuracy", "coverage"):
            delta = abs(m[key] - prev[key])
            ok &= delta < 1e-6
            logger.info("benchmark parity %-10s production=%.9f Exp8=%.9f Δ=%.2e %s",
                        key, m[key], prev[key], delta, "✓" if delta < 1e-6 else "✗")
        assert ok, "benchmark 与 Exp8 artifact 未对齐"
        (out / "benchmark.json").write_text(
            json.dumps({"metrics": m, "exp8_artifact": prev},
                       ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 审计：production hash 不变 ──────────────────────────
    prod_hash_after = _sha256(PROD_MODEL_PATH)
    registry_hash_after = _sha256(REGISTRY_PATH) if REGISTRY_PATH.exists() else None
    assert prod_hash_after == prod_hash_before, "production 模型被修改！"
    assert registry_hash_after == registry_hash_before, "registry 被修改！"
    logger.info("production 模型 hash 未变 ✓；registry hash 未变 ✓")

    print(f"\n候选 artifact: {out}")
    print(f"  metadata: {out / 'metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
