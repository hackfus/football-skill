"""
Stage 9 parity 校验（production exp_long_tail vs Experiment 8 HL12_FIXED_MASS10）

  python -m stage3_model.experiments.run_stage9_parity

1. 全量 62,029 场：production exp_long_tail 的 LogLoss/Brier/accuracy
   与 Exp8 raw artifact 对齐（1.044326... / 0.627901... / 0.469824...）
2. 全量 62,029 场：production 与实验类逐场（lam/prob）一致（rel 1e-9）
3. incremental == full replay（production）
4. save/load roundtrip 后预测一致

production 不 import experiments；本脚本是 experiments 侧引用 production。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

from stage3_model.config import DEFAULT_CONFIG
from stage3_model.main import load_matches
from stage3_model.poisson import PoissonModel, FORM_EXP_LONG_TAIL
from stage3_model.experiments.benchmark import walk_forward
from stage3_model.experiments.poisson_form import ExpFormPoissonModel
from stage3_model.experiments.run_experiment import BENCHMARK_SET

EXP8_ARTIFACT = Path("output/experiments/20260816_125614_8/8A_HL12_FIXED_MASS10.json")


def _fm10_prod():
    return PoissonModel(form_estimator=FORM_EXP_LONG_TAIL, form_half_life=12.0,
                        shrink_k=3.0, shrink_fixed_mass=10.0)


def _fm10_exp():
    return ExpFormPoissonModel(form_half_life=12.0, shrink_k=3.0,
                               shrink_fixed_mass=10.0)


def main() -> int:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg["training_db_path"] = Path("data/training.db")
    comps = [c for group in BENCHMARK_SET.values() for c in group]
    matches = load_matches(cfg, competitions=comps)
    print(f"parity 比赛集: {len(matches)} 场")

    # ── 1. metrics 对齐 Exp8 artifact ──────────────────────
    prod_recs = walk_forward(matches, _fm10_prod())
    from stage3_model.experiments.benchmark import metrics, logloss, brier, accuracy
    m = metrics(prod_recs)
    prev = json.loads(EXP8_ARTIFACT.read_text(encoding="utf-8"))["overall"]
    ok = True
    for key in ("logloss", "brier", "accuracy", "coverage"):
        delta = abs(m[key] - prev[key])
        print(f"  {key:<10} production={m[key]:.9f}  Exp8={prev[key]:.9f}  "
              f"Δ={delta:.3e}  {'✓' if delta < 1e-6 else '✗ FAIL'}")
        ok &= delta < 1e-6
    if not ok:
        print("PARITY FAILED: metrics 未对齐 Exp8 artifact")
        return 1

    # ── 2. 逐场一致（production vs 实验类） ─────────────────
    max_lam = max_prob = 0.0
    exp_recs = walk_forward(matches, _fm10_exp())
    for rp, re in zip(prod_recs, exp_recs):
        assert rp["match_key"] == re["match_key"]
        if rp["lam_home"] is None:
            continue
        max_lam = max(max_lam, abs(rp["lam_home"] - re["lam_home"]),
                      abs(rp["lam_away"] - re["lam_away"]))
        for k in range(3):
            max_prob = max(max_prob, abs(rp["p_1x2"][k] - re["p_1x2"][k]))
    print(f"  逐场 max|Δlam|={max_lam:.3e}  max|Δp_1x2|={max_prob:.3e}  "
          f"{'✓' if max_lam < 1e-9 and max_prob < 1e-9 else '✗ FAIL'}")
    assert max_lam < 1e-9 and max_prob < 1e-9

    # ── 3. incremental == full replay ───────────────────────
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    full = _fm10_prod()
    full.fit(matches)
    incr = _fm10_prod()
    incr.fit(matches[:40000])
    cursor = (incr.trained_until, incr.trained_last_key or "")
    incr.fit(matches[40000:], from_cursor=cursor)
    assert incr._exp_form == full._exp_form
    probe = {"competition_id": "36", "home_team_id": "27",
             "away_team_id": "29"}
    assert incr.lambdas(probe["competition_id"], probe["home_team_id"],
                        probe["away_team_id"]) == \
        full.lambdas(probe["competition_id"], probe["home_team_id"],
                     probe["away_team_id"])
    print("  incremental == full replay ✓（exp_form 状态逐位一致）")

    # ── 4. save/load roundtrip ──────────────────────────────
    p = tmp / "fm10_prod.json"
    full.save(p)
    loaded = PoissonModel.load(p)
    assert loaded._exp_form == full._exp_form
    assert loaded.lambdas(probe["competition_id"], probe["home_team_id"],
                          probe["away_team_id"]) == \
        full.lambdas(probe["competition_id"], probe["home_team_id"],
                     probe["away_team_id"])
    print("  save/load roundtrip ✓（预测一致）")
    print("\nPARITY PASSED: production exp_long_tail == Experiment 8 FM10")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
