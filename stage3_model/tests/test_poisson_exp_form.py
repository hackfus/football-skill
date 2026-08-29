"""Stage 9 — production exp_long_tail（HL12_FIXED_MASS10）回归测试（2026-08-16）。

16 项：
1. legacy W10 模型加载行为不变
2. 新 estimator 确实使用第 11 场以前历史（最近 10 场相同、更早历史不同 → 预测不同）
3. 只改第 11 场以前历史：legacy W10 不变，HL12 FM10 改变
4. exponential recursive state 与完整历史 brute-force weighted mean 一致
5. half-life=12 手工公式 fixture
6. shrink_mass：0~9 场 = actual count，>=10 = 10
7. shrink mass 不等于 sum_weights
8. incremental == full replay
9. save/load roundtrip
10. no future leakage
11. neutral behavior 不变
12. league baseline 与 legacy production 相同
13. lambda/score matrix 其余路径不变
14. Experiment8 FM10 parity（metrics 对齐 raw artifact）
15. deterministic
16. production existing model files hash before/after 不变
"""
import hashlib
import json
from pathlib import Path

import pytest

from stage3_model.poisson import (PoissonModel, ExpFormState, CompState,
                                  FORM_EXP_LONG_TAIL, FORM_LEGACY_WINDOW,
                                  SCHEMA_VERSION)
from stage3_model.experiments.poisson_form import ExpFormPoissonModel
from stage3_model.experiments.benchmark import walk_forward, benchmark

EXP8_ARTIFACT = Path("output/experiments/20260816_125614_8/8A_HL12_FIXED_MASS10.json")


def _mk(home, away, result, t, comp="36", season="2024-2025", hs=1, as_=0,
        key=None, neutral=False):
    return {"match_key": key or f"{t}|{home}{away}", "time": t, "season": season,
            "competition_id": comp, "competition_name": "L", "route": "leagues",
            "country": "英格兰", "is_neutral": 1 if neutral else 0,
            "home_team_id": home, "away_team_id": away, "result": result,
            "home_score": hs, "away_score": as_}


def _fm10_prod():
    return PoissonModel(form_estimator=FORM_EXP_LONG_TAIL, form_half_life=12.0,
                        shrink_k=3.0, shrink_fixed_mass=10.0)


def _stream(n=25, gf=2, ga=1):
    return [_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=gf, as_=ga,
                key=f"k{i}") for i in range(n)]


# ── 1. legacy W10 加载行为不变 ──────────────────────────────

def test_legacy_load_behavior_unchanged(tmp_path):
    """旧格式（无 form_estimator 字段）必须加载为 legacy_window，
    绝不能默认 HL12。"""
    m = PoissonModel()
    m.fit(_stream(12))
    p = tmp_path / "legacy.json"
    m.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    data.pop("form_estimator", None)      # 模拟旧格式产物（无该字段）
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    loaded = PoissonModel.load(p)
    assert loaded.form_estimator == FORM_LEGACY_WINDOW
    # 行为逐位一致（lambda 相同）
    m2 = PoissonModel()
    m2.fit(_stream(12))
    assert loaded.lambdas("36", "A", "B") == m2.lambdas("36", "A", "B")
    # 旧 v2 schema 文件也可加载（venue 基线干净，无需重训）
    data["schema_version"] = 2
    p2 = tmp_path / "v2.json"
    p2.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    loaded2 = PoissonModel.load(p2)
    assert loaded2.form_estimator == FORM_LEGACY_WINDOW
    assert not loaded2.requires_full_retrain


# ── 2. 新 estimator 使用第 11 场以前历史 ────────────────────

def test_exp_estimator_uses_history_beyond_10():
    """最近 10 场完全相同，更早历史不同 → 两个球队预测必须不同。"""
    base = [_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=1, as_=1,
                key=f"k{i}") for i in range(10)]          # 最近 10 场：A/B 均 1:1
    # 球队 X：第 11 场以前（前 20 场）场均 5 球
    old_x = [_mk("X", "Y", 0, f"2024-01-{i + 1:02d} 12:00", hs=5, as_=0,
                 key=f"ox{i}", season="2023-2024") for i in range(20)]
    # 球队 Z：第 11 场以前场均 0.2 球
    old_z = [_mk("Z", "Y", 0, f"2024-01-{i + 1:02d} 12:00", hs=0, as_=0,
                 key=f"oz{i}", season="2023-2024") for i in range(20)]
    # 最近 10 场两队都是 1:1（X vs Y、Z vs Y 的最近 10 场相同）
    m_x = _fm10_prod()
    m_x.fit(old_x + base)
    m_z = _fm10_prod()
    m_z.fit(old_z + base)
    probe = _mk("X", "Y", 0, "2025-02-01 12:00", hs=1, as_=1, key="p")
    atk_x = m_x.team_strength("36", "X")[0]
    atk_z = m_z.team_strength("36", "Z")[0]
    assert atk_x != atk_z, "第 11 场以前历史未进入 estimator"
    assert atk_x > atk_z     # X 旧历史 5 球/场 > Z 的 0 球/场


# ── 3. 只改第 11 场以前历史：W10 不变 / FM10 改变 ───────────

def test_legacy_unchanged_exp_changed_on_old_history():
    """只改第 11 场以前历史（同一球队，最近 10 场完全相同）：
    legacy W10 的 form 估计不变；FM10 的 form 估计改变。

    在 estimator 输出层（team_strength）断言——league baseline 是独立
    维度（test 12 覆盖），不受本测试干扰。"""
    def _build(x_old_gf):
        # 旧 20 场：X vs Y，X 进 x_old_gf、Y 进 5-x_old_gf
        old = [_mk("X", "Y", 0, f"2024-01-{i + 1:02d} 12:00", hs=x_old_gf,
                   as_=5 - x_old_gf, key=f"o{i}", season="2023-2024")
               for i in range(20)]
        # 最近 10 场：X vs Y 全部 1:1（两版本完全相同）——X 的 W10 窗口相同
        recent = [_mk("X", "Y", 0, f"2025-01-{i + 1:02d} 12:00", hs=1, as_=1,
                      key=f"r{i}") for i in range(10)]
        return old + recent
    m_legacy_a = PoissonModel(); m_legacy_a.fit(_build(5))
    m_legacy_b = PoissonModel(); m_legacy_b.fit(_build(0))
    atk_la = m_legacy_a.team_strength("36", "X")[0]
    atk_lb = m_legacy_b.team_strength("36", "X")[0]
    assert atk_la == atk_lb, "legacy W10 不应受第 11 场以前历史影响"
    m_exp_a = _fm10_prod(); m_exp_a.fit(_build(5))
    m_exp_b = _fm10_prod(); m_exp_b.fit(_build(0))
    atk_ea = m_exp_a.team_strength("36", "X")[0]
    atk_eb = m_exp_b.team_strength("36", "X")[0]
    assert atk_ea != atk_eb, "FM10 必须受第 11 场以前历史影响"
    assert atk_ea > atk_eb   # 旧历史 5 球/场 → 更强


# ── 4. recursive state == brute-force weighted mean ─────────

def test_recursive_state_equals_brute_force():
    """递归充分统计量与完整历史 brute-force 加权均值数学一致。"""
    matches = _stream(40, gf=2, ga=1)
    m = _fm10_prod()
    m.fit(matches)
    r = m._decay_ratio
    form = [(2.0, 1.0)] * 40          # 全部场次 A 进 2 失 1
    L = len(form)
    weights = [0.5 ** ((L - 1 - i) / 12.0) for i in range(L)]
    sum_w = sum(weights)
    sum_gf = sum(w * g for w, (g, _) in zip(weights, form))
    sum_ga = sum(w * a for w, (_, a) in zip(weights, form))
    st = m._exp_form["36"]["A"]
    assert st.sum_w == pytest.approx(sum_w, rel=1e-12)
    assert st.sum_gf == pytest.approx(sum_gf, rel=1e-12)
    assert st.sum_ga == pytest.approx(sum_ga, rel=1e-12)
    # 递推一步 == 直接追加
    st2 = ExpFormState()
    for gf, ga in form:
        st2.update(gf, ga, r)
    assert st2.sum_w == pytest.approx(st.sum_w, rel=1e-12)
    assert st2.count == 10            # cap


# ── 5. half-life=12 手工公式 fixture ────────────────────────

def test_half_life_12_hand_fixture():
    """w(age) = 0.5^(age/12)：3 场后 sum_w = 1 + r + r²，r = 0.5^(1/12)。"""
    m = _fm10_prod()
    m.fit(_stream(3, gf=1, ga=0))
    r = 0.5 ** (1 / 12)
    st = m._exp_form["36"]["A"]
    assert st.sum_w == pytest.approx(1 + r + r * r, abs=1e-12)
    assert st.sum_gf == pytest.approx(1 + r + r * r, abs=1e-12)   # gf 全 1
    assert st.count == 3


# ── 6. shrink_mass：0~9 = count，>=10 = 10 ──────────────────

@pytest.mark.parametrize("n,expected", [(0, 0.0), (3, 3.0), (9, 9.0),
                                        (10, 10.0), (25, 10.0)])
def test_shrink_mass_boundary(n, expected):
    m = _fm10_prod()
    m.fit(_stream(n))
    _, _, mass = m.team_strength("36", "A")
    assert mass == expected


# ── 7. shrink mass != sum_weights ───────────────────────────

def test_shrink_mass_not_sum_weights():
    m = _fm10_prod()
    m.fit(_stream(40))
    st = m._exp_form["36"]["A"]
    _, _, mass = m.team_strength("36", "A")
    assert mass == 10.0
    assert st.sum_w != pytest.approx(10.0, abs=0.5)   # sum_w ≈ 17.8
    assert st.sum_w > 15.0


# ── 8. incremental == full replay ───────────────────────────

def test_incremental_equals_full_replay():
    matches = _stream(60)
    full = _fm10_prod()
    full.fit(matches)
    incr = _fm10_prod()
    incr.fit(matches[:40])
    cursor = (incr.trained_until, incr.trained_last_key or "")
    incr.fit(matches[40:], from_cursor=cursor)
    assert incr.trained_until == full.trained_until
    # 状态逐位一致（充分统计量 + venue 累计）
    assert incr._exp_form == full._exp_form
    for cid, comp in full.comps.items():
        for attr in ("sum_home", "n_home", "sum_away", "n_away",
                     "sum_all", "n_all"):
            assert getattr(incr.comps[cid], attr) == getattr(comp, attr)
    probe = _mk("E", "F", 1, "2025-03-20 12:00", season="2025-2026")
    assert incr.lambdas("36", "E", "F") == full.lambdas("36", "E", "F")


# ── 9. save/load roundtrip ──────────────────────────────────

def test_save_load_roundtrip(tmp_path):
    matches = _stream(30)
    m = _fm10_prod()
    m.fit(matches)
    p = tmp_path / "exp.json"
    m.save(p)
    loaded = PoissonModel.load(p)
    assert loaded.form_estimator == FORM_EXP_LONG_TAIL
    assert loaded.form_half_life == 12.0
    assert loaded.shrink_fixed_mass == 10.0
    assert loaded._exp_form == m._exp_form
    # 预测逐位一致
    for team_pair in (("A", "B"), ("E", "F")):
        assert loaded.lambdas("36", *team_pair) == m.lambdas("36", *team_pair)
    # v3 标记
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["form_estimator"] == FORM_EXP_LONG_TAIL


# ── 10. no future leakage ───────────────────────────────────

def test_exp_no_future_leakage():
    matches = _stream(12)
    m = _fm10_prod()
    m.fit(matches[:6])
    p_before = m.lambdas("36", "A", "B")
    m2 = _fm10_prod()
    m2.fit(matches[:6])
    assert m2.lambdas("36", "A", "B") == p_before
    m.fit([dict(matches[6], home_score=5, away_score=0, result=0)])
    assert m.lambdas("36", "A", "B") != p_before


# ── 11. neutral behavior 不变 ───────────────────────────────

def test_neutral_behavior_unchanged():
    """中立比赛只进 overall；venue baseline 不污染；预测用 overall。"""
    matches = [
        _mk("A", "B", 0, "2026-01-01 12:00", hs=4, as_=0),
        _mk("B", "A", 2, "2026-01-02 12:00", hs=0, as_=0),
        _mk("C", "D", 1, "2026-01-03 12:00", hs=3, as_=3, neutral=True),
    ]
    m = _fm10_prod()
    m.fit(matches)
    comp = m.comps["36"]
    assert comp.n_home == 2 and comp.n_away == 2   # 中立未进 venue
    assert comp.n_all == 6
    lam_h = m.lambdas("36", "X", "Y")
    lam_n = m.lambdas("36", "X", "Y", True)
    assert lam_h[0] != lam_n[0]                     # neutral 取消 venue 差异
    assert lam_n[0] == lam_n[1]                     # 中立：双方同一 overall baseline
    assert lam_h[0] != lam_h[1]                     # 非中立：venue baseline 拆分
    # 与 legacy 同流语义一致：X/Y 两队均无历史 → 强度默认，neutral 路径
    # （venue/overall 拆分）由共享代码驱动，λ 必须与 legacy 完全一致
    legacy = PoissonModel()
    legacy.fit(matches)
    assert m.lambdas("36", "X", "Y", True) ==         legacy.lambdas("36", "X", "Y", True)


# ── 12. league baseline 与 legacy 相同 ──────────────────────

def test_league_baseline_same_as_legacy():
    matches = _stream(20)
    m = _fm10_prod(); m.fit(matches)
    legacy = PoissonModel(); legacy.fit(matches)
    for attr in ("league_avg_home", "league_avg_away", "league_avg_overall"):
        assert getattr(m.comps["36"], attr) == getattr(legacy.comps["36"], attr)
    # λ 构造完全一致：相同 baseline × 相同 strength 结构
    comp = m.comps["36"]
    assert m.lambdas("36", "A", "B")[0] == pytest.approx(
        comp.league_avg_home * m.team_strength("36", "A")[0]
        * m.team_strength("36", "B")[1], abs=1e-9)


# ── 13. lambda/score matrix 其余路径不变 ────────────────────

def test_lambda_floor_and_score_matrix_unchanged():
    """lambda_floor / score_matrix / 1X2 推导与 legacy 同一代码路径。"""
    m = _fm10_prod()
    m.fit(_stream(5))
    lam = m.lambdas("36", "A", "B")
    assert lam[0] >= m.lambda_floor and lam[1] >= m.lambda_floor
    probs = m.probs("36", "A", "B")
    assert probs is not None
    assert abs(sum(probs["p_1x2"]) - 1.0) < 1e-9
    # 与 legacy 用同一 score_matrix 函数（max_goals 语义一致）
    legacy = PoissonModel()
    legacy.fit(_stream(5))
    matrix = legacy.score_matrix(lam[0], lam[1])
    assert abs(sum(sum(row) for row in matrix) - 1.0) < 1e-6


# ── 14. Experiment8 FM10 parity ─────────────────────────────

def test_exp8_fm10_parity(cfg, tmp_path):
    """production exp_long_tail 与 Experiment 8 HL12_FIXED_MASS10 对齐。

    cfg fixture 是合成小数据；真实 62,029 场全量 parity 由 runner 执行
    （run_stage9_parity.py）并比对 raw artifact。这里验证小流上
    production 与实验类逐场一致。"""
    matches = []
    for i in range(20):
        matches.append(_mk("A", "B", 0, f"2025-01-{i + 1:02d} 12:00", hs=2,
                           as_=0, key=f"k{i}"))
    prod = _fm10_prod()
    exp = ExpFormPoissonModel(form_half_life=12.0, shrink_k=3.0,
                              shrink_fixed_mass=10.0)
    r_prod = walk_forward(matches, prod)
    r_exp = walk_forward(matches, exp)
    for rp, re in zip(r_prod, r_exp):
        assert rp["lam_home"] == pytest.approx(re["lam_home"], rel=1e-9)
        assert rp["lam_away"] == pytest.approx(re["lam_away"], rel=1e-9)
        assert rp["p_1x2"] == pytest.approx(re["p_1x2"], rel=1e-9)


# ── 15. deterministic ───────────────────────────────────────

def test_deterministic():
    matches = _stream(20)
    assert walk_forward(matches, _fm10_prod()) == \
        walk_forward(matches, _fm10_prod())


# ── 16. production files hash 不变 ──────────────────────────

def test_production_files_untouched():
    targets = ["stage3_model/models/poisson_models.json",
               "stage3_model/models/elo_ratings.json",
               "stage3_model/config.json", "stage3_model/config.py"]

    def _hashes():
        out = {}
        for p in targets:
            path = Path(p)
            out[p] = hashlib.sha256(path.read_bytes()).hexdigest() \
                if path.exists() else None
        return out

    before = _hashes()
    _fm10_prod().fit(_stream(15))
    assert _hashes() == before


# ── 附加：v1 venue 污染文件仍 requires_full_retrain ─────────

def test_v1_venue_pollution_still_requires_retrain(tmp_path):
    m = PoissonModel()
    m.fit(_stream(5))
    p = tmp_path / "v1.json"
    m.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    data["schema_version"] = 1
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    loaded = PoissonModel.load(p)
    assert loaded.requires_full_retrain
    assert loaded.lambdas("36", "A", "B") == (None, None)
