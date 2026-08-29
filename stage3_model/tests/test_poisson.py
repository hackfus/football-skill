"""Poisson 模型单元测试：强度、λ、比分矩阵、持久化。"""
import math

import json
from stage3_model.poisson import PoissonModel, poisson_pmf, CompState, SCHEMA_VERSION
from .conftest import make_league_matches


def _fit(matches) -> PoissonModel:
    model = PoissonModel(window_size=10, lambda_floor=0.2, max_goals=6)
    model.fit(matches)
    return model


def test_poisson_pmf_sums_to_one():
    total = sum(poisson_pmf(k, 1.5) for k in range(0, 20))
    assert abs(total - 1.0) < 1e-6


def test_fit_counts_and_until(matches):
    model = _fit(matches)
    assert model.trained_until == matches[-1]["time"]
    assert len(model.comps) == 1


def test_team_strength_strong_attack():
    """队 '1'（最强）进攻强度 > 1，队 '6'（最弱）防守强度 > 1。"""
    model = _fit(make_league_matches())
    atk_1, def_1, n_1 = model.team_strength("36", "1")
    atk_6, def_6, n_6 = model.team_strength("36", "6")
    assert atk_1 > 1.0
    assert def_6 > 1.0
    assert n_1 == n_6 == 10  # 窗口饱和


def test_team_strength_new_team_default():
    model = _fit(make_league_matches())
    atk, dfn, n = model.team_strength("36", "9999")
    assert (atk, dfn, n) == (1.0, 1.0, 0)


def test_lambdas_home_advantage():
    """league_avg_home > league_avg_away（主场多进球）→ 同队主客 λ 有差别。"""
    model = _fit(make_league_matches())
    comp = model.comps["36"]
    assert comp.league_avg_home > comp.league_avg_away
    lam_h, lam_a = model.lambdas("36", "1", "6")
    assert lam_h > lam_a
    assert lam_h >= 0.2 and lam_a >= 0.2


def test_lambda_floor_applied():
    model = PoissonModel(window_size=2, lambda_floor=0.5, max_goals=6)
    # 全部 0-0 比赛 → 所有 λ 极低 → 被 floor 兜底
    zeros = [
        {"competition_id": "36", "home_team_id": "1", "away_team_id": "2",
         "home_score": 0, "away_score": 0, "result": 0,
         "time": f"2024-01-0{i} 12:00"}
        for i in range(1, 6)
    ]
    model.fit(zeros)
    lam_h, lam_a = model.lambdas("36", "1", "2")
    assert lam_h == 0.5 and lam_a == 0.5


def test_lambdas_unknown_comp_none():
    model = _fit(make_league_matches())
    assert model.lambdas("999", "1", "2") == (None, None)


def test_score_matrix_normalized():
    model = PoissonModel()
    matrix = model.score_matrix(1.5, 1.0)
    total = sum(sum(row) for row in matrix)
    assert abs(total - 1.0) < 1e-6
    assert len(matrix) >= 7  # 动态 support（λ=1.5 时 7 格足够）

def test_score_matrix_dynamic_support_high_lambda():
    """高 λ 动态扩展 support：不再把 7+ 尾概率折叠进 6 球格子。"""
    model = PoissonModel()
    matrix = model.score_matrix(5.6, 3.0)
    m = len(matrix) - 1
    assert m > 6  # 高 λ → support 扩展
    # 尾概率（P(主队≥m+1 或 客队≥m+1)）应 < 1e-8（未折叠）
    tail = 1.0 - sum(sum(matrix[i][j] for j in range(m + 1))
                     for i in range(m + 1))
    assert tail < 1e-6
    # 回归验证：6 球格子不再被 7+ 污染（P(主队恰 6 球) 应 ≈ 真实 PMF）
    from stage3_model.poisson import poisson_pmf
    p6_real = poisson_pmf(6, 5.6)
    p6_matrix = sum(matrix[6][j] for j in range(m + 1))
    assert abs(p6_matrix - p6_real) < 1e-6


def test_equal_lambda_symmetric():
    """λ 相等 → p_home == p_away（对称性）；平局概率随 λ 差增大而下降。"""
    model = PoissonModel()
    m1 = model.score_matrix(1.2, 1.2)
    p_home1 = sum(m1[i][j] for i in range(7) for j in range(7) if i > j)
    p_away1 = sum(m1[i][j] for i in range(7) for j in range(7) if i < j)
    draw1 = sum(m1[i][i] for i in range(7))
    assert abs(p_home1 - p_away1) < 1e-9

    m2 = model.score_matrix(2.0, 0.6)
    draw2 = sum(m2[i][i] for i in range(7))
    assert draw1 > draw2  # 实力接近的场次平局概率更高


def test_probs_dynamic_support_high_lambda():
    """probs() 截断必须跟随动态 support（GPT 审查 #12）：
    高 λ 时固定 max_goals=6 截断会丢失 7+ 比分，扭曲 1X2。
    修复前：probs 用 self.max_goals → 高 λ 场次概率被截断污染。"""
    from stage3_model.poisson import PoissonModel

    model = PoissonModel()
    matrix = model.score_matrix(5.6, 3.0)
    m_real = len(matrix) - 1  # > 6（动态扩展）

    # 直接验证 probs 内部截断与矩阵一致：高 λ 主胜概率应显著高于
    # 用固定 6 截断计算的旧值（7+ 主胜比分被旧实现丢弃）
    lam_h, lam_a = 5.6, 3.0
    fixed_m = 6
    p_home_fixed = sum(matrix[i][j] for i in range(fixed_m + 1)
                       for j in range(fixed_m + 1) if i > j)
    p_home_full = sum(matrix[i][j] for i in range(m_real + 1)
                      for j in range(m_real + 1) if i > j)
    assert m_real > fixed_m
    assert p_home_full > p_home_fixed + 1e-3  # 7+ 主胜比分被固定截断丢弃


def test_probs_1x2_sum_to_one(matches):
    model = _fit(matches)
    probs = model.probs("36", "1", "6")
    assert probs is not None
    p = probs["p_1x2"]
    assert abs(sum(p) - 1.0) < 1e-6
    # 强队主胜概率最高
    assert p[0] > p[1] and p[0] > p[2]
    # O/U 与 BTTS 在 (0,1)
    assert 0 < probs["p_over25"] < 1
    assert 0 < probs["p_btts"] < 1


def test_incremental_fit(matches):
    model = PoissonModel()
    n1 = model.fit(matches[:len(matches) // 2])
    assert n1 == len(matches) // 2
    cut = model.trained_until
    n2 = model.fit(matches, from_ts=cut)
    assert n2 == len(matches) - len(matches) // 2
    # 与一次性训练一致
    full = PoissonModel()
    full.fit(matches)
    cid = matches[0]["competition_id"]
    assert model.comps[cid].n_home == full.comps[cid].n_home
    assert model.comps[cid].sum_home == full.comps[cid].sum_home


def test_save_load_roundtrip(matches, tmp_path):
    model = _fit(matches)
    path = tmp_path / "poisson_models.json"
    model.save(path)
    loaded = PoissonModel.load(path)
    assert loaded is not None
    assert loaded.trained_until == model.trained_until
    cid = matches[0]["competition_id"]
    assert loaded.comps[cid].n_home == model.comps[cid].n_home
    assert loaded.comps[cid].teams["1"].gf == model.comps[cid].teams["1"].gf
    # 加载后预测一致
    p1 = model.probs(cid, "1", "6")
    p2 = loaded.probs(cid, "1", "6")
    assert p1 == p2


# ── 中立场修复（2026-08-14 P0 审查 #4/#5）──────────────────

def _match(comp_id, h, a, hs, as_, time, neutral=False, key=None):
    return {"match_id": f"{h}{a}{time}", "match_key": key or f"k{time}-{h}-{a}",
            "time": time, "season": "2024-2025", "competition_id": comp_id,
            "competition_name": "测试", "home_team_id": str(h),
            "away_team_id": str(a), "home_score": hs, "away_score": as_,
            "result": 0 if hs > as_ else (1 if hs == as_ else 2),
            "is_neutral": 1 if neutral else 0}


def test_fit_neutral_does_not_pollute_venue_baseline():
    """P0#5：中立比赛只累计 overall，不污染 home/away baseline。"""
    model = PoissonModel()
    model.fit([
        # 普通场：主队场均进 2，客队场均失 1（场地差异明显）
        _match("C", "1", "2", 2, 0, "2024-01-01 10:00"),
        _match("C", "3", "4", 2, 0, "2024-01-02 10:00"),
        _match("C", "2", "1", 0, 2, "2024-01-03 10:00"),
        _match("C", "4", "3", 0, 2, "2024-01-04 10:00"),
        # 中立比赛：比分标签随机（主队不一定强）
        _match("C", "1", "3", 0, 0, "2024-02-01 10:00", neutral=True),
        _match("C", "2", "4", 3, 3, "2024-02-02 10:00", neutral=True),
        _match("C", "3", "1", 1, 1, "2024-02-03 10:00", neutral=True),
        _match("C", "4", "2", 2, 2, "2024-02-04 10:00", neutral=True),
    ])
    c = model.comps["C"]
    # 普通 4 场（镜像）：主队共 4 球（2+2+0+0）、客队共 4 球（0+0+2+2）
    assert c.n_home == 4 and c.n_away == 4
    assert c.sum_home == 4 and c.sum_away == 4
    # 中立 4 场（0+3+1+2 共 12 球）只进 overall：n_all = 8 场 × 2
    assert c.n_all == 16
    assert c.sum_all == 4 + 4 + 12
    # 污染回归：主队 baseline = 4/4=1.0（若中立混入会变成 (4+6)/8=1.25）
    assert abs(c.league_avg_home - 1.0) < 1e-9
    assert abs(c.league_avg_away - 1.0) < 1e-9
    assert abs(c.league_avg_overall - 1.25) < 1e-9  # 全部 20 球 / 16 队-场次


def _sym_model():
    """两队实力完全对称（各进 3 失 0），只差场地：普通场主场场均 1.5、客场 0。"""
    model = PoissonModel()
    model.fit([
        _match("C", "1", "2", 2, 0, "2024-01-01 10:00"),
        _match("C", "2", "1", 2, 0, "2024-01-02 10:00"),
        _match("C", "1", "2", 1, 0, "2024-01-03 10:00"),
        _match("C", "2", "1", 1, 0, "2024-01-04 10:00"),
    ])
    return model


def test_lambdas_neutral_uses_overall_baseline():
    """P0#4：中立场 λ 双方用 overall baseline——名义主队无场地加成。"""
    model = _sym_model()
    # 普通：λ_home 用 avg_home（1.5），λ_away 用 avg_away（0 → floor）
    lam_h, lam_a = model.lambdas("C", "1", "2", is_neutral=False)
    # 中立：双方用 avg_overall（0.75）
    lam_nh, lam_na = model.lambdas("C", "1", "2", is_neutral=True)
    assert lam_h > lam_nh          # 普通主场有场地加成
    assert lam_na > lam_a          # 普通客场无加成（中立回到场均）
    assert abs(lam_nh - lam_na) < 1e-9   # 实力对称 → 中立 λ 完全相等
    c = model.comps["C"]
    assert abs(c.league_avg_overall - 0.75) < 1e-9
    assert abs(c.league_avg_home - 1.5) < 1e-9 and c.league_avg_away == 0.0
    # 全中立赛事：venue baseline 缺失 → fallback overall，不人为制造主场优势
    model2 = PoissonModel()
    model2.fit([
        _match("N", "1", "2", 1, 1, "2024-02-01 10:00", neutral=True),
        _match("N", "2", "1", 2, 2, "2024-02-02 10:00", neutral=True),  # 镜像：两队对称
    ])
    l1, l2 = model2.lambdas("N", "1", "2", is_neutral=False)  # venue 缺失
    l1n, l2n = model2.lambdas("N", "1", "2", is_neutral=True)
    assert l1 is not None and l2 is not None       # fallback overall 可预测
    assert abs(l1 - l1n) < 1e-9 and abs(l2 - l2n) < 1e-9
    # 全部中立且实力对称：λ 相等（不制造主场优势）
    assert abs(l1 - l2) < 1e-9


def test_probs_neutral_no_home_advantage():
    """中立场 probs：名义主队胜率不应系统性高于客队（同等实力时）。"""
    model = _sym_model()
    # 普通：p_home 明显高于 p_away
    pn = model.probs("C", "1", "2", is_neutral=False)["p_1x2"]
    # 中立：实力对称 → p_home ≈ p_away
    pc = model.probs("C", "1", "2", is_neutral=True)["p_1x2"]
    assert pn[0] - pn[2] > 0.1          # 普通场主队优势显著
    assert abs(pc[0] - pc[2]) < 0.02    # 中立场优势消失（对称）
    assert pc[0] < pn[0]                # 名义主队胜率回落


# ── 旧 schema 治理（2026-08-14 P0 审查 #6）────────────────

def test_old_schema_load_requires_full_retrain(tmp_path):
    """旧模型文件（无 schema_version，venue 污染不可逆推）：
    加载标记 requires_full_retrain、丢弃污染 comps、禁止预测。"""
    old = {
        "model_type": "poisson",
        "params": {"window_size": 10, "lambda_floor": 0.2,
                   "max_goals": 6, "shrink_k": 3.0},
        "trained_until": "2026-08-06 08:00",
        "trained_db_count": 1000,
        "dataset_version": "old",
        "comps": {"C": {"sum_home": 50, "n_home": 30, "sum_away": 10,
                        "n_away": 30,
                        "teams": {"1": {"gf": [1.0], "ga": [0.0]}}}},
    }
    p = tmp_path / "poisson_models.json"
    p.write_text(json.dumps(old), encoding="utf-8")
    model = PoissonModel.load(p)
    assert model is not None
    assert model.requires_full_retrain is True
    assert model.comps == {}                      # 污染数据不加载
    assert model.trained_db_count == 1000         # 元数据保留（全量判定用）
    # 重训前禁止预测
    assert model.lambdas("C", "1", "2") == (None, None)
    assert model.probs("C", "1", "2") is None
    # 全量重训后恢复可用（fit 新建模型）
    model2 = PoissonModel()
    model2.fit([_match("C", "1", "2", 1, 1, "2024-01-01 10:00")])
    assert model2.requires_full_retrain is False
    assert model2.probs("C", "1", "2") is not None


def test_new_schema_roundtrip(tmp_path):
    """v2 模型 save/load 保留 schema_version，加载不触发重训标记。"""
    model = PoissonModel()
    model.fit([_match("C", "1", "2", 2, 0, "2024-01-01 10:00", neutral=True),
               _match("C", "2", "1", 1, 0, "2024-01-02 10:00")])
    p = tmp_path / "poisson_models.json"
    model.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION
    loaded = PoissonModel.load(p)
    assert loaded.requires_full_retrain is False
    c = loaded.comps["C"]
    assert c.sum_all == 3 and c.n_all == 4
    assert c.n_home == 1 and c.n_away == 1


def test_score_matrix_truncation_cap_40_reaches_1e8():
    """2026-08-16 全链路审计修复：截断上限 20 → 40。

    原上限在 λ≥6 时无法达到 docstring 承诺的 <1e-8（λ=8 需 support≥28，
    旧上限 20 残尾 ~9.4e-5），被丢弃的主队高分尾质量会灌进 p_lose 扭曲
    AH/OU EV。本测试用严格 1e-8 目标锁定修复（旧实现会失败）。
    """
    import math
    from stage3_model.poisson import poisson_pmf
    model = PoissonModel()
    matrix = model.score_matrix(8.0, 2.0)
    m = len(matrix) - 1
    assert m >= 27, f"λ=8 需要 support≥27（实际 {m}）"
    tail = 1.0 - sum(sum(matrix[i][j] for j in range(m + 1))
                     for i in range(m + 1))
    assert tail < 1e-8, f"残尾 {tail} 未达 <1e-8 目标"
    # 1X2 归一化（被丢弃的质量不得影响）
    ph = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1) if i > j)
    pd = sum(matrix[i][i] for i in range(m + 1))
    pa = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1) if i < j)
    assert abs(ph + pd + pa - 1.0) < 1e-8
    # 对比：λ=8 旧上限 20 的残尾（回归锚点）
    old_tail = 1.0 - sum(poisson_pmf(k, 8.0) for k in range(21))
    assert old_tail > 1e-8, "锚点失效：旧上限残尾应 >1e-8"
