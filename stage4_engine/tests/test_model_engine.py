"""Model Engine 单元测试：AH settlement 手工验证、混合概率、架构隔离。"""
import ast
from pathlib import Path

from stage4_engine import model_engine
from stage4_engine.model_engine import ModelEngine, ah_settlement, ou_probability
from stage3_model.elo import EloModel
from stage3_model.poisson import PoissonModel


def _matrix(probs: dict) -> list[list[float]]:
    m = [[0.0] * 7 for _ in range(7)]
    for (i, j), p in probs.items():
        m[i][j] = p
    return m


# ── AH settlement（手工计算验证） ───────────────────────────

def test_ah_settlement_home_win_2_0():
    """P(2:0)=1：净胜 2 球。"""
    m = _matrix({(2, 0): 1.0})
    assert ah_settlement(m, -0.5)["p_win"] == 1.0   # 受让半球
    assert ah_settlement(m, 0.5)["p_win"] == 1.0    # 让半球
    assert ah_settlement(m, 1.5)["p_win"] == 1.0    # 让球半
    # 让两球：净胜 2 == 2 → 走水全退
    r = ah_settlement(m, 2.0)
    assert r["p_push"] == 1.0 and r["p_win"] == 0.0
    # 让 2.25：一半让 2（走水）、一半让 2.5（输）
    r = ah_settlement(m, 2.25)
    assert r["p_win"] == 0.0
    assert abs(r["p_push"] - 0.5) < 1e-9
    assert abs(r["p_lose"] - 0.5) < 1e-9


def test_ah_settlement_draw_1_1():
    """P(1:1)=1：净胜 0。"""
    m = _matrix({(1, 1): 1.0})
    r = ah_settlement(m, 0.0)          # 平手盘：走水全退
    assert r["p_push"] == 1.0
    r = ah_settlement(m, 0.25)         # 让平半：一半平手（走水）、一半让半球（输）
    assert r["p_win"] == 0.0
    assert abs(r["p_push"] - 0.5) < 1e-9
    assert abs(r["p_lose"] - 0.5) < 1e-9
    r = ah_settlement(m, -0.25)        # 受让平半：一半受让半球（赢）、一半平手（走水）
    assert abs(r["p_win"] - 0.5) < 1e-9
    assert abs(r["p_push"] - 0.5) < 1e-9
    r = ah_settlement(m, -0.5)         # 受让半球：平局即赢
    assert r["p_win"] == 1.0


def test_ah_settlement_distribution_sums_to_one():
    """随机矩阵：win+push+lose = 1。"""
    import random
    rng = random.Random(1)
    m = [[rng.random() for _ in range(7)] for _ in range(7)]
    total = sum(sum(row) for row in m)
    m = [[x / total for x in row] for row in m]
    for line in (-1.5, -0.75, -0.25, 0.0, 0.25, 0.75, 1.5):
        r = ah_settlement(m, line)
        assert abs(r["p_win"] + r["p_push"] + r["p_lose"] - 1.0) < 1e-5  # round 误差容限


def test_ou_probability():
    m = _matrix({(2, 0): 1.0})   # 总进球 2
    over, push, under = ou_probability(m, 2.5)
    assert over == 0.0 and push == 0.0 and under == 1.0
    over, push, under = ou_probability(m, 1.5)
    assert over == 1.0 and push == 0.0 and under == 0.0
    m2 = _matrix({(1, 1): 0.5, (2, 1): 0.5})
    over, push, under = ou_probability(m2, 2.5)   # 2 球半场、3 球半场
    assert abs(over - 0.5) < 1e-9
    assert abs(under - 0.5) < 1e-9


def test_ou_probability_integer_line_push():
    """整数盘（2.0）：总进球 == 线 → 走水 push。"""
    m = _matrix({(1, 1): 0.5, (2, 1): 0.3, (3, 0): 0.2})  # 总 2/3/3
    over, push, under = ou_probability(m, 2.0)
    assert abs(push - 0.5) < 1e-9          # 总进球 2 → 走水
    assert abs(over - 0.5) < 1e-9          # 总进球 3 > 2
    assert abs(under - 0.0) < 1e-9
    assert abs(over + push + under - 1.0) < 1e-9


def test_ou_probability_quarter_line():
    """1/4 盘（2.25）= 一半 2.0 + 一半 2.5。总进球 2 时：2.0 走水 + 2.5 输 → 半输。"""
    m = _matrix({(1, 1): 1.0})   # 总进球恰为 2
    over, push, under = ou_probability(m, 2.25)
    # 一半 2.0（走水 0.5 贡献 push）+ 一半 2.5（under 0.5 贡献）
    assert abs(over - 0.0) < 1e-9
    assert abs(push - 0.5) < 1e-9
    assert abs(under - 0.5) < 1e-9


# ── run 输出 ────────────────────────────────────────────────

def _make_engine(weight_elo=0.5, with_poisson=True):
    elo = EloModel(draw_base=0.25)
    elo.ratings["27"] = 1650.0
    elo.ratings["29"] = 1450.0
    pois = None
    if with_poisson:
        pois = PoissonModel()
        pois.fit([
            {"competition_id": "36", "home_team_id": "27", "away_team_id": "29",
             "home_score": 2, "away_score": 0, "result": 0, "time": "2026-01-20 12:00"},
            {"competition_id": "36", "home_team_id": "29", "away_team_id": "27",
             "home_score": 0, "away_score": 2, "result": 2, "time": "2026-01-21 12:00"},
        ])
    return ModelEngine(elo=elo, poisson=pois, weight_elo=weight_elo,
                       cfg={"model": {"ou_lines": [1.5, 2.5, 3.5],
                                      "ah_lines": [-0.5, 0.0, 0.25, 0.5]}})


def test_run_mixed_probabilities():
    eng = _make_engine(weight_elo=0.5)
    result = eng.run("36", "27", "29")
    p = result["p_1x2"]
    assert p is not None
    assert abs(sum(p) - 1.0) < 1e-6
    assert p[0] > p[2]  # 强队主胜概率高
    assert result["lambda"]["lam_home"] > result["lambda"]["lam_away"]
    assert result["sources"]["model"].startswith("mixed")
    assert result["ou"]["2.5"]["p_over"] > 0
    assert 0 < result["btts"] < 1
    assert len(result["ah_settlement"]) == 4


def test_run_elo_only():
    eng = _make_engine(with_poisson=False)
    result = eng.run("36", "27", "29")
    assert result["sources"]["model"] == "elo_only"
    assert result["lambda"] is None
    assert result["score_matrix"] is None
    assert result["p_1x2"] is not None
    assert abs(sum(result["p_1x2"]) - 1.0) < 1e-6


def test_run_single_unknown_disables_home_advantage():
    """客队未知 → 不改变场地语义（2026-08-16 修复）。

    修复前 unknown 会把 is_neutral 强制置 True（venue 语义被污染）。
    新规则：is_neutral 只表达真实场地；unknown 走独立通道——
    只有【主队】未知才 suppress_home_advantage。客队未知时主队是真实
    主场球队，主场优势保留（未知客队退化为 1500 默认 rating）。"""
    eng = _make_engine()
    result = eng.run("36", "27", None)  # 客队未知
    assert result["p_1x2"] is not None
    # 场地语义保持真实（主场）：is_neutral 仍 False，且未 suppress
    assert result["venue"]["is_neutral"] is False
    assert result["venue"]["suppress_home_advantage"] is False
    assert result["venue"]["team_known"] == {"home": True, "away": False}
    # 27 (1650) vs 29 (1450) 双方已知时 p_home ≈ 0.75；
    # 客队未知（1500 默认）时 p_home ≈ 0.62（对手默认分高于 29）
    both = eng.run("36", "27", "29")
    single = eng.run("36", "27", None)
    assert both["p_1x2"][0] > 0.7
    assert single["p_1x2"][0] < both["p_1x2"][0]
    assert abs(sum(single["p_1x2"]) - 1.0) < 1e-5


def test_run_unknown_teams():
    """未知队伍 → 默认 rating/强度，仍可预测。"""
    eng = _make_engine()
    result = eng.run("999", None, None)
    assert result["p_1x2"] is not None
    assert abs(sum(result["p_1x2"]) - 1.0) < 1e-6


def test_run_no_models():
    eng = ModelEngine(elo=None, poisson=None, weight_elo=0.5)
    result = eng.run("36", "27", "29")
    assert result["p_1x2"] is None
    assert result["sources"]["model"] == "no_model"


# ── 架构隔离 ────────────────────────────────────────────────

def test_model_engine_source_has_no_odds_reference():
    """Model Engine 源码不得出现赔率数据引用（防 Market Leakage）。"""
    src = Path(model_engine.__file__).read_text(encoding="utf-8")
    for forbidden in ("football.db", "odds_1x2", "odds_asian", "odds_overdown",
                      "market_engine", "context_engine"):
        assert forbidden not in src, f"Model Engine 违规引用: {forbidden}"


def test_engines_do_not_import_each_other():
    """三引擎模块的 import 语句互不引用。"""
    from stage4_engine import context_engine, market_engine
    for mod in (model_engine, context_engine, market_engine):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        others = {"context_engine", "model_engine", "market_engine"} - {mod.__name__.split(".")[-1]}
        for other in others:
            assert not any(other in name for name in imported), \
                f"{mod.__name__} 违规 import: {other}"


def test_run_neutral_passes_to_poisson():
    """中立场：Poisson λ 双方用 overall baseline（P0#4 透传验证）。

    Elo 早已支持 is_neutral；Poisson 修复后同样生效——
    mixed 概率里名义主队不再因 venue baseline 获得系统加成。"""
    eng = _make_engine(weight_elo=0.5)
    # 队伍 27 主场强、客场弱（Poisson 有场地 baseline）
    extra = [
        {"competition_id": "36", "home_team_id": "27", "away_team_id": "29",
         "home_score": 3, "away_score": 0, "result": 0, "time": "2026-01-22 12:00",
         "is_neutral": 0},
        {"competition_id": "36", "home_team_id": "29", "away_team_id": "27",
         "home_score": 3, "away_score": 0, "result": 0, "time": "2026-01-23 12:00",
         "is_neutral": 0},
        {"competition_id": "36", "home_team_id": "27", "away_team_id": "29",
         "home_score": 0, "away_score": 1, "result": 2, "time": "2026-01-24 12:00",
         "is_neutral": 0},
        {"competition_id": "36", "home_team_id": "29", "away_team_id": "27",
         "home_score": 0, "away_score": 1, "result": 2, "time": "2026-01-25 12:00",
         "is_neutral": 0},
    ]
    pois = PoissonModel()
    pois.fit(extra)
    eng2 = ModelEngine(elo=None, poisson=pois, weight_elo=0.0)
    # 纯 Poisson：普通场主队 λ > 客队 λ
    normal = eng2.run("36", "27", "29", is_neutral=False)
    neutral = eng2.run("36", "27", "29", is_neutral=True)
    assert normal["lambda"]["lam_home"] > normal["lambda"]["lam_away"]
    # 中立：λ 差异来自攻防强度；27 主场进 3、客场进 1 → 实力本身更强
    # 关键是 venue baseline 不再叠加：中立 λ_home 应 < 普通 λ_home
    assert neutral["lambda"]["lam_home"] < normal["lambda"]["lam_home"]


# ── Neutral venue（2026-08-15）────────────────────────────

def _engine_with_venue_bias():
    """构造 venue 差异明显的引擎（主队主场多进球 → home baseline > overall）。"""
    from stage4_engine.model_engine import ModelEngine
    from stage3_model.elo import EloModel
    from stage3_model.poisson import PoissonModel
    elo = EloModel(draw_base=0.25)
    elo.ratings["27"] = 1650.0
    elo.ratings["29"] = 1450.0
    pois = PoissonModel()
    pois.fit([
        # 主场总进球（3+1+2+1=7）≠ 客场总进球（0+2+0+1=3）→ venue 差异显著
        {"competition_id": "36", "home_team_id": "27", "away_team_id": "29",
         "home_score": 3, "away_score": 0, "result": 0, "time": "2026-01-20 12:00"},
        {"competition_id": "36", "home_team_id": "29", "away_team_id": "27",
         "home_score": 1, "away_score": 2, "result": 2, "time": "2026-01-21 12:00"},
        {"competition_id": "36", "home_team_id": "27", "away_team_id": "90",
         "home_score": 2, "away_score": 0, "result": 0, "time": "2026-01-22 12:00"},
        {"competition_id": "36", "home_team_id": "90", "away_team_id": "29",
         "home_score": 1, "away_score": 1, "result": 1, "time": "2026-01-23 12:00"},
    ])
    return ModelEngine(elo=elo, poisson=pois, weight_elo=0.5,
                       cfg={"model": {"ou_lines": [1.5, 2.5, 3.5],
                                      "ah_lines": [-0.5, 0.0, 0.25, 0.5]}})


def test_neutral_changes_model_output():
    """G. 相同两队：neutral 与非 neutral 的模型输出必须不同（feature 生效）。"""
    eng = _engine_with_venue_bias()
    r_home = eng.run("36", "27", "29", is_neutral=False)
    r_neutral = eng.run("36", "27", "29", is_neutral=True)
    assert r_home["p_1x2"] != r_neutral["p_1x2"]   # home advantage 影响输入
    assert r_home["lambda"]["lam_home"] != r_neutral["lambda"]["lam_home"]


def test_neutral_matches_elo_no_home_advantage():
    """neutral 时 Elo 双方都不加主场优势（复用训练侧定义）。"""
    eng = _make_engine(weight_elo=1.0)   # 纯 Elo，隔离验证
    r = eng.run("36", "27", "29", is_neutral=True)
    # 27 评分高于 29，但中立场无主场加成——主胜概率不应被抬高
    p = r["p_1x2"]
    assert p[0] < eng.run("36", "27", "29", is_neutral=False)["p_1x2"][0]


def test_unknown_team_keeps_true_venue_semantics():
    """unknown team 与 neutral venue 是两个维度（2026-08-16 修复）。

    Case 1：真实主场 + unknown 主队 → is_neutral 仍 False（独立通道
    suppress_home_advantage=True，只取消主场优势加成）
    Case 2：真实中立场 → is_neutral True，且不误伤 suppression
    Case 3：known teams + 正常主场 → 原行为不变（两标志均 False）
    Case 4：unknown 主队 + is_neutral=False → Poisson 收到真实场地标志，
    λ 使用 venue baseline（而非中立场 overall baseline）
    """
    eng = _engine_with_venue_bias()

    # Case 1：真实主场 + unknown home team
    r = eng.run("36", None, "29", is_neutral=False)
    assert r["venue"]["is_neutral"] is False          # 场地事实不被改写
    assert r["venue"]["suppress_home_advantage"] is True
    assert r["venue"]["team_known"] == {"home": False, "away": True}

    # Case 2：真实 neutral match
    rn = eng.run("36", "27", "29", is_neutral=True)
    assert rn["venue"]["is_neutral"] is True
    assert rn["venue"]["suppress_home_advantage"] is False

    # Case 3：known teams + normal home → 原行为不变
    rh = eng.run("36", "27", "29", is_neutral=False)
    assert rh["venue"]["is_neutral"] is False
    assert rh["venue"]["suppress_home_advantage"] is False
    assert rh["p_1x2"] is not None

    # Case 4：unknown fallback 不得把错误 neutral flag 传入 Poisson——
    # is_neutral=False 时 λ_home 用 venue baseline（主场），与真中立场
    # （overall baseline）结果不同 → 证明 Poisson 收到的是真实场地标志
    pois_eng = ModelEngine(elo=None, poisson=eng.poisson, weight_elo=0.0,
                           cfg=eng.cfg)
    normal = pois_eng.run("36", None, "29", is_neutral=False)
    neutral = pois_eng.run("36", None, "29", is_neutral=True)
    assert normal["venue"]["is_neutral"] is False
    assert neutral["venue"]["is_neutral"] is True
    assert normal["lambda"]["lam_home"] != neutral["lambda"]["lam_home"]
