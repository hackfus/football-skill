"""Elo 模型单元测试：公式、增量、持久化。"""
import json

from stage3_model.elo import EloModel, SCHEMA_VERSION, load_or_new


def test_initial_rating_1500():
    m = EloModel(draw_base=0.25)
    assert m.ratings == {}
    assert m.ratings.get("99", m.initial) == 1500


def test_expected_home_advantage():
    """同实力队伍：主队期望 > 0.5（主场优势）。"""
    m = EloModel(home_advantage=65, draw_base=0.25)
    eh = m.expected(1500, 1500, is_home=True)
    assert eh > 0.5
    # 中立场 → 恰好 0.5
    assert abs(m.expected(1500, 1500, is_home=True, is_neutral=True) - 0.5) < 1e-9


def test_strong_wins_updates_rating():
    m = EloModel(k_factor=20, home_advantage=0, draw_base=0.25)
    m.update("强队", "弱队", result=0, ts="2024-01-01 12:00")  # 0=主胜
    assert m.ratings["强队"] > 1500
    assert m.ratings["弱队"] < 1500
    # 期望和变化量对称：K×(1-e)
    assert abs(m.ratings["强队"] - 1500 - 20 * (1 - 0.5)) < 1e-9
    assert abs(1500 - m.ratings["弱队"] - 20 * (0.5 - 0)) < 1e-9


def test_draw_half_point():
    m = EloModel(k_factor=20, home_advantage=0, draw_base=0.25)
    m.update("A", "B", result=1, ts="2024-01-01 12:00")  # 1=平局
    # 平局：双方 +K×(0.5-0.5)=0
    assert m.ratings["A"] == 1500
    assert m.ratings["B"] == 1500


def test_update_tracks_games_and_ts():
    m = EloModel(draw_base=0.25)
    m.update("A", "B", result=1, ts="2024-01-01 12:00")
    assert m.games["A"] == 1 and m.games["B"] == 1
    assert m.trained_until == "2024-01-01 12:00"
    assert m.total_games == 1


def test_predict_draw_peaks_at_equal():
    """势均力敌时平局概率最高（P_draw = draw_base × 2×min(E_home,E_away)）。"""
    m = EloModel(home_advantage=0, draw_base=0.25)
    _, d_equal, _ = m.predict("A", "B")           # 两新队 1500 vs 1500
    # 碾压局（A 远强于 B）
    m.ratings["X"] = 2100
    m.ratings["Y"] = 1400
    _, d_blowout, _ = m.predict("X", "Y")
    assert d_equal > d_blowout
    assert abs(d_equal - 0.25) < 1e-9


def test_predict_probabilities_sum_to_one():
    m = EloModel(home_advantage=65, draw_base=0.25)
    p = m.predict("A", "B")
    assert abs(sum(p) - 1.0) < 1e-9
    assert all(0 < x < 1 for x in p)


def test_train_incremental_from_ts():
    m = EloModel(draw_base=0.25)
    matches = [
        {"home_team_id": "A", "away_team_id": "B", "result": 0,
         "time": "2024-01-01 12:00", "is_neutral": 0},
        {"home_team_id": "C", "away_team_id": "D", "result": 2,
         "time": "2024-01-02 12:00", "is_neutral": 0},
    ]
    n = m.train(matches)
    assert n == 2
    assert m.trained_until == "2024-01-02 12:00"
    # 增量：只训练 from_ts 之后（第一场不重训）
    m2 = EloModel(draw_base=0.25)
    n2 = m2.train(matches, from_ts="2024-01-01 12:00")
    assert n2 == 1
    assert m2.trained_until == "2024-01-02 12:00"
    assert "A" not in m2.ratings          # 第一场未训练
    assert "B" not in m2.ratings
    assert m2.ratings["C"] == m.ratings["C"]   # 后训练的场次结果一致
    assert m2.ratings["D"] == m.ratings["D"]


def test_train_estimates_draw_base():
    m = EloModel(draw_base=None)
    matches = [
        {"home_team_id": "A", "away_team_id": "B", "result": 1,  # 1=平局
         "time": "2024-01-01 12:00", "is_neutral": 0},
        {"home_team_id": "C", "away_team_id": "D", "result": 1,
         "time": "2024-01-02 12:00", "is_neutral": 0},
    ]
    m.train(matches)
    assert abs(m.draw_base - 1.0) < 1e-9  # 两场全平


def test_save_load_roundtrip(tmp_path):
    m = EloModel(draw_base=0.25)
    m.update("A", "B", result=1, ts="2024-01-01 12:00")
    path = tmp_path / "elo_ratings.json"
    m.save(path)
    loaded = EloModel.load(path)
    assert loaded is not None
    assert loaded.ratings == m.ratings
    assert loaded.games == m.games
    assert loaded.trained_until == m.trained_until
    assert loaded.draw_base == m.draw_base


def test_load_or_new_missing_uses_cfg(cfg):
    model = load_or_new(cfg["model_dir"] / "elo_ratings.json", cfg)
    assert model.initial == cfg["elo"]["initial_rating"]
    assert model.k == cfg["elo"]["k_factor"]
    assert model.home_adv == cfg["elo"]["home_advantage"]
    assert model.draw_base == cfg["elo"]["draw_base"]


# ── 2026-08-14 P0 修复回归：expected 对称性 / draw 持续学习 / schema ──

def test_expected_symmetry_normal():
    """Bug7：P(主队视角) + P(客队视角) ≈ 1（普通场，rating 方恒为第一个参数）。"""
    m = EloModel(draw_base=0.25)
    for r1, r2 in [(1500, 1500), (1650, 1450), (1400, 1600), (1580, 1510)]:
        ph = m.expected(r1, r2, is_home=True)     # 队1 主队视角
        pa = m.expected(r2, r1, is_home=False)    # 队2 客队视角（rating 方 = r2）
        assert abs(ph + pa - 1.0) < 1e-9, (r1, r2, ph, pa)
        # 双方视角各自正确：主队视角含主场优势
        assert ph > 0.5 if r1 == r2 else True


def test_expected_symmetry_neutral():
    """Bug7：中立场双方视角对称（均无主场优势加成）。"""
    m = EloModel(draw_base=0.25)
    ph = m.expected(1500, 1500, is_home=True, is_neutral=True)
    pa = m.expected(1500, 1500, is_home=False, is_neutral=True)
    assert abs(ph - 0.5) < 1e-9 and abs(pa - 0.5) < 1e-9
    # 实力差在无主场优势时仍正确
    ph2 = m.expected(1650, 1450, is_home=True, is_neutral=True)
    pa2 = m.expected(1450, 1650, is_home=False, is_neutral=True)
    assert abs(ph2 + pa2 - 1.0) < 1e-9
    assert ph2 > 0.5


def test_expected_away_returns_rating_side():
    """Bug7 核心：expected(rating, opp, is_home=False) 返回 rating 方概率。
    旧实现返回的是主队（对手）概率——客队被低估/高估。"""
    m = EloModel(draw_base=0.25)
    # 客队 1650 vs 主队 1500：rating 方（客队）更强，但主队有 65 分场地加成
    p_guest = m.expected(1650, 1500, is_home=False)
    # 场地加成 65 → 主队有效 1565 vs 客队 1650：客队仍应 > 0.5
    expected_p = 1.0 / (1.0 + 10 ** ((1500 + 65 - 1650) / 400.0))
    assert abs(p_guest - expected_p) < 1e-9
    assert p_guest > 0.5
    # 与主队视角互补
    p_host = m.expected(1500, 1650, is_home=True)
    assert abs(p_host + p_guest - 1.0) < 1e-9


def test_draw_base_keeps_learning_incrementally():
    """Bug8：学习模式（draw_base=None）下，增量训练的新平局持续进入累计。
    旧实现：首次训练后 draw_base 变数值 → 被当作固定参数 → 冻结。"""
    def _m(time, hs=1, as_=0, res=0):
        return {"home_team_id": "1", "away_team_id": "2", "result": res,
                "time": time, "match_key": f"k{time}",
                "home_score": hs, "away_score": as_}

    m = EloModel(draw_base=None)
    # 第一批：全非平局（10 场）
    m.train([_m(f"2024-01-{d:02d} 10:00", res=0) for d in range(1, 11)])
    assert m.draw_fixed is False
    assert m.draw_count == 0
    assert m.draw_base == 0.0

    # 第二批增量：10 场中 5 场平局
    m.train([_m(f"2024-02-{d:02d} 10:00", res=1) if d % 2 else
             _m(f"2024-02-{d:02d} 10:00", res=0) for d in range(1, 11)])
    assert m.draw_count == 5
    assert abs(m.draw_base - 5 / 20) < 1e-9   # 旧实现冻结在 0.0 → 此断言失败


def test_draw_base_fixed_by_config_not_learned():
    """配置指定 draw_base → 固定模式：训练不改变数值。"""
    m = EloModel(draw_base=0.25)
    assert m.draw_fixed is True
    m.train([{"home_team_id": "1", "away_team_id": "2", "result": 1,
              "time": "2024-01-01 10:00", "match_key": "k1",
              "home_score": 1, "away_score": 1}])
    assert m.draw_base == 0.25
    assert m.draw_count == 1   # 计数仍累计（save/load 状态完整）


def test_elo_old_schema_requires_full_retrain(tmp_path):
    """Bug9：旧 Elo 文件（无 schema_version/draw_count）→ requires_full_retrain，
    不静默迁移，重训前无 ratings 可用。"""
    old = {
        "model_type": "elo",
        "params": {"initial_rating": 1500, "k_factor": 20,
                   "home_advantage": 65, "draw_base": 0.25},
        "ratings": {"1": 1600.0}, "games": {"1": 10}, "last_ts": {"1": "2024-01-01"},
        "trained_until": "2024-01-01 10:00", "total_games": 10,
        "trained_db_count": 1000, "dataset_version": "old",
    }
    p = tmp_path / "elo_ratings.json"
    p.write_text(json.dumps(old), encoding="utf-8")
    m = EloModel.load(p)
    assert m is not None
    assert m.requires_full_retrain is True
    assert m.ratings == {}            # 不加载旧 ratings（训练状态不可靠）
    assert m.trained_db_count == 1000  # 元数据保留（全量判定用）
    # 重训后恢复：新建模型训练
    m2 = EloModel(draw_base=0.25)
    m2.train([{"home_team_id": "1", "away_team_id": "2", "result": 0,
               "time": "2024-01-01 10:00", "match_key": "k1",
               "home_score": 1, "away_score": 0}])
    assert m2.requires_full_retrain is False


def test_elo_new_schema_roundtrip(tmp_path):
    """v2 保存 draw_count/draw_fixed/schema_version，加载正常增量。"""
    m = EloModel(draw_base=None)
    m.train([{"home_team_id": "1", "away_team_id": "2", "result": 1,
              "time": "2024-01-01 10:00", "match_key": "k1",
              "home_score": 1, "away_score": 1}])
    p = tmp_path / "elo_ratings.json"
    m.save(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["draw_count"] == 1 and data["draw_fixed"] is False
    loaded = EloModel.load(p)
    assert loaded.requires_full_retrain is False
    assert loaded.draw_count == 1
    # 加载后增量继续学习
    loaded.train([{"home_team_id": "1", "away_team_id": "2", "result": 0,
                   "time": "2024-01-02 10:00", "match_key": "k2",
                   "home_score": 1, "away_score": 0}])
    assert loaded.draw_count == 1
    assert abs(loaded.draw_base - 1 / 2) < 1e-9

# ── suppress_home_advantage（2026-08-16，Problem D）─────────

def test_predict_suppress_home_advantage_equals_neutral():
    """主队未知的独立降级通道：suppress 只取消主场优势加成，
    效果上 Elo 与中立场一致，但语义不同（is_neutral 是场地事实）。"""
    m = EloModel(draw_base=0.25)
    m.ratings["1"] = 1650.0
    m.ratings["2"] = 1450.0
    suppressed = m.predict("1", "2", is_neutral=False,
                           suppress_home_advantage=True)
    neutral = m.predict("1", "2", is_neutral=True)
    assert suppressed == neutral
    # 与正常主场不同：主场优势必须真正生效（公式未改动）
    normal = m.predict("1", "2", is_neutral=False)
    assert normal != suppressed
    assert normal[0] > suppressed[0]
    # 默认参数（旧调用方）行为不变
    assert m.predict("1", "2") == normal
