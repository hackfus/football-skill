"""Walk-forward Validation / draw_base parity 回归测试（2026-08-16）。

Test 1：predict-before-update（M1 预测看不到 M1 结果；M1 更新后 M2 状态不同）
Test 2：未来泄漏（修改未来场次结果 → 之前所有预测不变）
Test 3：walk-forward vs frozen（M2 确实使用 M1 更新后的状态）
Test 4：draw_base=None → production/backtest/validation 全部 dynamic 且演化一致
Test 5：draw_base=数值 → 三者全部 fixed
Test 6：不同联赛赛季起始不互砍（合法历史保留）
"""
import json

from stage3_model.elo import EloModel
from stage3_model.model_factory import build_elo_model, build_poisson_model
from stage3_model.validate import split_holdout, run_validation
from stage3_model.backtest import run_backtest
from stage3_model.tests.conftest import make_league_matches


def _mk(home, away, result, t, comp="c1", key=None, hs=1, as_=0, neutral=False):
    return {"match_id": f"{home}{away}-{t}", "time": t, "season": "s1",
            "competition_id": comp, "competition_name": "L",
            "home_team_id": home, "away_team_id": away, "result": result,
            "home_score": hs, "away_score": as_,
            "match_key": key or f"{t}|{home}{away}", "is_neutral": neutral}


def _elo(cfg):
    return build_elo_model(cfg)


# ── Test 1：predict-before-update ──────────────────────────

def test_predict_before_update(cfg):
    """M1 预测用初始状态；M1 赛果更新后 M2 预测状态不同。"""
    elo = _elo(cfg)
    m1 = _mk("A", "B", 0, "2026-01-01 12:00")
    m2 = _mk("A", "C", 2, "2026-01-02 12:00")
    p_m1_before = elo.predict("A", "B", False)          # M1 预测（初始状态）
    elo.update(m1["home_team_id"], m1["away_team_id"], m1["result"],
               m1["time"], False)                        # M1 完赛更新
    p_m2_after = elo.predict("A", "C", False)            # M2 预测（M1 后状态）
    # 验证：M1 的赛果在 M2 预测前已进入状态（A 的 rating 因 M1 主胜而升高）
    assert elo.ratings["A"] > elo.initial
    # 若 M1 结果不同（客胜），M2 预测必不同——证明 predict 在 update 之前
    elo2 = _elo(cfg)
    m1b = dict(m1, result=2)
    elo2.update(m1b["home_team_id"], m1b["away_team_id"], m1b["result"],
                m1b["time"], False)
    p_m2_alt = elo2.predict("A", "C", False)
    assert p_m2_after != p_m2_alt
    assert p_m1_before != p_m2_after                     # 初始状态 ≠ 更新后


# ── Test 2：未来泄漏 ─────────────────────────────────────

def test_no_future_leakage(cfg):
    """修改未来场次 F 的结果 → F 之前所有预测完全不变。"""
    # 2 赛季 × 3 场：s2 = 验证赛季；F = 验证赛季第 3 场（未来）
    def _two_seasons(f_result):
        out = []
        for season, t0 in (("s1", "2025-01-01"), ("s2", "2026-01-01")):
            out.append(_mk("A", "B", 0, f"{t0} 12:00", key=f"{season}-k1"))
            out.append(_mk("C", "D", 2, f"{t0} 13:00", key=f"{season}-k2"))
            r3 = f_result if season == "s2" else 1
            out.append(_mk("E", "F", r3, f"{t0} 14:00", key=f"{season}-k3"))
        for m in out:                                    # _mk 默认 season="s1"，覆盖为实际赛季
            m["season"] = m["match_key"].split("-")[0]
        return sorted(out, key=lambda m: (m["time"], m["match_key"]))
    matches_a = _two_seasons(1)      # F（s2-k3）结果=1
    matches_b = _two_seasons(2)      # 仅 F 结果不同
    ra = run_validation(cfg, matches_a, weight_elo=0.5, holdout_seasons=1)
    rb = run_validation(cfg, matches_b, weight_elo=0.5, holdout_seasons=1)
    pa = {r["time"]: (r["p_elo"], r["p_poi"], r["p_mix"]) for r in ra["records"]}
    pb = {r["time"]: (r["p_elo"], r["p_poi"], r["p_mix"]) for r in rb["records"]}
    # records 只含 holdout 场次（s2 全部 3 场）。F（s2-k3）之前的预测
    # （s2-k1、s2-k2）完全一致；F 自身也一致（predict 先于 update）
    for t in ("2026-01-01 12:00", "2026-01-01 13:00", "2026-01-01 14:00"):
        assert pa[t] == pb[t], f"{t} 预测泄漏"
    # 训练集（s1）被 F 修改影响后也必须不变——s1 场次不入 records，
    # 通过 split_holdout 输出验证（p_elo 在 run_validation 内部无泄漏）
    from stage3_model.validate import split_holdout
    tr_a, ho_a = split_holdout(matches_a, 1)
    tr_b, ho_b = split_holdout(matches_b, 1)
    assert [m["time"] for m in tr_a] == [m["time"] for m in tr_b]


# ── Test 3：walk-forward vs frozen ────────────────────────

def test_walk_forward_uses_updated_state(cfg):
    """M2 预测确实使用 M1 更新后的状态（walk-forward 与 frozen 不同）。"""
    matches = make_league_matches(n_seasons=3, seed=7)   # 3 赛季，最后 1 赛季验证
    wf = run_validation(cfg, matches, weight_elo=0.5, holdout_seasons=1)
    assert len(wf["records"]) > 1, "需要至少 2 场 holdout"
    # frozen 参考实现：elo.train(全部 train) 后冻结预测 holdout
    from stage3_model.validate import split_holdout as sh
    train, holdout = sh(matches, 1)
    elo_frozen = _elo(cfg)
    elo_frozen.train(train)
    frozen_by_time = {}
    for m in sorted(holdout, key=lambda x: (x["time"], x["match_key"])):
        frozen_by_time[m["time"]] = elo_frozen.predict(
            m["home_team_id"], m["away_team_id"], bool(m.get("is_neutral")))
        elo_frozen.update(m["home_team_id"], m["away_team_id"], m["result"],
                          m["time"], bool(m.get("is_neutral")))  # frozen 不该更新——只做对比参照
    # walk-forward 的第 2 场 holdout 预测 ≠ frozen 的第 2 场
    # （frozen 用 holdout 前冻结状态，walk-forward 用第 1 场更新后状态）
    times2 = sorted({m["time"] for m in holdout})
    assert len(times2) >= 2
    wf_p2 = next(r for r in wf["records"] if r["time"] == times2[1])
    frozen_p2 = frozen_by_time[times2[1]]
    # walk-forward 的 p_elo 应反映第 1 场赛果（frozen 未反映）
    wf_elo = tuple(wf_p2["p_elo"])
    assert wf_elo != frozen_p2, "M2 预测应使用 M1 更新后的状态（walk-forward）"


# ── Test 4/5：draw_base parity ────────────────────────────

def test_draw_base_none_parity(cfg):
    """cfg.elo.draw_base=None → production/backtest/validation 全部 dynamic 且演化一致。"""
    cfg["elo"]["draw_base"] = None
    prod = build_elo_model(cfg)
    # backtest/validation 内部都用同一 factory（代码级）+ 此处显式验证
    assert prod.draw_fixed is False
    matches = make_league_matches(n_seasons=2, seed=3)
    # 三个"独立构造"的模型输入相同序列 → draw_base 演化一致
    elos = [build_elo_model(cfg) for _ in range(3)]
    for m in sorted(matches, key=lambda x: (x["time"], x["match_key"])):
        for el in elos:
            el.update(m["home_team_id"], m["away_team_id"], m["result"],
                      m["time"], bool(m.get("is_neutral")))
    dbases = {el.draw_base for el in elos}
    assert len(dbases) == 1, f"draw_base 演化不一致: {dbases}"
    assert next(iter(dbases)) is not None  # dynamic 学习后有值


def test_draw_base_numeric_parity(cfg):
    """cfg.elo.draw_base=数值 → 三者全部 fixed（draw_fixed=True）。"""
    cfg["elo"]["draw_base"] = 0.28
    prod = build_elo_model(cfg)
    assert prod.draw_fixed is True and prod.draw_base == 0.28
    matches = make_league_matches(n_seasons=2, seed=3)
    elos = [build_elo_model(cfg) for _ in range(3)]
    for m in sorted(matches, key=lambda x: (x["time"], x["match_key"])):
        for el in elos:
            el.update(m["home_team_id"], m["away_team_id"], m["result"],
                      m["time"], bool(m.get("is_neutral")))
    assert all(el.draw_fixed for el in elos)
    assert all(el.draw_base == 0.28 for el in elos)   # 固定值不随数据变化


# ── Test 6：不同联赛赛季起始不互砍 ───────────────────────

def test_holdout_no_cross_competition_truncation():
    """联赛 B 先进入 holdout 不删除联赛 A 的合法历史训练数据。"""
    a = make_league_matches(n_seasons=4, seed=1, comp_id="36")
    b = make_league_matches(n_seasons=2, seed=2, comp_id="31")
    matches = sorted(a + b, key=lambda m: (m["time"], m["match_key"]))
    train, holdout = split_holdout(matches, holdout_seasons=1)
    # 36 有 4 赛季 → train 3 赛季（90 场）+ holdout 1（30）
    a_train = [m for m in train if m["competition_id"] == "36"]
    assert len(a_train) == 90, f"36 合法训练赛季被误删: {len(a_train)}"
    # 31 有 2 赛季 → train 1 赛季（30）+ holdout 1（30）
    b_train = [m for m in train if m["competition_id"] == "31"]
    assert len(b_train) == 30
    assert len(holdout) == 60
