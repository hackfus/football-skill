"""Value Engine 单元测试：EV 手工值、水位口径、任意线、隔离。"""
import sqlite3

from stage5_value.value_engine import ValueEngine
from .conftest import make_analysis_record, make_football_db, make_matrix


def _engine(tmp_path, cfg, match_id="1001", with_quotes=True) -> tuple[ValueEngine, sqlite3.Connection]:
    make_football_db(tmp_path / "football.db", match_id=match_id, with_quotes=with_quotes)
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    conn.row_factory = sqlite3.Row
    return ValueEngine(conn, cfg), conn


# ── 1X2 EV 手工验证 ─────────────────────────────────────────

def test_ev_1x2_hand_calculated(tmp_path, cfg):
    """p=[0.51,0.28,0.21]，公司1 odds=(2.18,3.6,4.5)：
    home EV=0.51×2.18−1=0.1118 ✓；draw EV=0.28×3.6−1=0.008 ✓；away EV=0.21×4.5−1=−0.055 ✗
    公司2 odds=(2.0,3.3,3.9)：home EV=0.02 ✓；draw EV=−0.076 ✗；away EV=−0.181 ✗
    → 1X2：home 合同（36* best + 10* fallback）+ draw 合同 = 2 条候选"""
    engine, conn = _engine(tmp_path, cfg)
    rec = make_analysis_record()
    cands = [c for c in engine.evaluate_match(rec) if c["market_type"] == "1x2"]
    conn.close()

    assert len(cands) == 2
    home = next(c for c in cands if c["selection"] == "home")
    assert abs(home["ev"] - 0.1118) < 1e-6
    assert home["executable_quote"]["bookmaker"] == "36*"
    assert abs(home["fallback_quotes"][0]["odds"] - 2.0) < 1e-9  # 10* 降为 fallback
    draw = next(c for c in cands if c["selection"] == "draw")
    assert abs(draw["ev"] - 0.008) < 1e-6


def test_edge_pp(tmp_path, cfg):
    """edge = (P_model − P_market)×100：home (0.51−0.44)×100 = 7.0。"""
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    home = next(c for c in cands if c["selection"] == "home")
    assert home["edge_pp"] == 7.0


def test_reference_and_executable_separated(tmp_path, cfg):
    """Reference Market 与 Executable Quote 显式分离。"""
    engine, conn = _engine(tmp_path, cfg)
    cand = engine.evaluate_match(make_analysis_record())[0]
    conn.close()
    assert cand["reference_market"]["p_market"] == [0.44, 0.29, 0.27]
    assert cand["reference_market"]["overround"] == 1.08
    q = cand["executable_quote"]
    assert q["bookmaker"] == "36*" and q["odds"] == 2.18
    assert q["timestamp"] == "2026-08-11 11:00:00"  # price+bookmaker+timestamp+line 绑定


def test_ev_1x2_no_quotes(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg, with_quotes=False)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    assert cands == []


def test_min_ev_filter(tmp_path, cfg):
    cfg["min_ev"] = 0.05  # 构造前设置（引擎 __init__ 时读取）
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    # 1X2：draw EV=0.008 与 home(10*) EV=0.02 被过滤，仅 home(36*) EV=0.1118 保留；
    # OU under EV=0.92 > 0.05 保留（AH 0.025 被过滤）
    one2 = [c for c in cands if c["market_type"] == "1x2"]
    assert len(one2) == 1
    assert one2[0]["selection"] == "home"
    assert one2[0]["executable_quote"]["bookmaker"] == "36*"
    assert [c["market_type"] for c in cands] == ["1x2", "ou"]


# ── 亚盘 EV ─────────────────────────────────────────────────

def test_ah_reference_probability_direction(tmp_path, cfg):
    """AH 去水方向回归：主队水 1.05（冷）→ ref_cover < 0.5；edge 为正。

    q_h=1/2.05=0.48780, q_a=1/1.80=0.55556 → cover = q_h/(q_h+q_a) = 0.46751
    fair = p_win/(p_win+p_lose) = 0.5/1.0 = 0.5 → edge = +3.25pp
    （旧实现返回 q_a/(q_h+q_a)≈0.5325 → edge 错误为负）"""
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    ah = next(c for c in cands if c["market_type"] == "ah"
              and c["selection"] == "home_cover")
    ref = ah["reference_market"]["p_market"] if ah.get("reference_market") else None
    # reference_market 来自 analysis 的 1X2；AH 的 ref 在 executable 无字段——
    # 直接校验 edge 口径与方向
    assert ah["edge_pp"] > 0  # 模型 fair 0.5 > 市场 cover 0.4675 → 正 edge
    assert abs(ah["edge_pp"] - 3.25) < 1e-6


def test_ah_edge_uses_fair_conditional_probability(tmp_path, cfg):
    """edge 用条件公平概率（剔除 push）：line=0 时 p_win=0.5,p_lose=0.25
    → fair = 0.5/0.75 = 0.6667（与市场二元概率同口径）。
    旧实现用 p_model=0.5 → 低估 edge。"""
    engine, conn = _engine(tmp_path, cfg)
    rec = make_analysis_record()
    conn.execute("UPDATE odds_asian_current SET live_handicap_value = 0.0 "
                 "WHERE match_id = ?", ("1001",))
    conn.commit()
    cands = engine.evaluate_match(rec)
    conn.close()
    ah = next(c for c in cands if c["market_type"] == "ah")
    # ref = 0.46751（同线同水）；fair = 0.66667 → edge = (0.66667−0.46751)*100 ≈ 19.92
    assert abs(ah["edge_pp"] - 19.92) < 0.05
    assert ah["p_model"] == 0.5  # 展示口径仍为原始模型概率


def test_ah_reference_grouped_by_line(tmp_path, cfg):
    """reference 只统计同一盘口线公司：0.5 线与 0.75 线水位不能混平均。"""
    engine, conn = _engine(tmp_path, cfg)
    conn.execute(
        """INSERT INTO odds_asian_current (match_id, company_name,
            live_handicap_value, live_home_water, live_away_water, created_at)
           VALUES ('1001', '亚2', 0.75, 0.85, 1.00, '2026-08-11 11:00:00')""")
    conn.commit()
    # 0.5 线 ref：只有 '亚1'（1.05/0.80）→ cover = 0.46751
    ref_05 = engine._ah_cover_probability("1001", line=0.5)
    # 0.75 线 ref：只有 '亚2'（0.85/1.00）→ q_h=1/1.85=0.54054, q_a=1/2=0.5 → 0.51948
    ref_075 = engine._ah_cover_probability("1001", line=0.75)
    q_h = 1.0 / (1.0 + 0.85)
    q_a = 1.0 / (1.0 + 1.00)
    assert abs(ref_05 - 0.46751) < 1e-4
    assert abs(ref_075 - round(q_h / (q_h + q_a), 6)) < 1e-6
    # 无 line 过滤 = 两线混合均值（旧行为），应与单线结果不同
    ref_all = engine._ah_cover_probability("1001")
    assert abs(ref_all - ref_05) > 1e-3
    conn.close()


def test_ou_over_probability_direction(tmp_path, cfg):
    """OU 去水方向回归：大球水低（热）→ over > 0.5；且按线过滤。"""
    engine, conn = _engine(tmp_path, cfg)
    conn.execute(
        """INSERT INTO odds_overdown_current (match_id, company_name,
            live_total_line_value, live_over_water, live_under_water, created_at)
           VALUES ('1001', '大2', 2.5, 0.80, 1.05, '2026-08-11 11:00:00')""")
    conn.commit()
    # 2.5 线两家：'大1'(0.92/0.92)=0.5 与 '大2'(0.80/1.05)
    q_o = 1.0 / 1.80
    q_u = 1.0 / 2.05
    over2 = q_o / (q_o + q_u)  # ≈ 0.5325（大球热）
    ref = engine._ou_over_probability("1001", line=2.5)
    assert abs(ref - round((0.5 + over2) / 2, 6)) < 1e-6  # 同线两家均值
    assert ref > 0.5  # 大球水低 → 大球概率 > 50%（旧实现返回小球概率 < 0.5）
    conn.close()


def test_ev_ah_hand_calculated(tmp_path, cfg):
    """矩阵 P(1:0)=0.5/P(0:0)=0.25/P(0:1)=0.25，line=0.5（主让半球）：
    P_win=0.5, P_lose=0.5, hw=1.05 → EV_home = 0.5×1.05−0.5 = 0.025 ✓
    away: P_win(客)=0.5, aw=0.80 → EV_away = 0.5×0.80−0.5 = −0.1 ✗"""
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    ah = [c for c in cands if c["market_type"] == "ah"]
    assert len(ah) == 1
    assert ah[0]["selection"] == "home_cover"
    assert abs(ah[0]["ev"] - 0.025) < 1e-6
    assert ah[0]["line"] == 0.5
    assert ah[0]["executable_quote"]["water"] == 1.05
    assert ah[0]["p_model"] == 0.5


def test_ev_ah_quarter_line(tmp_path, cfg):
    """0.25 刻度线：line=0.25 拆成 0.0/0.5 两半。
    矩阵 P(1:0)=0.5,P(0:0)=0.25,P(0:1)=0.25：
    settle_dist(0.0): win=0.5, push=0.25, lose=0.25
    settle_dist(0.5): win=0.5, push=0,   lose=0.5
    p_win = 0.5×0.5+0.5×0.5 = 0.5；p_lose = 0.5×0.25+0.5×0.5 = 0.375
    EV_home = 0.5×1.05 − 0.375 = 0.15"""
    engine, conn = _engine(tmp_path, cfg)
    rec = make_analysis_record()
    conn.execute("UPDATE odds_asian_current SET live_handicap_value = 0.25 "
                 "WHERE match_id = ?", ("1001",))
    conn.commit()
    cands = engine.evaluate_match(rec)
    conn.close()
    ah = [c for c in cands if c["market_type"] == "ah"]
    assert len(ah) == 1
    assert abs(ah[0]["ev"] - 0.15) < 1e-6


def test_ev_ah_push_not_counted(tmp_path, cfg):
    """走水（push）不进 EV：平手盘 line=0，P(0:0)=0.25 走水。
    P_win = P(净胜>0)=0.5，P_push=0.25，P_lose=0.25
    EV_home = 0.5×hw − 0.25（push 不输不赢）"""
    engine, conn = _engine(tmp_path, cfg)
    rec = make_analysis_record()
    conn.execute("UPDATE odds_asian_current SET live_handicap_value = 0.0 "
                 "WHERE match_id = ?", ("1001",))
    conn.commit()
    cands = engine.evaluate_match(rec)
    conn.close()
    ah = [c for c in cands if c["market_type"] == "ah"]
    # EV_home = 0.5×1.05 − 0.25 = 0.275 ✓；EV_away = 0.25×0.80 − 0.5 = −0.3 ✗
    assert len(ah) == 1
    assert abs(ah[0]["ev"] - 0.275) < 1e-6


# ── 大小球 EV ───────────────────────────────────────────────

def test_ev_ou_hand_calculated(tmp_path, cfg):
    """矩阵最大总进球 2 → line=2.5：P_over=0, P_under=1
    EV_over = 0×0.92 − 1 = −1 ✗；EV_under = 1×0.92 − 0 = 0.92 ✓"""
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    ou = [c for c in cands if c["market_type"] == "ou"]
    assert len(ou) == 1
    assert ou[0]["selection"] == "under"
    assert abs(ou[0]["ev"] - 0.92) < 1e-6
    assert ou[0]["line"] == 2.5


# ── 批量与汇总 ──────────────────────────────────────────────

def test_run_summary(tmp_path, cfg):
    engine, conn = _engine(tmp_path, cfg)
    result = engine.run([make_analysis_record(), make_analysis_record("1002")])
    conn.close()
    s = result["summary"]
    assert s["total_matches"] == 2
    assert s["total_candidates"] == len(result["candidates"])
    assert s["by_market_type"]["1x2"] >= 2   # 聚合后 home/draw 两个合同
    assert s["by_market_type"]["ah"] >= 1
    assert s["by_market_type"]["ou"] >= 1
    # 1002 无报价 → 无候选
    assert s["matches_with_candidates"] == 1


def test_run_no_candidates(tmp_path, cfg):
    """无任何报价（空表）→ 无候选 + summary 正确。
    注：市场有正抽水（overround>1）时，三向概率和为 1 的模型对完整报价
    必然存在一个方向 EV>0（Σp=1 > Σ1/odds），故"无候选"仅出现在无报价场景。"""
    engine, conn = _engine(tmp_path, cfg, with_quotes=False)
    result = engine.run([make_analysis_record()])
    conn.close()
    assert result["candidates"] == []
    assert result["summary"]["matches_with_candidates"] == 0
    assert result["summary"]["total_candidates"] == 0


def test_cap_quotes(tmp_path, cfg):
    cfg["max_quotes_per_match"] = 1  # 构造前设置
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    # 每市场类型最多 1 条（按 EV 降序）→ 1x2 只留 EV 最大的
    assert len([c for c in cands if c["market_type"] == "1x2"]) == 1
    assert [c for c in cands if c["market_type"] == "1x2"][0]["ev"] == 0.1118


def test_engine_uses_analysis_only_for_model(tmp_path, cfg):
    """阶段 5 的模型概率只来自 analysis 记录（不查模型文件/赔率库算模型）。"""
    engine, conn = _engine(tmp_path, cfg)
    rec = make_analysis_record()
    rec["model"]["p_1x2"] = [0.9, 0.05, 0.05]  # 修改 analysis 即改变输出
    cands = engine.evaluate_match(rec)
    conn.close()
    home = next(c for c in cands if c["selection"] == "home")
    assert home["executable_quote"]["bookmaker"] == "36*"          # best
    assert home["fallback_quotes"][0]["bookmaker"] == "10*"        # 降为 fallback
    assert abs(home["ev"] - (0.9 * 2.18 - 1)) < 1e-6               # 用 analysis 的 p_model，非重算
    assert abs(home["fallback_quotes"][0]["odds"] - 2.0) < 1e-9


# ═══════════════ Contract 聚合与 Top-K（2026-08-15） ═══════════════

def _add_1x2(conn, match_id, company_id, name, odds, ts="2026-08-11 11:00:00"):
    """插入一条 1x2 报价（odds=(home,draw,away)）。"""
    conn.execute(
        """INSERT INTO odds_1x2 (match_id, company_name, company_id,
            live_home_win, live_draw, live_away_win, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (match_id, name, company_id, odds[0], odds[1], odds[2], ts))
    conn.commit()


def _add_ah(conn, match_id, company_id, name, line, hw, aw, ts="2026-08-11 11:00:00"):
    conn.execute(
        """INSERT INTO odds_asian_current (match_id, company_name, company_id,
            live_handicap_value, live_home_water, live_away_water, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (match_id, name, company_id, line, hw, aw, ts))
    conn.commit()


def _add_ou(conn, match_id, company_id, name, line, ow, uw, ts="2026-08-11 11:00:00"):
    conn.execute(
        """INSERT INTO odds_overdown_current (match_id, company_name, company_id,
            live_total_line_value, live_over_water, live_under_water, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (match_id, name, company_id, line, ow, uw, ts))
    conn.commit()


def test_contract_top_k_ten_bookmakers(tmp_path, cfg):
    """A. 同一 contract 10 家 bookmaker → 只留 Top K=3（best + 2 fallback）。"""
    engine, conn = _engine(tmp_path, cfg)
    # 10 家公司 home odds 递增（EV 递增），draw/away 低赔 → 只有 home 有候选
    for i in range(10):
        odds = (2.0 + i * 0.05, 1.1, 1.1)
        _add_1x2(conn, "1001", f"c{i}", f"B{i}", odds,
                 ts=f"2026-08-11 1{i}:00:00")
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    homes = [c for c in cands if c["market_type"] == "1x2" and c["selection"] == "home"]
    assert len(homes) == 1                      # 同一合同只输出 1 条候选
    h = homes[0]
    assert h["quote_count"] == 12               # 聚合前报价数（fixture 2 家 + 新增 10 家）
    assert h["contract"] == {"match_id": "1001", "market_type": "1x2",
                             "selection": "home", "line": None}
    # best 是 EV 最高者（odds 2.45 → EV = 0.51×2.45−1 = 0.2495）
    assert h["executable_quote"]["company_id"] == "c9"
    assert len(h["fallback_quotes"]) == 2       # Top 3 → 2 个 fallback
    assert [q["company_id"] for q in h["fallback_quotes"]] == ["c8", "c7"]


def test_contract_line_not_merged_ah(tmp_path, cfg):
    """B. AH 不同 line（0.5 vs 0.75）绝不合并。"""
    engine, conn = _engine(tmp_path, cfg)
    _add_ah(conn, "1001", "a2", "亚2", 0.75, 1.10, 0.80)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    ah = [c for c in cands if c["market_type"] == "ah"]
    pairs = {(c["selection"], c["line"]) for c in ah}
    assert ("home_cover", 0.5) in pairs         # 0.5 线 home 候选
    assert ("away_cover", 0.75) in pairs        # 0.75 线候选在 away 侧（EV=0.15）
    # 不同 line 未合并：home_cover 只属于 0.5 线一个合同
    assert [c["line"] for c in ah if c["selection"] == "home_cover"] == [0.5]


def test_contract_line_not_merged_ou_quarter(tmp_path, cfg):
    """B. OU quarter-line：Over 2.5 与 Over 2.75 是不同合同。"""
    engine, conn = _engine(tmp_path, cfg)
    _add_ou(conn, "1001", "o2", "大2", 2.75, 0.92, 0.92)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    under = [c for c in cands if c["market_type"] == "ou" and c["selection"] == "under"]
    assert sorted(c["line"] for c in under) == [2.5, 2.75]


def test_contract_selection_not_merged(tmp_path, cfg):
    """C. 同一 line 下 home_cover 与 away_cover 是不同合同（方向严格区分）。"""
    engine, conn = _engine(tmp_path, cfg)
    conn.execute("UPDATE odds_asian_current SET live_away_water = 1.20 "
                 "WHERE match_id = '1001'")     # away EV = 0.5×1.2−0.5 = 0.1 > 0
    conn.commit()
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    ah = [c for c in cands if c["market_type"] == "ah"]
    sels = sorted(c["selection"] for c in ah)
    assert sels == ["away_cover", "home_cover"]  # 两条独立候选，未合并
    assert len({c["contract"]["selection"] for c in ah}) == 2


def test_contract_market_not_merged(tmp_path, cfg):
    """D. 1x2 / AH / OU 是不同市场，绝不互相合并。"""
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    types = {c["contract"]["market_type"] for c in cands}
    assert types == {"1x2", "ah", "ou"}
    # 1x2 home(line=None) 与 ah home_cover(line=0.5) 虽同方向词但不合并
    keys = {(c["contract"]["market_type"], c["contract"]["selection"],
             c["contract"]["line"]) for c in cands}
    assert ("1x2", "home", None) in keys
    assert ("ah", "home_cover", 0.5) in keys
    assert ("ou", "under", 2.5) in keys


def test_bookmaker_identity_preserved(tmp_path, cfg):
    """E. company_id 稳定保留（best 与 fallback 都带），不只用展示名。"""
    engine, conn = _engine(tmp_path, cfg)
    for i in range(5):
        _add_1x2(conn, "1001", f"cid-{i:04d}", f"展示名{i}", (2.2 + i * 0.02, 1.1, 1.1))
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    home = next(c for c in cands if c["market_type"] == "1x2" and c["selection"] == "home")
    q = home["executable_quote"]
    assert q["company_id"] == "cid-0004"         # 稳定 ID 非展示名
    assert q["bookmaker"] == "展示名4"
    assert all(fq["company_id"] for fq in home["fallback_quotes"])
    assert len({fq["company_id"] for fq in [q] + home["fallback_quotes"]}) == 3


def test_ev_threshold_aligned_and_filtered(tmp_path, cfg):
    """F. min_ev 阈值正确过滤；且 Stage 5 默认阈值与 Stage 7 同源（0.05）。"""
    from project_config import DECISION_MIN_EV
    from stage5_value.config import DEFAULT_CONFIG as D5
    from stage7_decision.config import DEFAULT_CONFIG as D7
    assert DECISION_MIN_EV == 0.05
    assert D5["min_ev"] == D7["min_ev"] == DECISION_MIN_EV  # 单一来源，无漂移

    cfg["min_ev"] = 0.05
    engine, conn = _engine(tmp_path, cfg)
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    assert all(c["ev"] > 0.05 for c in cands)
    one2 = [c for c in cands if c["market_type"] == "1x2"]
    assert len(one2) == 1 and one2[0]["selection"] == "home"


def test_fallback_sorted_by_ev_then_freshness(tmp_path, cfg):
    """G. fallback 排序：EV 降序为主，同 EV 时报价时间新者优先。"""
    engine, conn = _engine(tmp_path, cfg)
    # A: odds 2.18 → EV 0.1118（旧时间）；B/C: odds 2.22 → EV 0.1322（B 旧 C 新）
    _add_1x2(conn, "1001", "cA", "A", (2.18, 1.1, 1.1), ts="2026-08-11 10:00:00")
    _add_1x2(conn, "1001", "cB", "B", (2.22, 1.1, 1.1), ts="2026-08-11 09:00:00")
    _add_1x2(conn, "1001", "cC", "C", (2.22, 1.1, 1.1), ts="2026-08-11 11:00:00")
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    home = next(c for c in cands if c["market_type"] == "1x2" and c["selection"] == "home")
    order = [home["executable_quote"]["company_id"]] + \
            [q["company_id"] for q in home["fallback_quotes"]]
    # Top K=3：cA 被裁剪；fixture 36*（c1）与 A 同 EV 但 timestamp 更新 → 保留在前
    assert order == ["cC", "cB", "c1"]


def test_quote_missing_fields_safe(tmp_path, cfg):
    """H. 报价缺 timestamp / company_id 时安全处理（排序不崩、字段保留）。"""
    engine, conn = _engine(tmp_path, cfg)
    # 三条报价：一条完全无 timestamp / company_id
    conn.execute(
        """INSERT INTO odds_1x2 (match_id, company_name, live_home_win,
            live_draw, live_away_win)
           VALUES ('1001', '无字段公司', 2.30, 1.1, 1.1)""")
    conn.commit()
    cands = engine.evaluate_match(make_analysis_record())
    conn.close()
    home = next(c for c in cands if c["market_type"] == "1x2" and c["selection"] == "home")
    assert home["quote_count"] == 3
    all_q = [home["executable_quote"]] + home["fallback_quotes"]
    assert len(all_q) == 3                       # 不崩溃、全部保留
    nofield = next(q for q in all_q if q["company_id"] is None)
    assert nofield["bookmaker"] == "无字段公司"
    assert nofield["timestamp"] is None
    # 无字段报价 odds 2.30 → EV 0.173 最大 → 是 best
    assert home["executable_quote"]["company_id"] is None



def test_aggregation_scale_output(tmp_path, cfg):
    """规模：大量 bookmaker 报价 → 输出 O(contracts×K)，而非 O(quotes)。

    50 家公司 × 3 selection = 150 条合格报价 → 3 contracts × K=3 = 9 条输出。
    """
    engine, conn = _engine(tmp_path, cfg, with_quotes=False)
    for i in range(50):
        odds = (2.5, 3.6, 5.0)                    # home/draw/away 均有 EV>0
        _add_1x2(conn, "1001", f"cid{i:04d}", f"B{i:04d}", odds)
    result = engine.run([make_analysis_record()])
    conn.close()
    s = result["summary"]
    cands = result["candidates"]
    assert len(cands) == 3                        # 3 contracts × 1 条候选
    assert sum(1 + len(c.get("fallback_quotes") or []) for c in cands) == 9  # 3×K=9
    assert s["raw_quote_candidates"] == 150       # 原始 150 条报价候选
    assert s["eligible_candidates"] == 150
    assert s["unique_contracts"] == 3
    assert s["quotes_after_top_k"] == 9
    assert s["filtered_invalid"] == 0
    assert s["filtered_low_ev"] == 0
    assert s["compression_ratio"] == round(150 / 9, 2)


def test_summary_explosion_stats(tmp_path, cfg):
    """summary 新统计字段对账：raw = invalid + low_ev + eligible。"""
    engine, conn = _engine(tmp_path, cfg)
    # 无效报价：odds<=1（被 invalid 过滤）
    _add_1x2(conn, "1001", "bad", "无效", (1.0, 3.6, 4.5))
    # 低 EV 报价：draw odds 1.1 → EV=0.28×1.1−1=−0.692（被 low_ev 过滤）
    _add_1x2(conn, "1001", "low", "低EV", (2.18, 1.1, 4.5))
    result = engine.run([make_analysis_record()])
    conn.close()
    s = result["summary"]
    assert s["raw_quote_candidates"] == s["filtered_invalid"] +         s["filtered_low_ev"] + s["eligible_candidates"]
    assert s["filtered_invalid"] == 1             # 仅 odds<=1 的 home 方向
    assert s["filtered_low_ev"] >= 2             # (1.1)draw + (4.5)away
    assert s["total_candidates"] == len(result["candidates"])
    assert s["matches_with_candidates"] == 1
