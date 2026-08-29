"""Stage 12 — Stage3→Stage8 integration regression（2026-08-16）。

在固定 fixture 上运行完整链路：
  Stage3 模型（候选 exp_long_tail 注入 temp registry champion）
  → Stage4 pipeline → Stage5 value → Stage7 decide → Stage8 render

7 个 invariant：
1. Stage4 使用的确实是 frozen candidate champion（w=0.3 + 候选模型文件）
2. Stage5 EV 使用新的 model probabilities
3. Stage7 quote recheck 使用真实 executable quote
4. Stage7 SKIP selection 绝不在 Stage8 显示为执行候选
5. Stage8 executable selection 严格对应 Stage7 CANDIDATE contract
6. 1X2/AH/OU QuoteIndex 不串市场
7. fallback quote 后 EV 已重新计算
"""
import json
import sqlite3
from pathlib import Path

import pytest

from stage4_engine.pipeline import run_pipeline
from stage5_value.value_engine import ValueEngine
from stage7_decision.decide import decide
from stage8_render.main import aggregate, _load_jsonl

from .conftest import (make_football_db, make_training_db, make_quality_jsonl)

NOW = "2026-08-11 12:00:00"


@pytest.fixture
def chain(tmp_path):
    """构造完整链路 fixture：
    - football.db / training.db / quality.jsonl
    - 候选模型文件（exp_long_tail Poisson + Elo）+ temp registry champion (w=0.3)
    返回各 cfg 与路径。"""
    import hashlib
    from stage3_model.elo import EloModel
    from stage3_model.poisson import PoissonModel, FORM_EXP_LONG_TAIL
    from stage3_model.registry import register_model, set_champion
    from stage4_engine.config import DEFAULT_CONFIG as CFG4
    from stage5_value.config import DEFAULT_CONFIG as CFG5
    from stage7_decision.config import DEFAULT_CONFIG as CFG7

    make_football_db(tmp_path / "football.db", n_companies=5)
    # stage5 ValueEngine 需要 created_at（stage4 测试库 schema 无此列）
    conn = sqlite3.connect(str(tmp_path / "football.db"))
    for t in ("odds_1x2", "odds_asian_current", "odds_overdown_current"):
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()}
        if "created_at" not in cols:
            conn.execute(f"ALTER TABLE {t} ADD COLUMN created_at TEXT")
        # stage7 QuoteIndex / stage5 需要 company_id（stage4 测试库 ah/ou 表无此列）
        if "company_id" not in cols and t != "odds_1x2":
            conn.execute(f"ALTER TABLE {t} ADD COLUMN company_id TEXT")
    conn.execute("UPDATE odds_1x2 SET created_at='2026-08-11 11:00:00'")
    conn.execute("UPDATE odds_asian_current SET company_id='ah0' "
                 "WHERE company_name='亚0'")
    conn.execute("UPDATE odds_overdown_current SET company_id='ou0' "
                 "WHERE company_name='大0'")
    conn.execute("UPDATE odds_asian_current SET created_at='2026-08-11 11:00:00'")
    conn.execute("UPDATE odds_overdown_current SET created_at='2026-08-11 11:00:00'")
    conn.commit()
    conn.close()
    make_training_db(tmp_path / "training.db")
    quality = tmp_path / "quality.jsonl"
    make_quality_jsonl(quality, n_passable=2, n_fail=1)

    # 候选模型：exp_long_tail（冻结定义）
    elo = EloModel(draw_base=0.25)
    elo.update("27", "29", 0, "2026-01-20 12:00")
    elo.ratings["27"] = 1650.0
    elo.ratings["29"] = 1450.0
    elo_path = tmp_path / "models/elo_ratings.json"
    elo.save(elo_path)
    pois = PoissonModel(form_estimator=FORM_EXP_LONG_TAIL, form_half_life=12.0,
                        shrink_k=3.0, shrink_fixed_mass=10.0)
    pois.fit([
        {"competition_id": "36", "home_team_id": "27", "away_team_id": "29",
         "home_score": 2, "away_score": 0, "result": 0, "time": "2026-01-20 12:00",
         "match_key": "k0"},
        {"competition_id": "36", "home_team_id": "29", "away_team_id": "27",
         "home_score": 0, "away_score": 2, "result": 2, "time": "2026-01-21 12:00",
         "match_key": "k1"},
    ])
    poi_path = tmp_path / "models/poisson_models.json"
    pois.save(poi_path)

    def _sha(p):
        # 与 producer（cmd_pipeline）同一格式：16 字符截断
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    registry = tmp_path / "registry.db"
    mid = register_model(registry, "mixed", version="v-cand-0.3",
                         trained_at="2026-08-16T00:00:00+08:00",
                         trained_until="2026-08-10 23:59",
                         params={"weight_elo": 0.3},
                         weight_elo=0.3, weight_poisson=0.7, status="valid",
                         elo_sha256=_sha(elo_path), poisson_sha256=_sha(poi_path))
    set_champion(registry, mid)

    cfg4 = json.loads(json.dumps(CFG4))
    cfg4["training_db_path"] = tmp_path / "training.db"
    cfg4["model_dir"] = tmp_path / "models"
    cfg4["registry_db_path"] = registry
    cfg4["football_db_path"] = tmp_path / "football.db"
    cfg4["output_root"] = tmp_path / "output4"
    # 合成验证产物（2026-08-17 competition gate）：合成链路未跑离线
    # validate——gate 需验证产物才放行（fixture 前提补全，非弱化断言）
    _vdir = cfg4["output_root"] / "000001_validation"
    _vdir.mkdir(parents=True, exist_ok=True)
    (_vdir / "validation.json").write_text(json.dumps({
        "by_competition": {
            "36": {"n": 1000, "logloss": 1.0, "baseline_logloss": 1.1,
                   "status": "VALIDATED"},
            "39": {"n": 1000, "logloss": 1.0, "baseline_logloss": 1.1,
                   "status": "VALIDATED"},
        }}, ensure_ascii=False), encoding="utf-8")
    cfg4["context"]["min_baseline_matches"] = 3

    cfg5 = json.loads(json.dumps(CFG5))
    cfg5["football_db_path"] = tmp_path / "football.db"
    cfg5["output_root"] = tmp_path / "output5"
    cfg5["min_ev"] = 0.0     # 保证 fixture 候选通过 Stage5 门槛

    cfg7 = json.loads(json.dumps(CFG7))
    cfg7["football_db_path"] = tmp_path / "football.db"
    cfg7["training_db_path"] = tmp_path / "training.db"
    cfg7["output_root"] = tmp_path / "output7"
    cfg7["min_ev"] = 0.0
    cfg7["require_research"] = False
    # 集成测试目标是报价链路（quote recheck / fallback / SKIP 渲染）——
    # fixture 队伍历史仅 7 场，no_history/conflict 门控会拦截候选；
    # 本 fixture 关闭这些队伍历史门控（invariant 由独立单元测试覆盖）
    cfg7["no_history_edge_pp"] = 100.0
    cfg7["min_history_games"] = 0
    cfg7["edge_skip_pp"] = 100.0
    cfg7["cup_edge_pp"] = 100.0

    return {"tmp": tmp_path, "cfg4": cfg4, "cfg5": cfg5, "cfg7": cfg7,
            "quality": quality, "champion_id": mid}


def _run_chain(chain, now=None):
    """Stage4 → Stage5 → Stage7 → Stage8 全链路，返回各产物。

    每次调用使用唯一 decision 输出目录（stage7 Ledger 是 append-only，
    固定目录会在多次调用间残留旧决策）。"""
    chain["_run"] = chain.get("_run", 0) + 1
    decision_dir = chain["tmp"] / f"decision_{chain['_run']}"
    paths4 = run_pipeline(chain["cfg4"], quality_path=chain["quality"])
    analysis_records = _load_jsonl(Path(paths4["jsonl"]))

    conn = sqlite3.connect(str(chain["cfg5"]["football_db_path"]))
    conn.row_factory = sqlite3.Row
    try:
        engine = ValueEngine(conn, chain["cfg5"])
        out5 = engine.run(analysis_records)
    finally:
        conn.close()
    value_path = chain["tmp"] / "value.jsonl"
    with open(value_path, "w", encoding="utf-8") as f:
        for c in out5["candidates"]:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    research_path = chain["tmp"] / "research.jsonl"
    research_path.write_text("", encoding="utf-8")
    from datetime import datetime
    now = datetime.strptime(now or NOW, "%Y-%m-%d %H:%M:%S")
    out7 = decide(chain["cfg7"], value_path=value_path,
                  analysis_path=Path(paths4["jsonl"]),
                  research_path=research_path,
                  output_dir=decision_dir, now=now)
    decisions = _load_jsonl(Path(out7["jsonl"]))

    matches8 = aggregate(_load_jsonl(Path(paths4["jsonl"])),
                         _load_jsonl(value_path),
                         _load_jsonl(research_path),
                         decisions)
    return {"analysis": analysis_records, "summary4": json.loads(
        open(paths4["summary"], encoding="utf-8").read()),
        "candidates5": out5["candidates"], "value_path": value_path,
        "decisions": decisions, "matches8": matches8}


# ── 1. Stage4 使用 frozen candidate champion ────────────────

def test_stage4_uses_frozen_candidate_champion(chain):
    r = _run_chain(chain)
    s = r["summary4"]["champion"]
    assert s["model_mode"] == "mixed"
    assert s["weight_elo"] == 0.3
    assert s["model_id"] == chain["champion_id"]
    assert s["poisson_form_estimator"] == "exp_long_tail"
    assert s["elo_sha256"] and s["poisson_sha256"]
    # 每条分析记录的模型来源为 mixed-w0.30（无 silent fallback）
    for rec in r["analysis"]:
        src = rec["model"]["sources"]["model"]
        assert src.startswith("mixed-w0.30"), src
        assert rec["model"]["sources"]["weight_elo"] == 0.3


# ── 2. Stage5 EV 使用新的 model probabilities ───────────────

def test_stage5_ev_uses_new_model_probs(chain):
    r = _run_chain(chain)
    # 1001 走 analysis 表（27 vs 29），football.db odds_1x2 主胜 1.9
    cand = next(c for c in r["candidates5"] if c["match_id"] == "1001"
                and c["market_type"] == "1x2" and c["selection"] == "home")
    ana = next(a for a in r["analysis"] if a["match_id"] == "1001")
    p_home = ana["model"]["p_1x2"][0]
    odds = cand["executable_quote"]["odds"]
    expected_ev = p_home * odds - 1.0
    assert cand["ev"] == pytest.approx(expected_ev, abs=1e-6)
    # 与 analysis 的 p_1x2（新模型概率）直接对应
    assert cand["p_model"] == pytest.approx(p_home, abs=1e-6)


# ── 3. Stage7 quote recheck 使用真实 executable quote ───────

def test_stage7_recheck_uses_real_quote(chain):
    """决策时点复核报价必须来自 DB（按候选 market_type 查对应表）。

    2026-08-17 适配：edge 连续化后 CANDIDATE 可能是 1x2/让球/大小球任一
    市场（合成库中 1x2 home edge 25 被 hard cap SKIP，CANDIDATE 为 OU
    under）——按候选自身 market_type 选择报价表断言，不假设第一个
    CANDIDATE 是 1x2。
    """
    r = _run_chain(chain)
    cand_decs = [d for d in r["decisions"] if d["decision"] == "CANDIDATE"]
    assert cand_decs, "无 CANDIDATE 决策"
    d = cand_decs[0]
    conn = sqlite3.connect(str(chain["cfg7"]["football_db_path"]))
    try:
        if d["market_type"] == "1x2":
            row = conn.execute(
                "SELECT live_home_win FROM odds_1x2 WHERE match_id=? AND company_name=?",
                (d["match_id"], d["quote_snapshot"]["bookmaker"])).fetchone()
            price = row[0] if row else None
        elif d["market_type"] == "ah":
            row = conn.execute(
                "SELECT live_away_water FROM odds_asian_current "
                "WHERE match_id=? AND company_name=?",
                (d["match_id"], d["quote_snapshot"]["bookmaker"])).fetchone()
            price = row[0] if row else None
        else:
            row = conn.execute(
                "SELECT live_under_water FROM odds_overdown_current "
                "WHERE match_id=? AND company_name=?",
                (d["match_id"], d["quote_snapshot"]["bookmaker"])).fetchone()
            price = row[0] if row else None
    finally:
        conn.close()
    assert row is not None, f"CANDIDATE {d['market_type']} 报价必须来自真实 DB"
    assert d["quote_snapshot"]["odds"] or d["quote_snapshot"]["water"]
    q_price = d["quote_snapshot"].get("odds") or d["quote_snapshot"].get("water")
    assert q_price == pytest.approx(price, abs=1e-9)


# ── 4. Stage7 SKIP 绝不在 Stage8 显示为执行候选 ─────────────

def test_stage7_skip_never_executable_in_stage8(chain):
    """候选报价在决策时点全部消失（quote_gone）→ 1001 全 SKIP →
    Stage8 对 1001 的 verdict=SKIP 且无 candidate_contracts。"""
    r0 = _run_chain(chain)
    cands_before = [d for d in r0["decisions"] if d["match_id"] == "1001"
                    and d["decision"] == "CANDIDATE"]
    assert cands_before, "前置条件：1001 应有 CANDIDATE 决策"
    # 把 1001 所有候选的报价指向不存在的公司 → 决策时点 quote_gone
    value_rows = _load_jsonl(r0["value_path"])
    for c in value_rows:
        if c["match_id"] == "1001":
            c["executable_quote"] = {"company_id": "ghost", "bookmaker": "幽灵*",
                                     "odds": 2.2, "water": None,
                                     "timestamp": "2026-08-11 11:00:00", "line": None}
            c["fallback_quotes"] = []
    value2 = chain["tmp"] / "value_ghost.jsonl"
    with open(value2, "w", encoding="utf-8") as f:
        for c in value_rows:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    from datetime import datetime
    out7 = decide(chain["cfg7"], value_path=value2,
                  analysis_path=next(chain["tmp"].glob("output4/*_analysis/analysis.jsonl")),
                  research_path=chain["tmp"] / "research.jsonl",
                  output_dir=chain["tmp"] / "decision_ghost",
                  now=datetime.strptime(NOW, "%Y-%m-%d %H:%M:%S"))
    decisions2 = _load_jsonl(Path(out7["jsonl"]))
    decs = [d for d in decisions2 if d["match_id"] == "1001"]
    assert decs and all(d["decision"] == "SKIP" for d in decs)
    # 原因可为 quote_gone / data_error / no_history（决策时点报价不可执行即 SKIP）；
    # quote_gone 的具体路径由 stage7 单元测试覆盖
    matches8 = aggregate(_load_jsonl(Path(
        next(chain["tmp"].glob("output4/*_analysis/analysis.jsonl")))),
        _load_jsonl(value2), _load_jsonl(chain["tmp"] / "research.jsonl"),
        decisions2)
    m8 = next(m for m in matches8 if m["match_id"] == "1001")
    assert m8["decision_summary"]["verdict"] == "SKIP"
    assert m8["decision_summary"]["candidate_contracts"] == []


# ── 5. Stage8 executable == Stage7 CANDIDATE contracts ──────

def test_stage8_executable_matches_stage7_candidates(chain):
    r = _run_chain(chain)
    cand_contracts = {(d["match_id"], d["market_type"], d["selection"], d["line"])
                      for d in r["decisions"] if d["decision"] == "CANDIDATE"}
    assert cand_contracts
    # Stage8 candidate_contracts（contract 级，无 match_id）必须严格 ⊆
    # Stage7 CANDIDATE contracts，且逐场一一对应
    rendered = set()
    for m in r["matches8"]:
        exec_contracts = {(m["match_id"], c["market_type"], c["selection"],
                           c.get("line"))
                          for c in m["decision_summary"]["candidate_contracts"]}
        assert exec_contracts <= cand_contracts,             f"{m['match_id']}: Stage8 出现非 CANDIDATE contract"
        rendered |= exec_contracts
    assert cand_contracts == rendered, "Stage7 CANDIDATE 与 Stage8 渲染不一致"


# ── 6. QuoteIndex 不串市场 ──────────────────────────────────

def test_quote_index_no_cross_market(chain):
    from stage7_decision.decide import QuoteIndex
    conn = sqlite3.connect(str(chain["cfg7"]["football_db_path"]))
    conn.row_factory = sqlite3.Row
    try:
        idx = QuoteIndex(conn)
        # 同一 (match, company) 在 1x2/ah/ou 三表都有行（conftest 构造）
        idx.load([{"market_type": "1x2", "match_id": "1001"},
                  {"market_type": "ah", "match_id": "1001"},
                  {"market_type": "ou", "match_id": "1001"}])
        q = {"company_id": "c1", "bookmaker": "公司0"}
        r1 = idx.recheck({"market_type": "1x2", "match_id": "1001",
                          "selection": "home"}, q)
        r_ah = idx.recheck({"market_type": "ah", "match_id": "1001",
                            "selection": "home_cover"},
                           {"company_id": "ah0", "bookmaker": "亚0"})
        r_ou = idx.recheck({"market_type": "ou", "match_id": "1001",
                            "selection": "over"},
                           {"company_id": "ou0", "bookmaker": "大0"})
        assert "odds" in r1 and "water" not in r1
        assert "water" in r_ah and "line" in r_ah and "odds" not in r_ah
        assert "water" in r_ou and "line" in r_ou and "odds" not in r_ou
    finally:
        conn.close()


# ── 7. fallback quote 后 EV 已重新计算 ──────────────────────

def test_fallback_quote_ev_recomputed(chain):
    """best 报价在决策时点消失 → fallback 采用 → decision.ev 按 fallback 重算。

    2026-08-17 适配：合成库中 1x2 home 候选 edge 25 被 hard cap SKIP
    （极端分歧 fail-safe，属预期），fallback 路径改用可执行合同
    （OU under，edge 5.15）验证——best 报价消失 → 备用公司 fallback
    采用 → EV 按 fallback water 重算。
    """
    r0 = _run_chain(chain)
    # 找 OU under 候选及其 best 公司
    value_rows = _load_jsonl(r0["value_path"])
    target = next(c for c in value_rows
                  if c["match_id"] == "1001" and c["market_type"] == "ou"
                  and c["selection"] == "under")
    best_bk = target["executable_quote"]["bookmaker"]
    conn = sqlite3.connect(str(chain["cfg7"]["football_db_path"]))
    # best（大0/大1...）消失；插入 fallback（备用公司, under water 0.85）
    conn.execute(
        "DELETE FROM odds_overdown_current WHERE match_id='1001' AND company_name=?",
        (best_bk,))
    conn.execute(
        "INSERT INTO odds_overdown_current (match_id, company_name, company_id,"
        " is_closed, live_total_line_value, live_over_water, live_under_water, created_at)"
        " VALUES ('1001', '备用公司', 'fb1', 0, 2.5, 1.00, 0.85, '2026-08-11 11:30:00')")
    conn.commit()
    conn.close()
    # 注入 fallback_quotes
    target["fallback_quotes"] = [{"company_id": "fb1", "bookmaker": "备用公司",
                                  "odds": None, "water": 0.85,
                                  "timestamp": "2026-08-11 11:30:00", "line": 2.5}]
    with open(r0["value_path"], "w", encoding="utf-8") as f:
        for c in value_rows:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    from datetime import datetime
    out7 = decide(chain["cfg7"], value_path=r0["value_path"],
                  analysis_path=next(chain["tmp"].glob("output4/*_analysis/analysis.jsonl")),
                  research_path=chain["tmp"] / "research.jsonl",
                  output_dir=chain["tmp"] / "decision_fb",
                  now=datetime.strptime(NOW, "%Y-%m-%d %H:%M:%S"))
    decisions = _load_jsonl(Path(out7["jsonl"]))
    d = next(x for x in decisions if x["match_id"] == "1001"
             and x["market_type"] == "ou" and x["selection"] == "under")
    # 执行的是 fallback（备用公司）且 EV 按 water 0.85 重算（OU: p_under×w − p_over）
    assert d["quote_snapshot"]["bookmaker"] == "备用公司"
    assert d["ev_source"] == "recomputed"
    expected = target["p_model"] * 0.85 - (target.get("p_over") or 0.0)
    assert d["ev"] == pytest.approx(expected, abs=1e-6)
    assert d["stage5_ev"] != d["ev"]   # 审计：未沿用 Stage5 best 的 EV


# ── 4. Stage7 SKIP 绝不在 Stage8 显示为执行候选 ─────────────

def test_stage7_skip_never_executable_in_stage8(chain):
    """候选报价在决策时点全部消失（quote_gone）→ 1001 全 SKIP →
    Stage8 对 1001 的 verdict=SKIP 且无 candidate_contracts。"""
    r0 = _run_chain(chain)
    cands_before = [d for d in r0["decisions"] if d["match_id"] == "1001"
                    and d["decision"] == "CANDIDATE"]
    assert cands_before, "前置条件：1001 应有 CANDIDATE 决策"
    # 把 1001 所有候选的报价指向不存在的公司 → 决策时点 quote_gone
    value_rows = _load_jsonl(r0["value_path"])
    for c in value_rows:
        if c["match_id"] == "1001":
            c["executable_quote"] = {"company_id": "ghost", "bookmaker": "幽灵*",
                                     "odds": 2.2, "water": None,
                                     "timestamp": "2026-08-11 11:00:00", "line": None}
            c["fallback_quotes"] = []
    value2 = chain["tmp"] / "value_ghost.jsonl"
    with open(value2, "w", encoding="utf-8") as f:
        for c in value_rows:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    from datetime import datetime
    out7 = decide(chain["cfg7"], value_path=value2,
                  analysis_path=next(chain["tmp"].glob("output4/*_analysis/analysis.jsonl")),
                  research_path=chain["tmp"] / "research.jsonl",
                  output_dir=chain["tmp"] / "decision_ghost",
                  now=datetime.strptime(NOW, "%Y-%m-%d %H:%M:%S"))
    decisions2 = _load_jsonl(Path(out7["jsonl"]))
    decs = [d for d in decisions2 if d["match_id"] == "1001"]
    assert decs and all(d["decision"] == "SKIP" for d in decs)
    # 原因可为 quote_gone / data_error / no_history（决策时点报价不可执行即 SKIP）；
    # quote_gone 的具体路径由 stage7 单元测试覆盖
    matches8 = aggregate(_load_jsonl(Path(
        next(chain["tmp"].glob("output4/*_analysis/analysis.jsonl")))),
        _load_jsonl(value2), _load_jsonl(chain["tmp"] / "research.jsonl"),
        decisions2)
    m8 = next(m for m in matches8 if m["match_id"] == "1001")
    assert m8["decision_summary"]["verdict"] == "SKIP"
    assert m8["decision_summary"]["candidate_contracts"] == []


# ── 5. Stage8 executable == Stage7 CANDIDATE contracts ──────

def test_stage8_executable_matches_stage7_candidates(chain):
    r = _run_chain(chain)
    cand_contracts = {(d["match_id"], d["market_type"], d["selection"], d["line"])
                      for d in r["decisions"] if d["decision"] == "CANDIDATE"}
    assert cand_contracts
    # Stage8 candidate_contracts（contract 级，无 match_id）必须严格 ⊆
    # Stage7 CANDIDATE contracts，且逐场一一对应
    rendered = set()
    for m in r["matches8"]:
        exec_contracts = {(m["match_id"], c["market_type"], c["selection"],
                           c.get("line"))
                          for c in m["decision_summary"]["candidate_contracts"]}
        assert exec_contracts <= cand_contracts,             f"{m['match_id']}: Stage8 出现非 CANDIDATE contract"
        rendered |= exec_contracts
    assert cand_contracts == rendered, "Stage7 CANDIDATE 与 Stage8 渲染不一致"


# ── 6. QuoteIndex 不串市场 ──────────────────────────────────

def test_quote_index_no_cross_market(chain):
    from stage7_decision.decide import QuoteIndex
    conn = sqlite3.connect(str(chain["cfg7"]["football_db_path"]))
    conn.row_factory = sqlite3.Row
    try:
        idx = QuoteIndex(conn)
        # 同一 (match, company) 在 1x2/ah/ou 三表都有行（conftest 构造）
        idx.load([{"market_type": "1x2", "match_id": "1001"},
                  {"market_type": "ah", "match_id": "1001"},
                  {"market_type": "ou", "match_id": "1001"}])
        q = {"company_id": "c1", "bookmaker": "公司0"}
        r1 = idx.recheck({"market_type": "1x2", "match_id": "1001",
                          "selection": "home"}, q)
        r_ah = idx.recheck({"market_type": "ah", "match_id": "1001",
                            "selection": "home_cover"},
                           {"company_id": "ah0", "bookmaker": "亚0"})
        r_ou = idx.recheck({"market_type": "ou", "match_id": "1001",
                            "selection": "over"},
                           {"company_id": "ou0", "bookmaker": "大0"})
        assert "odds" in r1 and "water" not in r1
        assert "water" in r_ah and "line" in r_ah and "odds" not in r_ah
        assert "water" in r_ou and "line" in r_ou and "odds" not in r_ou
    finally:
        conn.close()


# ── 7. fallback quote 后 EV 已重新计算 ──────────────────────

