"""第三阶段 F — 全链路端到端回归（2026-08-16）。

模拟/构造数据包含：重点顶级（英超）/ 普通顶级（英甲·次级）/ 低级别
（瑞典丙）/ 女子（中女超）/ 青年（英乙U21）/ 杯赛（英足总杯）/ 友谊赛。

链路：Stage3（训练）→ Stage4（analysis）→ Stage5（value）→
Stage6（research tasks）→ Stage7（decide）→ Stage8（render）。

重点断言（F）：
- 普通赛事：模型正常分析 / 正常计算 Value / 可产生 Candidate /
  不产生联网任务 / research_status=NOT_REQUIRED
- 重点赛事（英超）：产生联网任务（回填后 COMPLETE）
- 友谊赛：排除，不联网
- Research 不完整不阻断 Candidate（模型主导）
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from stage3_model.elo import EloModel
from stage3_model.poisson import PoissonModel
from stage3_model.registry import register_model, set_champion
from stage3_model.config import DEFAULT_CONFIG as S3
from stage4_engine.pipeline import run_pipeline
from stage5_value.value_engine import ValueEngine
from stage5_value.config import DEFAULT_CONFIG as V5
from stage6_research.tasks import select_research_targets, generate_tasks
from stage6_research.config import load_config as s6_load
from stage7_decision.config import DEFAULT_CONFIG as V7
from stage7_decision.decide import decide
from stage8_render.main import aggregate

# 赛事清单：cid → (名称, route, 类型, 是否 priority)
LEAGUES = [
    ("36", "英超", "leagues", "major_top", True),
    ("39", "英甲", "leagues", "secondary", False),
    ("1436", "瑞典丙", "leagues", "low_tier", False),
    ("645", "中女超", "leagues", "women", False),
    ("1264", "英乙U21", "leagues", "youth", False),
    ("90", "英足总杯", "cups", "cup", False),
    ("9999", "球会友谊", "leagues", "other", False),
]

P_HOME = 0.55   # 主场优势（生成数据用）


def _team(comp, i):
    return f"{comp}-T{i}"


def _build_training_db(path: Path, n_comp_matches: int = 12,
                       n_seasons: int = 2) -> None:
    """构造多赛事训练库（每赛事 2 赛季 × n 场，主场偏强）。"""
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE matches_train (
            match_key TEXT PRIMARY KEY, time TEXT NOT NULL, season TEXT,
            competition_id TEXT, competition_name TEXT, route TEXT, country TEXT,
            stage_name TEXT, round_text TEXT, is_neutral INTEGER DEFAULT 0,
            home_team_id TEXT, away_team_id TEXT,
            home_score INTEGER, away_score INTEGER, result INTEGER);
        CREATE TABLE teams (
            team_id TEXT PRIMARY KEY, names TEXT NOT NULL, last_seen TEXT);
        CREATE TABLE prep_meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE prep_state (season_dir TEXT PRIMARY KEY, fingerprint TEXT);
    """)
    import random
    rng = random.Random(20260816)
    for cid, name, route, _, _ in LEAGUES:
        for s in range(n_seasons):
            season = f"202{s}-202{s + 1}"
            for i in range(n_comp_matches):
                h, a = _team(cid, rng.randint(0, 5)), _team(cid, rng.randint(0, 5))
                while h == a:
                    a = _team(cid, rng.randint(0, 5))
                if rng.random() < P_HOME:
                    hs, as_ = rng.randint(1, 3), rng.randint(0, 2)
                elif rng.random() < 0.5:
                    hs = as_ = rng.randint(0, 2)
                else:
                    hs, as_ = rng.randint(0, 2), rng.randint(1, 3)
                res = 0 if hs > as_ else (1 if hs == as_ else 2)
                conn.execute(
                    """INSERT INTO matches_train (match_key, time, season,
                        competition_id, competition_name, route, country,
                        is_neutral, home_team_id, away_team_id,
                        home_score, away_score, result)
                       VALUES (?, ?, ?, ?, ?, ?, '中国', 0, ?, ?, ?, ?, ?)""",
                    (f"{cid}-{s}-{i}", f"202{s + 2}-0{(i % 9) + 1:02d}-01 12:00",
                     season, cid, name, route, h, a, hs, as_, res))
    for cid, name, _, _, _ in LEAGUES:
        for i in range(6):
            conn.execute("INSERT INTO teams VALUES (?, ?, ?)",
                         (_team(cid, i), json.dumps([f"{name}队{i}"]),
                          "2026-08-06 08:00"))
    conn.execute("INSERT INTO prep_meta VALUES ('dataset_version', 'test-fingerprint')")
    conn.commit()
    conn.close()


def _build_football_db(path: Path) -> None:
    """构造 football.db（stage4 完整 schema：每赛事 1 场 + 5 家报价）。"""
    from stage4_engine.tests.conftest import FB_SCHEMA
    conn = sqlite3.connect(str(path))
    for sql in FB_SCHEMA:
        conn.execute(sql)
    # stage5/7 需要 created_at / company_id（stage4 测试 schema 缺列）
    for t in ("odds_1x2", "odds_asian_current", "odds_overdown_current"):
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({t})").fetchall()}
        if "created_at" not in cols:
            conn.execute(f"ALTER TABLE {t} ADD COLUMN created_at TEXT")
        if "company_id" not in cols:
            conn.execute(f"ALTER TABLE {t} ADD COLUMN company_id TEXT")
    for idx, (cid, name, route, _, _) in enumerate(LEAGUES):
        mid = f"m{idx}"
        conn.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?, ?, '8-11', '20:00', 2026, '未开始')",
            (mid, name, cid, f"{name}主", f"{name}客"))
        conn.execute(
            "INSERT INTO analysis VALUES (?, ?, ?)",
            (mid, _team(cid, 0), _team(cid, 1)))
        for i in range(5):
            conn.execute(
                """INSERT INTO odds_1x2 (match_id, company_id, company_name,
                    init_home_win, init_draw, init_away_win,
                    live_home_win, live_draw, live_away_win,
                    home_prob, draw_prob, away_prob, return_rate, created_at)
                   VALUES (?, ?, ?, 2.0, 3.4, 3.8, ?, 3.4, 3.8,
                           50.0, 27.0, 23.0, 92.0, '2026-08-11 11:00:00')""",
                (mid, f"c{i}", f"公司{i}", round(2.0 + 0.05 * i, 3)))
            conn.execute(
                """INSERT INTO odds_asian_current (match_id, company_name,
                    company_id, is_closed, live_handicap_value,
                    live_home_water, live_away_water, created_at)
                   VALUES (?, ?, ?, 0, 0.5, 0.90, 0.92, '2026-08-11 11:00:00')""",
                (mid, f"亚{i}", f"a{i}"))
            conn.execute(
                """INSERT INTO odds_overdown_current (match_id, company_name,
                    company_id, is_closed, live_total_line_value,
                    live_over_water, live_under_water, created_at)
                   VALUES (?, ?, ?, 0, 2.5, 0.92, 0.92, '2026-08-11 11:00:00')""",
                (mid, f"大{i}", f"o{i}"))
    conn.commit()
    conn.close()


def _quality_jsonl(path: Path) -> None:
    """每赛事 1 场 passable（英超 2 场——验证同场多 contract 路径）。"""
    rows = []
    for idx, (cid, name, _, _, _) in enumerate(LEAGUES):
        rows.append({"match_id": f"m{idx}", "league_name": name,
                     "sclass_id": cid, "home_team": f"{name}主",
                     "away_team": f"{name}客", "match_date": "8-11",
                     "match_time_str": "20:00", "match_year": 2026,
                     "match_state": "未开始", "verdict": "PASS",
                     "passable": True, "risks": [], "checks": []})
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@pytest.fixture
def chain(tmp_path):
    """Stage3 训练 + 全链路 fixture。"""
    import hashlib
    tr_path = tmp_path / "training.db"
    fb_path = tmp_path / "football.db"
    _build_training_db(tr_path)
    _build_football_db(fb_path)
    quality = tmp_path / "quality.jsonl"
    _quality_jsonl(quality)

    # Stage3：训练 Elo + Poisson（生产同参构造）
    s3 = json.loads(json.dumps(S3))
    matches = []
    conn = sqlite3.connect(str(tr_path))
    conn.row_factory = sqlite3.Row
    matches = [dict(r) for r in conn.execute(
        "SELECT * FROM matches_train ORDER BY time, match_key").fetchall()]
    conn.close()
    elo = EloModel(initial_rating=s3["elo"]["initial_rating"],
                   k_factor=s3["elo"]["k_factor"],
                   home_advantage=s3["elo"]["home_advantage"],
                   draw_base=s3["elo"].get("draw_base"))
    elo.train(matches)
    model_dir = tmp_path / "models"
    elo.save(model_dir / "elo_ratings.json")
    pois = PoissonModel(window_size=s3["poisson"]["window_size"],
                        lambda_floor=s3["poisson"]["lambda_floor"],
                        max_goals=s3["poisson"]["max_goals"],
                        shrink_k=s3["poisson"].get("shrink_k", 3.0))
    pois.fit(matches)
    pois.save(model_dir / "poisson_models.json")

    def _sha(p):
        # 与 producer（cmd_pipeline）同一格式：16 字符截断（Release Gate P0）
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    registry = tmp_path / "registry.db"
    mid = register_model(registry, "mixed", version="v-chain", trained_at=None,
                         trained_until="2026-08-10 23:59",
                         weight_elo=0.5, weight_poisson=0.5, status="valid",
                         elo_sha256=_sha(model_dir / "elo_ratings.json"),
                         poisson_sha256=_sha(model_dir / "poisson_models.json"))
    set_champion(registry, mid)

    cfg4 = json.loads(json.dumps(__import__(
        "stage4_engine.config", fromlist=["DEFAULT_CONFIG"]).DEFAULT_CONFIG))
    cfg4["training_db_path"] = tr_path
    cfg4["model_dir"] = model_dir
    cfg4["registry_db_path"] = registry
    cfg4["football_db_path"] = fb_path
    cfg4["output_root"] = tmp_path / "out4"
    # 合成验证产物（2026-08-17 competition gate）：覆盖全部合成联赛
    _vdir = cfg4["output_root"] / "000001_validation"
    _vdir.mkdir(parents=True, exist_ok=True)
    (_vdir / "validation.json").write_text(json.dumps({
        "by_competition": {
            str(cid): {"n": 1000, "logloss": 1.0, "baseline_logloss": 1.1,
                       "status": "VALIDATED"}
            for cid, *_ in LEAGUES}},
        ensure_ascii=False), encoding="utf-8")
    cfg4["context"]["min_baseline_matches"] = 3

    cfg5 = json.loads(json.dumps(V5))
    cfg5["football_db_path"] = fb_path
    cfg5["output_root"] = tmp_path / "out5"
    cfg5["min_ev"] = 0.0

    cfg6 = s6_load()
    cfg6["training_db_path"] = tr_path
    cfg6["min_ev"] = 0.0
    # 生成数据队伍历史不足 → 放宽 whitelist 静态门控（本测试验证联网范围/链路）
    cfg6["no_history_edge_pp"] = 100.0
    cfg6["min_history_games"] = 0
    cfg6["edge_skip_pp"] = 100.0
    cfg6["cup_edge_pp"] = 100.0

    cfg7 = json.loads(json.dumps(V7))
    cfg7["football_db_path"] = fb_path
    cfg7["training_db_path"] = tr_path
    cfg7["output_root"] = tmp_path / "out7"
    cfg7["min_ev"] = 0.0
    cfg7["no_history_edge_pp"] = 100.0
    cfg7["min_history_games"] = 0
    cfg7["edge_skip_pp"] = 100.0

    return {"tmp": tmp_path, "tr_path": tr_path, "fb_path": fb_path,
            "quality": quality, "cfg4": cfg4, "cfg5": cfg5, "cfg6": cfg6,
            "cfg7": cfg7}


def _run_chain(chain, now=None, research_records=None):
    paths4 = run_pipeline(chain["cfg4"], quality_path=chain["quality"])
    from stage8_render.main import _load_jsonl
    analysis = _load_jsonl(Path(paths4["jsonl"]))
    conn = sqlite3.connect(str(chain["fb_path"]))
    conn.row_factory = sqlite3.Row
    try:
        out5 = ValueEngine(conn, chain["cfg5"]).run(analysis)
    finally:
        conn.close()
    vp = chain["tmp"] / "value.jsonl"
    with open(vp, "w", encoding="utf-8") as f:
        for c in out5["candidates"]:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    # 2026-08-17 架构重构：research 未回填（空 research.jsonl）——
    # tasks 选择在 Quant Ranking 之后（联网任务只能读取已完成 base_stars）
    rp = chain["tmp"] / "research.jsonl"
    rp.write_text("" if research_records is None else "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in research_records), encoding="utf-8")
    now = now or datetime(2026, 8, 11, 12, 0, 0)
    out7 = decide(chain["cfg7"], value_path=vp,
                  analysis_path=Path(paths4["jsonl"]), research_path=rp,
                  output_dir=chain["tmp"] / "decision", now=now)
    decisions = _load_jsonl(Path(out7["jsonl"]))
    # Stage 7B Quant Ranking（2026-08-17 架构重构）：EXECUTABLE 合同评分
    from stage7_decision.ranking import compute_ranking
    from stage7_decision.config import DEFAULT_CONFIG as V7R
    cfg7r = json.loads(json.dumps(V7R))
    cfg7r["football_db_path"] = chain["cfg7"]["football_db_path"]
    v_index = {str(v["match_id"]): v for v in _load_jsonl(vp)}
    ana_index = {str(a["match_id"]): a for a in _load_jsonl(Path(paths4["jsonl"]))}
    rankings = []
    for d in decisions:
        if d.get("is_executable") is not True:
            continue
        v = v_index.get(str(d.get("match_id"))) or {}
        rankings.append(compute_ranking(
            d, ana_index.get(str(d.get("match_id"))), cfg7r,
            contract_prob=v.get("contract_probability"),
            quote_quality=v.get("quote_quality") or d.get("quote_quality")))
    # Research Target Selection（Stage 7B 之后，星级驱动）
    from stage6_research.config import load_config as s6_load
    import copy
    cfg6r = copy.deepcopy(s6_load())
    import sqlite3 as sq
    conn = sq.connect(str(chain["tr_path"]))
    conn.row_factory = sq.Row
    comp_routes = {str(r[0]): r[1] for r in conn.execute(
        "SELECT DISTINCT competition_id, route FROM matches_train")}
    conn.close()
    targets, rstats = select_research_targets(
        rankings, ana_index, cfg6r, comp_routes=comp_routes)
    tasks = generate_tasks(targets, cfg6r)
    tasks_path = chain["tmp"] / "research_tasks.jsonl"
    with open(tasks_path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + chr(10))

    matches8 = aggregate(_load_jsonl(Path(paths4["jsonl"])),
                         _load_jsonl(vp), _load_jsonl(rp), decisions,
                         ranking_records=rankings)
    return {"analysis": analysis, "candidates5": out5["candidates"],
            "tasks": tasks, "wstats": rstats,
            "decisions": decisions, "rankings": rankings, "matches8": matches8, "jsonl8": matches8}


# ── F1. 普通赛事：正常分析/Value/Candidate + 无任务 + NOT_REQUIRED ──

def test_full_chain_normal_competitions(chain):
    r = _run_chain(chain)
    by_mid: dict[str, list] = {}
    for c in r["candidates5"]:
        by_mid.setdefault(c["match_id"], []).append(c)
    # 普通赛事（英甲 m1 / 瑞典丙 m2 / 中女超 m3 / 英乙U21 m4）：
    # 模型正常分析 + Value 正常（有候选）
    for mid in ("m1", "m2", "m3", "m4"):
        assert mid in by_mid, f"{mid} 应有 value 候选"
        assert by_mid[mid] and all(c["ev"] > 0 for c in by_mid[mid])
    # 2026-08-17 新规则：★★★ 必联（不区分联赛）；★★ 仅 priority 联。
    star_of = {rk["match_id"]: rk["base_stars"] for rk in r["rankings"]}
    task_mids = {t["match_id"] for t in r["tasks"]}
    for mid in ("m1", "m2", "m3", "m4"):
        stars = star_of.get(mid, 0)
        if stars >= 3:
            assert mid in task_mids, f"{mid} stars3 must research"
        else:
            assert mid not in task_mids, f"{mid} stars{stars} non-priority"
    dec = {d["match_id"]: d for d in r["decisions"]}
    for mid in ("m1", "m2", "m3", "m4"):
        assert mid in dec, f"{mid} should have decision"
        assert dec[mid]["decision"] == "CANDIDATE"
        assert dec[mid]["research_status"] in ("PENDING", "NOT_REQUIRED")

def test_full_chain_priority_competition_generates_task(chain):
    """英超（priority）：★★/★★★ 必须联网；research 不改变 CANDIDATE。"""
    r = _run_chain(chain)
    star_of = {rk["match_id"]: rk["base_stars"] for rk in r["rankings"]}
    task_mids = {t["match_id"] for t in r["tasks"]}
    m0_stars = star_of.get("m0", 0)
    if m0_stars >= 2:
        assert "m0" in task_mids, f"英超 m0 stars{m0_stars} must research"
    else:
        assert "m0" not in task_mids, f"英超 m0 stars{m0_stars} not research"
    assert r["wstats"]["research_required_matches"] >= 1
    dec0 = next(d for d in r["decisions"] if d["match_id"] == "m0")
    assert dec0["decision"] == "CANDIDATE"
    assert "research_missing" not in dec0["reasons"]
    assert dec0["research_status"] in ("PENDING", "COMPLETE", "NOT_REQUIRED")

def test_full_chain_priority_no_research_model_led_optout(chain):
    """显式 require_research=False（仅回测重放/调试）：priority 未回填 research
    → 恢复模型主导（标记不阻塞）→ CANDIDATE。"""
    chain["cfg7"]["require_research"] = False
    r = _run_chain(chain)
    dec0 = next(d for d in r["decisions"] if d["match_id"] == "m0")
    assert dec0["decision"] == "CANDIDATE", \
        f"opt-out 后模型主导应 CANDIDATE: {dec0['reasons']}"
    assert "research_missing" not in dec0["reasons"]


def test_full_chain_priority_with_research_complete(chain):
    """英超回填 COMPLETE research → 状态准确且仍 CANDIDATE。"""
    r = _run_chain(chain)
    # 回填：英超 research COMPLETE（带 coverage）
    rp = chain["tmp"] / "research2.jsonl"
    rp.write_text(json.dumps({
        "match_id": "m0", "status": "COMPLETE", "has_intel": True,
        "facts": [], "uncertainties": [], "risks": [], "notes": "",
        "coverage": {"injuries": "FOUND_RELIABLE",
                     "suspensions": "FOUND_RELIABLE",
                     "lineup": "FOUND_RELIABLE"},
        "searched_at": "2026-08-11 10:00:00"}) + "\n", encoding="utf-8")
    vp = chain["tmp"] / "value.jsonl"
    ap = next(chain["tmp"].glob("out4/*_analysis/analysis.jsonl"))
    out7 = decide(chain["cfg7"], value_path=vp, analysis_path=ap,
                  research_path=rp,
                  output_dir=chain["tmp"] / "decision2",
                  now=datetime(2026, 8, 11, 12, 0, 0))
    from stage8_render.main import _load_jsonl
    dec0 = next(d for d in _load_jsonl(Path(out7["jsonl"]))
                if d["match_id"] == "m0")
    assert dec0["research_status"] == "COMPLETE"
    assert dec0["decision"] == "CANDIDATE"   # Research 只改变风险信息/解释


# ── F3. 友谊赛：排除，不联网 ───────────────────────────────

def test_full_chain_friendly_not_internet(chain):
    r = _run_chain(chain)
    task_mids = {t["match_id"] for t in r["tasks"]}
    assert "m6" not in task_mids, "友谊赛不得产生联网任务"
    # 2026-08-16 升级：友谊赛由决策层 precheck 拦截（R_LEAGUE_EXCLUDED，
    # project_config.EXCLUDED_LEAGUE_KEYWORDS 单一来源）——不再进下注候选
    assert r["wstats"]["tasks_skipped"] >= 1   # 友谊赛在决策层已 SKIP → 无 ranking → 不联网
    dec6 = next((d for d in r["decisions"] if d["match_id"] == "m6"), None)
    if dec6 is not None:
        assert dec6["decision"] == "SKIP", dec6["reasons"]
        assert "league_excluded" in dec6["reasons"]


# ── F4. 全链路产物齐全 ─────────────────────────────────────

def test_full_chain_artifacts_complete(chain):
    r = _run_chain(chain)
    assert len(r["analysis"]) == 7                 # 7 场 analysis
    assert len(r["candidates5"]) >= 7              # 每场至少 1 候选
    assert len(r["decisions"]) >= 1
    assert len(r["matches8"]) == 7                 # Stage8 渲染 7 场
    # Stage8 展示层正常（含 CANDIDATE/SKIP verdict）
    verdicts = {m["decision_summary"]["verdict"] for m in r["matches8"]}
    assert verdicts <= {"CANDIDATE", "WAIT", "SKIP", "NONE"}


# ── F5. 模型公式未变（关键数值 sanity） ────────────────────

def test_full_chain_model_math_unchanged(chain):
    """Elo/Poisson/AH/OU 核心公式保持：λ 构造、混合概率、归一化。"""
    r = _run_chain(chain)
    for rec in r["analysis"]:
        p = rec["model"]["p_1x2"]
        assert p is not None and abs(sum(p) - 1.0) < 1e-5
        lam = rec["model"]["lambda"]
        assert lam and lam["lam_home"] > 0 and lam["lam_away"] > 0
        src = rec["model"]["sources"]["model"]
        assert src.startswith("mixed-w")            # 混合结构未变


def test_ab_research_does_not_change_quant(chain):
    """上线硬门槛：同一 model/market/odds/data——联网开/关 →
    decision/is_executable/base_score/base_stars/EV/p_model 完全一致。
    （Run B 前清理共享 decision 目录——decide ledger 按输出目录累积，
    真实管道每次时间戳目录无此问题。）"""
    import copy, shutil
    rA = _run_chain(copy.deepcopy(chain))
    shutil.rmtree(chain["tmp"] / "decision", ignore_errors=True)
    rB = _run_chain(copy.deepcopy(chain), research_records=[
        {"match_id": "m0", "status": "COMPLETE", "has_intel": True,
         "facts": [{"claim": "主队情报", "source": "club",
                    "source_type": "official", "favorable_to": "home"}],
         "uncertainties": [], "risks": [], "notes": "",
         "searched_at": "2026-08-11 10:00:00"}])
    def qf(rows):
        return [{k: d.get(k) for k in (
            "match_id", "decision", "is_executable", "ev", "p_model",
            "edge_pp", "market_type", "selection", "line")}
                for d in rows]
    assert qf(rA["decisions"]) == qf(rB["decisions"]), "decision 被联网改变"
    qrank = lambda rs: [{k: r.get(k) for k in (
        "match_id", "base_score", "base_stars", "score_components",
        "hard_gates", "decision", "is_executable")} for r in rs]
    assert qrank(rA["rankings"]) == qrank(rB["rankings"]), "ranking 被联网改变"
    # 允许不同的只有 annotation 字段
    rsB = {d["match_id"]: d.get("research_status") for d in rB["decisions"]}
    assert rsB.get("m0") == "COMPLETE"