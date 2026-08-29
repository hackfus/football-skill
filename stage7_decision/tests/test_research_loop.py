"""Research 闭环测试（2026-08-15）：whitelist、状态机、freshness、决策联动。"""
import json

from stage7_decision.decide import decide, _research_status_for
from .conftest import make_candidate, make_analysis, make_research, make_football_db, NOW


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _setup(tmp_path, cfg, candidates, research=None, tasks=None):
    """构造 value/analysis/research/football.db（research/tasks 可缺省）。"""
    vp = tmp_path / "value.jsonl"
    _write_jsonl(vp, candidates)
    mids = {str(c["match_id"]) for c in candidates}
    ap = tmp_path / "analysis.jsonl"
    _write_jsonl(ap, [make_analysis(m) for m in mids])
    rp = None
    if research is not None:
        rp = tmp_path / "research.jsonl"
        _write_jsonl(rp, research)
    for m in mids:
        make_football_db(tmp_path / "football.db", match_id=m)
    out = tmp_path / "out"
    if tasks:
        (out / "tasks").mkdir(parents=True, exist_ok=True)
        _write_jsonl(out / "tasks" / "research_tasks.jsonl", tasks)
        cfg["output_root"] = out  # decide 从 output_root 找 tasks
    return vp, ap, rp


def _value_cand(mid, **kw):
    c = make_candidate(mid, ev=0.15, edge_pp=5.0)
    c.update(kw)
    return c


# ── A/B（stage6 侧）：whitelist 过滤与比赛级去重 ─────────

def test_target_selection_only_executables_and_no_betting_info(tmp_path, cfg):
    """2026-08-17 架构重构：targets 只含 EXECUTABLE；不含 EV/概率/方向。
    同场多 contract 只保留 1 个 target（比赛级去重）。"""
    from stage6_research.tasks import select_research_targets
    ana_index = {"1001": make_analysis("1001"), "1002": make_analysis("1002")}
    ranks = [
        # 1001：非 EXECUTABLE（WAIT）→ 不进入 targets
        {"match_id": "1001", "base_stars": 3, "base_score": 90.0,
         "is_executable": False, "decision": "WAIT"},
        # 1002：EXECUTABLE ★★★ → 1 个 target（比赛级）
        {"match_id": "1002", "base_stars": 3, "base_score": 85.0,
         "is_executable": True, "decision": "CANDIDATE"},
    ]
    targets, stats = select_research_targets(ranks, ana_index, cfg)
    assert [t["match_id"] for t in targets] == ["1002"]
    assert stats["eligible_matches"] == 1
    # 不含 EV/概率/方向（联网 agent 只读标识 + 星级）
    for t in targets:
        assert "ev" not in t and "p_model" not in t
        assert "selection" not in t and "market_type" not in t
        assert t["base_stars"] == 3

def test_research_status_never_changes_decision(tmp_path, cfg):
    """2026-08-17 架构重构：research FAILED/INSUFFICIENT/STALE 均不改变
    CANDIDATE——联网是 annotation，research_status 只作标记。"""
    cases = [
        ("FAILED", {"match_id": "1001", "status": "FAILED",
                    "has_intel": False, "facts": [], "uncertainties": [],
                    "risks": [], "notes": "", "has_key_risks": False,
                    "searched_at": "2026-08-11 10:00:00"}),
        ("INSUFFICIENT", {"match_id": "1001", "status": "INSUFFICIENT",
                          "has_intel": False, "facts": [], "uncertainties": [],
                          "risks": [], "notes": "", "has_key_risks": False,
                          "searched_at": "2026-08-11 10:00:00"}),
        ("STALE", {"match_id": "1001", "status": "COMPLETE",
                   "has_intel": True, "facts": [], "uncertainties": [],
                   "risks": [], "notes": "", "has_key_risks": False,
                   "searched_at": "2026-08-01 10:00:00"}),
    ]
    for status, rec in cases:
        vp, ap, rp = _setup(tmp_path, cfg, [_value_cand("1001")],
                            research=[rec])
        result = decide(cfg, value_path=vp, analysis_path=ap,
                        research_path=rp, output_dir=tmp_path / ("o" + status),
                        now=NOW)
        rows = [json.loads(l) for l in open(result["jsonl"], encoding="utf-8")]
        r = next(x for x in rows if x["match_id"] == "1001")
        assert r["decision"] == "CANDIDATE", f"{status}: {r.get(chr(114)+chr(101)+chr(97)+chr(115)+chr(111)+chr(110)+chr(115))}"
        assert "research_missing" not in r["reasons"]
        assert r["research_gap"] == (status != "STALE")

def test_tasks_file_only_annotates_status(tmp_path, cfg):
    """2026-08-17 架构重构：whitelist 只影响 research_status 标记，
    不改变量化裁决——PENDING/NOT_REQUIRED 均为 CANDIDATE。"""
    cands = [_value_cand("1001"), _value_cand("1002")]
    vp, ap, rp = _setup(tmp_path, cfg, cands)
    rdir = tmp_path / "output" / "20260811_120000_research"
    rdir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(rdir / "research_tasks.jsonl",
                 [{"match_id": "1001", "home_team": "主队A", "away_team": "客队B"}])
    cfg["output_root"] = tmp_path / "output"
    result = decide(cfg, value_path=vp, analysis_path=ap, research_path=None,
                    output_dir=tmp_path / "out2", now=NOW)
    rows = [json.loads(l) for l in open(result["jsonl"], encoding="utf-8")]
    by = {r["match_id"]: r for r in rows}
    assert by["1001"]["research_status"] == "PENDING"
    assert by["1001"]["decision"] == "CANDIDATE"
    assert "research_missing" not in by["1001"]["reasons"]
    assert by["1002"]["research_status"] == "NOT_REQUIRED"
    assert by["1002"]["decision"] == "CANDIDATE"
