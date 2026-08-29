"""Research Target Selection 测试（2026-08-17 架构重构）。

新规则（联网任务只能读取已完成 base_stars）：
  ★★★ → RESEARCH_REQUIRED（不区分联赛）
  ★★ + priority → RESEARCH_REQUIRED
  其余（★/SKIP/WAIT/无 ranking）→ 不联网
"""
import json

from stage6_research.tasks import select_research_targets, generate_tasks


def _cfg(**kw):
    from stage6_research.config import load_config
    c = load_config()
    c.update(kw)
    return c


def _ana(mid="M1", league="非主流联赛", cid="9999"):
    return {"match_id": mid, "league_name": league, "sclass_id": cid,
            "home_team": "主队", "away_team": "客队",
            "kickoff": "2026-08-18 20:00",
            "team_ids": {"home": "h1", "away": "a1"}}


def _rank(mid="M1", stars=3, score=80.0, is_exec=True, decision="CANDIDATE"):
    return {"match_id": mid, "market_type": "1x2", "selection": "home",
            "line": None, "is_executable": is_exec, "decision": decision,
            "base_stars": stars, "base_score": score}


def _run(ranks, anas, cfg, limit=None):
    return select_research_targets(ranks, anas, cfg, limit=limit)


def test_three_star_non_priority_research_required():
    """Test 1：三星 + 非 priority league → 必须联网。"""
    targets, stats = _run([_rank("M1", stars=3)], {"M1": _ana(league="瑞典丙")}, _cfg())
    assert [t["match_id"] for t in targets] == ["M1"]
    assert stats["three_star_matches"] == 1
    assert stats["research_required_matches"] == 1


def test_three_star_priority_research_required():
    """Test 2：三星 + priority league → 必须联网。"""
    targets, stats = _run([_rank("M1", stars=3)], {"M1": _ana(league="英超", cid="36")}, _cfg())
    assert [t["match_id"] for t in targets] == ["M1"]
    assert stats["three_star_matches"] == 1


def test_two_star_priority_research_required():
    """Test 3：二星 + priority → 联网。"""
    targets, stats = _run([_rank("M1", stars=2)], {"M1": _ana(league="英超", cid="36")}, _cfg())
    assert [t["match_id"] for t in targets] == ["M1"]
    assert stats["priority_two_star_matches"] == 1
    assert stats["research_required_matches"] == 1


def test_two_star_non_priority_not_required():
    """Test 4：二星 + 非 priority → 不联网。"""
    targets, stats = _run([_rank("M1", stars=2)], {"M1": _ana(league="瑞典丙")}, _cfg())
    assert targets == []
    assert stats["priority_two_star_matches"] == 0
    assert stats["research_required_matches"] == 0
    assert stats["tasks_skipped"] == 1


def test_one_star_priority_not_required():
    """Test 5：一星 + priority → 不联网。"""
    targets, stats = _run([_rank("M1", stars=1)], {"M1": _ana(league="英超", cid="36")}, _cfg())
    assert targets == []
    assert stats["research_required_matches"] == 0


def test_skip_priority_not_required():
    """Test 6：SKIP + priority → 永远不联网。"""
    targets, stats = _run([_rank("M1", stars=3, is_exec=False, decision="SKIP")],
                          {"M1": _ana(league="英超", cid="36")}, _cfg())
    assert targets == []
    assert stats["research_required_matches"] == 0


def test_wait_not_required():
    """WAIT 默认不联网。"""
    targets, stats = _run([_rank("M1", stars=3, is_exec=False, decision="WAIT")],
                          {"M1": _ana(league="英超", cid="36")}, _cfg())
    assert targets == []
    assert stats["research_required_matches"] == 0


def test_tasks_created_equals_actual_tasks():
    """Test 9：统计严格独立，research_required == len(tasks)。"""
    cfg = _cfg()
    ranks = [_rank(f"M{i}", stars=3, score=90 - i) for i in range(3)] + \
            [_rank(f"P{i}", stars=2, score=70 - i) for i in range(2)]
    anas = {f"M{i}": _ana(f"M{i}") for i in range(3)}
    anas.update({f"P{i}": _ana(f"P{i}", league="英超", cid="36") for i in range(2)})
    targets, stats = select_research_targets(ranks, anas, cfg)
    tasks = generate_tasks(targets, cfg)
    assert stats["eligible_matches"] == 5
    assert stats["three_star_matches"] == 3
    assert stats["priority_two_star_matches"] == 2
    assert stats["research_required_matches"] == 5
    assert len(tasks) == 5
    assert stats["research_required_matches"] == len(tasks)


def test_task_sorting_stars_then_score():
    """预算截断：★★★ score 高→低，其次 ★★ priority。"""
    cfg = _cfg()
    ranks = [
        _rank("A", stars=3, score=70.0),
        _rank("B", stars=3, score=90.0),
        _rank("C", stars=2, score=95.0),
        _rank("D", stars=2, score=60.0),
    ]
    anas = {"A": _ana("A", league="英超", cid="36"),
            "B": _ana("B", league="瑞典丙"),
            "C": _ana("C", league="英超", cid="36"),
            "D": _ana("D", league="英超", cid="36")}
    targets, stats = select_research_targets(ranks, anas, cfg, limit=2)
    assert [t["match_id"] for t in targets] == ["B", "A"]
    assert stats["research_required_matches"] == 4


def test_research_failure_does_not_change_quant():
    """Test 7：联网失败 → 量化不变（annotation 隔离）。"""
    from stage6_research.ingest import QUANT_PROTECTED_FIELDS
    assert "base_stars" in QUANT_PROTECTED_FIELDS
    assert "decision" in QUANT_PROTECTED_FIELDS
    assert "base_score" in QUANT_PROTECTED_FIELDS


def test_research_content_does_not_change_base_score():
    """Test 8：research 内容正/负 → base_score 不变（ranking 无 research）。"""
    from stage7_decision.ranking import compute_ranking
    import inspect
    assert "research" not in inspect.signature(compute_ranking).parameters
    d = {"match_id": "M1", "market_type": "1x2", "selection": "home",
         "line": None, "decision": "CANDIDATE", "is_executable": True,
         "ev": 0.12, "edge_pp": 5.0, "p_model": 0.51,
         "direction_divergence": False,
         "competition_validation_status": "VALIDATED",
         "competition_validation_n": 600,
         "quote_snapshot": {"bookmaker": "B", "odds": 2.2,
                            "timestamp": "2026-08-17 12:00:00"},
         "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                           "isolated": False}, "reasons": []}
    r1 = compute_ranking(d, {"model": {"p_1x2": [0.51, 0.28, 0.21]}}, {})
    assert "research" not in json.dumps(r1)


def test_excluded_league_not_researched():
    """明确排除（rank=-1，友谊赛）→ 不生成任务。"""
    targets, stats = _run([_rank("M1", stars=3)],
                          {"M1": _ana(league="球会友谊", cid="9999")}, _cfg())
    assert targets == []
    assert stats["league_excluded"] == 1


def test_league_rank_semantics(cfg):
    """_league_rank：priority 白名单精确匹配、排除黑名单子串。"""
    from stage6_research.tasks import _league_rank
    cfg["research_league_priority"] = ["欧冠", {"name": "日职联", "aliases": ["日职"]}]
    cfg["research_league_exclude"] = ["友谊"]
    assert _league_rank("球会友谊", cfg) == -1
    assert _league_rank("国际友谊", cfg) == -1
    assert _league_rank("欧冠", cfg) == 0
    assert _league_rank("日职联", cfg) == 1
    assert _league_rank("日职", cfg) == 1
    assert _league_rank("日职乙", cfg) is None
    assert _league_rank("英甲", cfg) is None
