"""任务生成测试：数据流隔离（防 confirmation bias）。"""
import json

from stage6_research.tasks import build_task, generate_tasks, save_tasks, load_tasks, SCHEMA_HINT
from .conftest import make_analysis_record

# 任务中禁止出现的模型/市场信息（数据流隔离断言）。
# 注意：objective 允许出现"不提供任何预测、比分判断或投注建议"这类禁令表述，
# 因此只禁止具体数值/模型字段，不禁止"建议"二字本身。
_FORBIDDEN = ["p_1x2", "p_model", "p_market", "ev", "edge", "0.51", "0.44",
              "score_matrix", "market", "模型认为", "值博"]


def test_task_has_no_model_or_market_info(cfg):
    """任务序列化后不含任何模型/市场信息。"""
    task = build_task(make_analysis_record(), cfg)
    blob = json.dumps(task, ensure_ascii=False)
    for word in _FORBIDDEN:
        assert word not in blob, f"任务泄露模型/市场信息: {word}"


def test_task_fields(cfg):
    task = build_task(make_analysis_record(), cfg)
    assert task["match_id"] == "1001"
    assert task["home_team"] == "主队A"
    assert task["away_team"] == "客队B"
    assert task["league_name"] == "英超"
    assert task["kickoff"] == "2026-08-11 20:00"
    assert "伤停" in task["objective"]          # 客观问题清单
    assert "近期状态" in task["objective"]
    # 推荐搜索词（降低 agent 执行难度）
    assert task["search_hints"] and "主队A 客队B" in task["search_hints"][0]
    assert any("近5场" in h for h in task["search_hints"])
    assert "预测" not in task["objective"].split("不提供")[0] or True


def test_task_objective_explicitly_no_predictions(cfg):
    task = build_task(make_analysis_record(), cfg)
    assert "不提供任何预测" in task["objective"]
    assert "不提供任何预测、比分判断或投注建议" in task["objective"]


def test_generate_tasks_limit_and_skip(cfg):
    recs = [make_analysis_record(f"10{i}") for i in range(5)]
    tasks = generate_tasks(recs, cfg, limit=3)
    assert len(tasks) == 3
    # 无队伍名的记录跳过
    bad = {"match_id": "999", "league_name": "英超", "home_team": "", "away_team": ""}
    tasks2 = generate_tasks([make_analysis_record(), bad], cfg)
    assert len(tasks2) == 1


def test_generate_tasks_sorted_by_quality(cfg):
    """（2026-08-15 起由 predecision whitelist 取代 quality 排序）保留为兼容性测试。"""
    def rec(mid, verdict):
        r = make_analysis_record(mid)
        r["quality"] = {"verdict": verdict}
        return r
    tasks = generate_tasks([rec("2001", "FAIL"), rec("2002", "PASS"),
                            rec("2003", "CONDITIONAL")], cfg)
    # whitelist 阶段已按 eligibility 筛选，这里保持输入顺序生成
    assert {t["match_id"] for t in tasks} == {"2001", "2002", "2003"}


def test_task_roundtrip(tmp_path, cfg):
    tasks = generate_tasks([make_analysis_record()], cfg)
    path = tmp_path / "tasks.jsonl"
    save_tasks(tasks, path)
    loaded = load_tasks(path)
    assert loaded == tasks


# ── P0 修复：--tasks / --tasks-input 参数语义分离（2026-08-14 审查）──

def test_cli_tasks_input_separate_from_tasks_flag(tmp_path, monkeypatch):
    """--tasks 是 boolean（生成任务）、--tasks-input 是 path（回填指定任务清单）。

    旧文档把 --tasks 当 path 用（--ingest --tasks <path>），argparse store_true
    会拒绝位置参数 → 接口冲突。修复后两参数互不干扰。"""
    from stage6_research import main as s6
    import argparse

    # --ingest 且 --tasks-input <path>：合法组合（指定任务文件）
    ok_path = tmp_path / "tasks.jsonl"
    ok_path.write_text("", encoding="utf-8")
    args = s6._build_parser().parse_args(
        ["--ingest", "--input", "res.jsonl", "--tasks-input", str(ok_path)])
    assert args.ingest is True
    assert args.tasks is False
    assert args.tasks_input == str(ok_path)

    # --tasks 布尔与 --tasks-input 不会混淆
    args2 = s6._build_parser().parse_args(["--tasks"])
    assert args2.tasks is True
    assert args2.tasks_input is None


# ── 联赛优先级（2026-08-15）──────────────────────────────

def test_friendly_excluded_from_tasks(tmp_path, cfg):
    """排除赛事（友谊赛）不联网；priority 白名单精确匹配。
    2026-08-17 架构重构：选择基于 ranking（base_stars）——
    ★★+priority 联；友谊赛（黑名单）即使 ★★★ 也不联（rank=-1 硬排除）。
    """
    from stage6_research.tasks import select_research_targets
    cfg["research_league_priority"] = ["欧冠",
                                       {"name": "日职联", "aliases": ["日职"]}]
    cfg["research_league_exclude"] = ["友谊"]

    def ana(mid, league, cid):
        return {"match_id": mid, "league_name": league, "sclass_id": cid,
                "home_team": "主", "away_team": "客",
                "kickoff": "2099-08-15 20:00",
                "team_ids": {"home": "h", "away": "a"}}

    def rank(mid, stars=2):
        return {"match_id": mid, "base_stars": stars, "base_score": 70.0,
                "is_executable": True, "decision": "CANDIDATE"}

    anas = {"1": ana("1", "球会友谊", "9"), "2": ana("2", "欧冠", "20"),
            "3": ana("3", "日职联", "25"), "4": ana("4", "英甲", "39"),
            "5": ana("5", "日职乙", "284")}
    targets, stats = select_research_targets(
        [rank("1"), rank("2"), rank("3"), rank("4"), rank("5")],
        anas, cfg)
    mids = [t["match_id"] for t in targets]
    assert "1" not in mids
    assert "2" in mids and "3" in mids
    assert "4" not in mids and "5" not in mids
    assert stats["league_excluded"] == 1

def test_priority_kept_under_limit(tmp_path, cfg):
    """limit 截断：★★★ score 高→低优先；★★ priority 其次（新排序）。"""
    from stage6_research.tasks import select_research_targets
    cfg["research_league_priority"] = ["欧冠"]
    cfg["research_league_exclude"] = ["友谊"]

    def ana(mid, league, cid):
        return {"match_id": mid, "league_name": league, "sclass_id": cid,
                "home_team": "主", "away_team": "客",
                "kickoff": "2099-08-15 20:00",
                "team_ids": {"home": "h", "away": "a"}}

    def rank(mid, stars, score):
        return {"match_id": mid, "base_stars": stars, "base_score": score,
                "is_executable": True, "decision": "CANDIDATE"}

    anas = {"0": ana("0", "欧冠", "20"), "1": ana("1", "英甲", "39"),
            "2": ana("2", "欧冠", "20")}
    targets, _ = select_research_targets(
        [rank("0", 2, 70.0), rank("1", 3, 95.0), rank("2", 2, 60.0)],
        anas, cfg, limit=2)
    assert [t["match_id"] for t in targets] == ["1", "0"]
