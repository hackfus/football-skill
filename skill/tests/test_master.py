"""总控 master.py 测试：check 决策、dry-run 编排、SKILL 校验。"""
import json
import sys
from pathlib import Path

import pytest

from skill import master

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture(autouse=True)
def _dry_run(monkeypatch):
    """测试统一走 dry-run（不执行真实命令）。"""
    monkeypatch.setattr(master, "PYTHON", "python")


# ── check 决策 ──────────────────────────────────────────────

def _status(has_model=True, new_results=0, refit_due=False,
            champion_validated=True):
    return {
        "has_valid_model": has_model,
        "champion": {"trained_until": "2026-08-06 08:00",
                     "metrics_json": {"validation": {"passed": champion_validated}}}
        if has_model else None,
        "data": {"total_matches": 493548, "last_match_time": "2026-08-06 08:00"},
        "new_results_since_training": new_results,
        "elo_needs_update": new_results > 0,
        "poisson_refit_due": refit_due,
    }


def test_check_direct_online(monkeypatch):
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    result = master.run_check()
    assert result["recommendation"] == "direct_online"
    assert result["six_questions"]["has_valid_model"] is True


def test_check_no_model(monkeypatch):
    monkeypatch.setattr(master, "get_status", lambda cfg: _status(has_model=False))
    result = master.run_check()
    assert result["recommendation"] == "run_offline_first"


def test_check_new_results(monkeypatch):
    monkeypatch.setattr(master, "get_status",
                        lambda cfg: _status(new_results=120))
    result = master.run_check()
    assert result["recommendation"] == "run_offline_first"
    assert result["six_questions"]["elo_needs_update"] is True


def test_check_refit_due(monkeypatch):
    monkeypatch.setattr(master, "get_status",
                        lambda cfg: _status(refit_due=True))
    result = master.run_check()
    assert result["recommendation"] == "run_offline_first"


def test_check_validation_failed_forces_offline(monkeypatch):
    """champion 验证未过：六问如实报告，并强制离线（未验证模型不得直接上线）。"""
    monkeypatch.setattr(master, "get_status",
                        lambda cfg: _status(champion_validated=False))
    result = master.run_check()
    assert result["recommendation"] == "run_offline_first"
    assert result["six_questions"]["champion_validated"] is False


# ── offline 编排 ────────────────────────────────────────────

def test_offline_dry_run(capsys):
    stages = master.cmd_offline(dry_run=True, force=False)
    assert len(stages) == 1
    assert stages[0]["name"] == "offline_pipeline"
    assert "stage3_model" in stages[0]["cmd"] and "main.py" in stages[0]["cmd"]
    assert "--pipeline" in stages[0]["cmd"]
    assert "--force" not in stages[0]["cmd"]


def test_offline_dry_run_force(capsys):
    stages = master.cmd_offline(dry_run=True, force=True)
    assert "--force" in stages[0]["cmd"]


# ── online 编排 ─────────────────────────────────────────────

def test_online_dry_run_order(capsys):
    stages = master.cmd_online(dry_run=True, crawl=False, from_stage=None,
                               ingest_research=None)
    names = [s["name"] for s in stages]
    assert names == ["quality", "analysis", "value", "decision", "rank",
                     "research_tasks", "render"]


def test_online_dry_run_crawl(capsys):
    stages = master.cmd_online(dry_run=True, crawl=True, from_stage=None,
                               ingest_research=None)
    names = [s["name"] for s in stages]
    assert names[0] == "crawl"


def test_online_dry_run_from_stage(capsys):
    stages = master.cmd_online(dry_run=True, crawl=False, from_stage="decision",
                               ingest_research=None)
    names = [s["name"] for s in stages]
    assert names == ["decision", "rank", "research_tasks", "render"]


def test_online_dry_run_ingest(capsys):
    stages = master.cmd_online(dry_run=True, crawl=False, from_stage=None,
                               ingest_research="output/results.jsonl")
    names = [s["name"] for s in stages]
    assert names[0] == "research_ingest"
    assert "output/results.jsonl" in stages[0]["cmd"]


# ── 模型治理：强制 check / 产物校验 / fail-fast ───────────

def test_online_forced_check_blocks_unready(monkeypatch):
    """--online 强制六问检查：模型未就绪（champion 未验证）→ 拒绝上线。"""
    monkeypatch.setattr(master, "get_status",
                        lambda cfg: _status(champion_validated=False))
    with pytest.raises(SystemExit):
        master.cmd_online(dry_run=False, crawl=False, from_stage=None,
                          ingest_research=None)


def test_online_forced_check_blocks_new_data(monkeypatch):
    monkeypatch.setattr(master, "get_status",
                        lambda cfg: _status(new_results=5))
    with pytest.raises(SystemExit):
        master.cmd_online(dry_run=False, crawl=False, from_stage=None,
                          ingest_research=None)


def test_online_artifact_mismatch_blocks(monkeypatch, tmp_path, capsys):
    """champion 绑定产物 hash 与当前文件不一致 → 拒绝上线。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(
        master, "check_artifact_integrity",
        lambda: "Elo 模型文件与 champion 绑定的版本不一致——文件可能被未验证的训练覆盖")
    with pytest.raises(SystemExit):
        master.cmd_online(dry_run=False, crawl=False, from_stage=None,
                          ingest_research=None)


def test_run_stage_failed_returns_no_output(monkeypatch):
    """阶段失败：output 必须为 None（禁止回捡旧产物）。"""
    import subprocess

    class _Proc:
        returncode = 1
        stdout = "err"
        stderr = "boom"

    monkeypatch.setattr(master.subprocess, "run", lambda *a, **k: _Proc())
    st = master.run_stage("quality")
    assert st["status"] == "failed"
    assert st["output"] is None


def test_online_fail_fast_skips_downstream(monkeypatch):
    """上游失败 → 后续阶段标记 skipped，不执行。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)

    def fake_run_stage(name, extra=None, dry_run=False):
        status = "failed" if name == "analysis" else "dry-run"
        return {"name": name, "cmd": "", "status": status, "output": None}

    monkeypatch.setattr(master, "run_stage", fake_run_stage)
    stages = master.cmd_online(dry_run=False, crawl=False, from_stage=None,
                               ingest_research=None)
    statuses = {s["name"]: s["status"] for s in stages}
    assert statuses["quality"] == "dry-run"
    assert statuses["analysis"] == "failed"
    # analysis 之后的阶段全部 skipped
    for n in ("value", "decision", "rank", "research_tasks", "render"):
        assert statuses[n] == "skipped"


def test_offline_failure_blocks_all(monkeypatch, capsys):
    """--all：离线 Pipeline 失败 → 跳过线上链路。"""
    monkeypatch.setattr(master, "get_status",
                        lambda cfg: _status(has_model=False))
    monkeypatch.setattr(master, "run_stage",
                        lambda name, extra=None, dry_run=False:
                        {"name": name, "cmd": "", "status": "failed",
                         "output": None})
    stages, check = master.cmd_all(dry_run=False, crawl=False, force=False)
    names = [s["name"] for s in stages]
    assert names == ["offline_pipeline"]
    assert check["recommendation"] == "run_offline_first"


# ── --all 分支 ──────────────────────────────────────────────

def test_all_direct_online(monkeypatch, capsys):
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    stages, check = master.cmd_all(dry_run=True, crawl=False, force=False)
    names = [s["name"] for s in stages]
    assert "offline_pipeline" not in names   # 模型正常 → 跳过离线
    assert names == ["quality", "analysis", "value", "decision", "rank",
                     "research_tasks", "render"]


def test_all_offline_first(monkeypatch, capsys):
    monkeypatch.setattr(master, "get_status",
                        lambda cfg: _status(has_model=False))
    stages, check = master.cmd_all(dry_run=True, crawl=False, force=False)
    names = [s["name"] for s in stages]
    assert names[0] == "offline_pipeline"
    assert check["recommendation"] == "run_offline_first"


# ── SKILL.md 校验 ───────────────────────────────────────────

def test_skill_md_frontmatter():
    path = PROJECT_ROOT / "skill" / "SKILL.md"
    content = path.read_text(encoding="utf-8")
    assert content.startswith("---")
    assert "name: football-master" in content
    assert "description:" in content
    for keyword in ("--check", "--offline", "--online", "--all",
                    "Model Registry", "has_valid_model", "trained_until",
                    "poisson_refit_due", "防 bias", "football-research"):
        assert keyword in content, f"SKILL.md 缺关键内容: {keyword}"


def test_master_commands_defined():
    for stage in ("quality", "analysis", "value", "decision", "rank",
                  "research_tasks", "render", "offline_pipeline", "crawl"):
        assert stage in master.STAGE_CMDS, f"缺阶段命令: {stage}"


# ── P0 修复：阶段 6 暂停 / run manifest 防串 run（2026-08-14 审查）──

def _fake_ok_stage(tmp_path):
    """fake run_stage：quality/analysis/value ok（无产物），
    research_tasks ok 且产物在 tmp_path/fake_research/。"""
    def fake_run_stage(name, extra=None, dry_run=False):
        out = None
        if name == "research_tasks":
            d = tmp_path / "fake_research"
            d.mkdir(exist_ok=True)
            (d / "research_tasks.jsonl").write_text("{}", encoding="utf-8")
            out = str(d / "research_tasks.jsonl")
        return {"name": name, "cmd": "", "status": "ok", "output": out}
    return fake_run_stage


def test_online_research_tasks_pause_blocks_render(monkeypatch, tmp_path):
    """2026-08-17 架构重构：research_tasks 在 decision/rank 之后——
    暂停阻塞 render（联网情报未回填不得渲染），decision 已完成不受影响。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)
    monkeypatch.setattr(master, "run_stage", _fake_ok_stage(tmp_path))
    monkeypatch.setattr(
        master, "_stage_output",
        lambda name: str(tmp_path / "fake_research" / "research_tasks.jsonl")
        if name == "research_tasks" else None)

    stages = master.cmd_online(dry_run=False, crawl=False, from_stage=None,
                               ingest_research=None)
    statuses = {s["name"]: s["status"] for s in stages}
    assert statuses["decision"] == "ok"
    assert statuses["rank"] == "ok"
    assert statuses["research_tasks"] == "ok"
    assert statuses["render"] == "skipped"      # 未回填 → 不渲染
    assert stages[-1].get("reason") == "research_pause"

def test_online_research_tasks_pause_writes_manifest(monkeypatch, tmp_path):
    """P0-2：任务生成后写 run manifest（精确 artifact 路径）。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)
    monkeypatch.setattr(master, "run_stage", _fake_ok_stage(tmp_path))
    monkeypatch.setattr(
        master, "_stage_output",
        lambda name: str(tmp_path / "fake_research" / "research_tasks.jsonl")
        if name == "research_tasks" else None)

    master.cmd_online(dry_run=False, crawl=False, from_stage=None,
                      ingest_research=None)
    mpath = tmp_path / "fake_research" / master.MANIFEST_NAME
    assert mpath.exists()
    m = json.loads(mpath.read_text(encoding="utf-8"))
    assert m["research_tasks"].endswith("research_tasks.jsonl")
    assert m["run_id"].endswith("_run")   # 2026-08-18：本次运行生成的 run_id


def test_online_from_stage_decision_uses_manifest(monkeypatch, tmp_path):
    """P0-2：从 decision 断点恢复 → 用 manifest 精确路径（A/A/A 而非 B/B/A）。"""
    # 构造 run A 的产物与 manifest
    run_a = tmp_path / "A"
    run_a.mkdir(exist_ok=True)
    (run_a / "analysis.jsonl").write_text("", encoding="utf-8")
    (run_a / "value.jsonl").write_text("", encoding="utf-8")
    (run_a / "research.jsonl").write_text("", encoding="utf-8")
    manifest_a = {
        "run_id": "A", "quality": None,
        "analysis": str(run_a / "analysis.jsonl"),
        "value": str(run_a / "value.jsonl"),
        "research_tasks": str(run_a / "research_tasks.jsonl"),
        "research": str(run_a / "research.jsonl"),
    }
    monkeypatch.setattr(master, "_latest_manifest", lambda: manifest_a)
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)
    calls = []
    def fake_run_stage(name, extra=None, dry_run=False):
        calls.append((name, extra or []))
        return {"name": name, "cmd": "", "status": "dry-run", "output": None}
    monkeypatch.setattr(master, "run_stage", fake_run_stage)
    monkeypatch.setattr(master, "_stage_output", lambda name: None)

    master.cmd_online(dry_run=True, crawl=False, from_stage="decision",
                      ingest_research=None)
    dec_call = next(c for c in calls if c[0] == "decision")
    extra = dec_call[1]
    # decision 必须用 A 的精确路径（不允许 latest 混到别的 run）
    assert "--value" in extra and str(run_a / "value.jsonl") in extra
    assert "--analysis" in extra and str(run_a / "analysis.jsonl") in extra
    assert "--research" in extra and str(run_a / "research.jsonl") in extra


def test_online_ingest_binds_manifest_run(monkeypatch, tmp_path):
    """P0-2：回填绑定 manifest 的任务清单 + 输出到同一 research run。"""
    run_a = tmp_path / "A"
    run_a.mkdir(exist_ok=True)
    (run_a / "research_tasks.jsonl").write_text("", encoding="utf-8")
    (run_a / "analysis.jsonl").write_text("", encoding="utf-8")
    (run_a / "value.jsonl").write_text("", encoding="utf-8")
    manifest_a = {
        "run_id": "A",
        "research_tasks": str(run_a / "research_tasks.jsonl"),
        "analysis": str(run_a / "analysis.jsonl"),
        "value": str(run_a / "value.jsonl"),
    }
    monkeypatch.setattr(master, "_latest_manifest", lambda: manifest_a)
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)
    calls = []
    def fake_run_stage(name, extra=None, dry_run=False):
        calls.append((name, extra or []))
        return {"name": name, "cmd": "", "status": "dry-run", "output": None}
    monkeypatch.setattr(master, "run_stage", fake_run_stage)
    monkeypatch.setattr(master, "_stage_output", lambda name: None)

    master.cmd_online(dry_run=False, crawl=False, from_stage=None,
                      ingest_research="output/results.jsonl")
    ingest_call = next(c for c in calls if c[0] == "research_ingest")
    extra = ingest_call[1]
    assert "--tasks-input" in extra and str(run_a / "research_tasks.jsonl") in extra
    assert "--output-dir" in extra and str(run_a) in extra
    # 回填后 decision 使用同一 run 的 research 路径
    dec_call = next(c for c in calls if c[0] == "decision")
    assert str(run_a / "research.jsonl") in dec_call[1]


def test_check_artifact_integrity_blocks_old_schema(monkeypatch, tmp_path):
    """P0#6：Poisson 旧 schema（venue 污染）即使 champion hash 匹配也拦截上线。"""
    import json as _json
    # 构造旧 schema 模型文件 + champion 绑定其 hash
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True)
    poi = model_dir / "poisson_models.json"
    poi.write_text(_json.dumps({"schema_version": 1, "comps": {}}),
                   encoding="utf-8")
    elo = model_dir / "elo_ratings.json"
    elo.write_text(_json.dumps({"schema_version": 2, "ratings": {}}),
                   encoding="utf-8")
    import hashlib
    h = hashlib.sha256(poi.read_bytes()).hexdigest()[:16]

    monkeypatch.setattr(master, "get_champion", lambda db: {
        "model_id": 99,
        "elo_sha256": hashlib.sha256(elo.read_bytes()).hexdigest()[:16],
        "poisson_sha256": h,
    })
    monkeypatch.setattr(master, "load_model_config",
                        lambda: {"registry_db_path": "x.db",
                                 "model_dir": model_dir})
    err = master.check_artifact_integrity()
    assert err is not None and "旧 schema" in err

    # v2 模型文件（双 hash 绑定）→ 通过；缺任一 hash → fail（2026-08-17）
    poi.write_text(_json.dumps({"schema_version": 2, "comps": {}}),
                   encoding="utf-8")
    h2 = hashlib.sha256(poi.read_bytes()).hexdigest()[:16]
    h1 = hashlib.sha256(elo.read_bytes()).hexdigest()[:16]
    monkeypatch.setattr(master, "get_champion", lambda db: {
        "model_id": 99, "elo_sha256": h1, "poisson_sha256": h2})
    assert master.check_artifact_integrity() is None
    monkeypatch.setattr(master, "get_champion", lambda db: {
        "model_id": 99, "elo_sha256": None, "poisson_sha256": h2})
    assert master.check_artifact_integrity() is not None


# ── crawl fail-fast（2026-08-15）──────────────────────────

def test_online_crawl_success_continues(monkeypatch, tmp_path, capsys):
    """A. crawl 成功 → 后续阶段正常执行，报告标记 using_stale_database=false。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)
    # 隔离 last_crawl.json（避免测试写真实 data/ 目录）
    monkeypatch.setattr(master, "LAST_CRAWL_FILE",
                        tmp_path / "last_crawl.json")
    calls = []

    def fake_run_stage(name, extra=None, dry_run=False):
        calls.append(name)
        if name == "crawl":
            return {"name": name, "cmd": "", "status": "ok", "output": None}
        return {"name": name, "cmd": "", "status": "dry-run", "output": None}

    monkeypatch.setattr(master, "run_stage", fake_run_stage)
    stages = master.cmd_online(dry_run=False, crawl=True, from_stage=None,
                               ingest_research=None)
    assert calls[0] == "crawl"
    crawl = next(s for s in stages if s["name"] == "crawl")
    assert crawl["crawl_status"] == "ok"
    assert crawl["using_stale_database"] is False
    assert crawl["database_refreshed_at"]  # 成功刷新时间已记录
    assert any(s["name"] == "quality" for s in stages)  # 后续继续


def test_online_crawl_failure_blocks_by_default(monkeypatch, tmp_path, capsys):
    """B. crawl 失败 → 默认终止：后续阶段全部 skipped（绝不静默继续）。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)

    def fake_run_stage(name, extra=None, dry_run=False):
        if name == "crawl":
            return {"name": name, "cmd": "", "status": "failed", "output": None}
        raise AssertionError(f"不应执行 {name}")

    monkeypatch.setattr(master, "run_stage", fake_run_stage)
    stages = master.cmd_online(dry_run=False, crawl=True, from_stage=None,
                               ingest_research=None)
    statuses = {s["name"]: s["status"] for s in stages}
    assert statuses["crawl"] == "failed"
    for n in ("quality", "analysis", "value", "research_tasks", "decision", "rank", "render"):
        assert statuses[n] == "skipped"
    crawl = next(s for s in stages if s["name"] == "crawl")
    assert crawl["using_stale_database"] is False  # 未显式允许 → 终止


def test_online_crawl_failure_allowed_with_stale_flag(monkeypatch, tmp_path, capsys):
    """C. --allow-stale-db → crawl 失败仍继续，但必须明确标记 using_stale_database。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)
    # 模拟上次成功刷新记录
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(master, "LAST_CRAWL_FILE",
                        tmp_path / "data" / "last_crawl.json")
    master.LAST_CRAWL_FILE.write_text(
        '{"refreshed_at": "2026-08-14T10:00:00+08:00"}', encoding="utf-8")
    calls = []

    def fake_run_stage(name, extra=None, dry_run=False):
        calls.append(name)
        if name == "crawl":
            return {"name": name, "cmd": "", "status": "failed", "output": None}
        return {"name": name, "cmd": "", "status": "dry-run", "output": None}

    monkeypatch.setattr(master, "run_stage", fake_run_stage)
    stages = master.cmd_online(dry_run=False, crawl=True, from_stage=None,
                               ingest_research=None, allow_stale_db=True)
    crawl = next(s for s in stages if s["name"] == "crawl")
    assert crawl["crawl_status"] == "failed"
    assert crawl["using_stale_database"] is True
    assert crawl["database_refreshed_at"] == "2026-08-14T10:00:00+08:00"
    assert any(s["name"] == "quality" for s in stages)  # 显式允许后继续
    assert "stale" in capsys.readouterr().out


def test_master_report_records_data_entry(monkeypatch, tmp_path, capsys):
    """report 必须记录 data_entry（crawl status / refreshed_at / stale 标记）。"""
    monkeypatch.setattr(master, "get_status", lambda cfg: _status())
    monkeypatch.setattr(master, "check_artifact_integrity", lambda: None)
    monkeypatch.setattr(master, "run_stage",
                        lambda name, extra=None, dry_run=False:
                        {"name": name, "cmd": "", "status": "dry-run",
                         "output": None})
    stages = master.cmd_online(dry_run=True, crawl=True, from_stage=None,
                               ingest_research=None)
    report = master.save_report(None, stages)
    data = json.load(open(report["path"], encoding="utf-8"))["data_entry"]
    assert data["crawl_status"] == "ok"
    assert data["using_stale_database"] is False
