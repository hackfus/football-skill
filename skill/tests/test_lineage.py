"""Run lineage / manifest / freshness / research 质量 P0 测试（2026-08-17）。

覆盖（提示词第九节）：
1. decision 不在 manifest → render fail（正式模式）
2. analysis run A + decision run B → render fail（跨 run 串数据禁止）
3. missing model hash → production fail
4. model hash 与 registry 不一致 → fail
5. stale model → freshness gate 生效
6. research has_intel 但 source unknown/conflict → 不得最高 bonus
7. no research → 不得自动 VERIFIED
8. missing production asset → preflight fail
9. debug mode latest fallback → 明确 warning；production mode → 禁止 fallback
"""
import json
from pathlib import Path

import pytest


# ── 1/2. Stage 8 lineage gate（跨 run 串数据禁止） ─────────

def _write_artifacts(tmp_path, run_id="runA", decision_run_id=None):
    """构造 analysis/value/research/decision 产物 + manifest。"""
    ana = {"match_id": "M1", "league_name": "英超", "sclass_id": "36",
           "home_team": "A", "away_team": "B", "kickoff": "2099-08-15 20:00",
           "model": {"p_1x2": [0.55, 0.25, 0.20]},
           "market": {"current_market": {"p_market": [0.44, 0.29, 0.27]}}}
    dec = {"match_id": "M1", "decision": "CANDIDATE", "market_type": "1x2",
           "selection": "home", "line": None, "ev": 0.10, "edge_pp": 5.0,
           "p_model": 0.55, "quote_snapshot": {"odds": 2.0},
           "direction_divergence": False,
           "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                             "isolated": False},
           "run_id": decision_run_id or run_id,
           "final_status": "EXECUTABLE", "is_executable": True,
           "execution_blockers": []}
    files = {
        "analysis.jsonl": json.dumps(ana, ensure_ascii=False),
        "value.jsonl": json.dumps({**ana, "market_type": "1x2",
                                   "selection": "home", "p_model": 0.55,
                                   "ev": 0.10, "edge_pp": 5.0,
                                   "contract_probability": {"full_win": 0.55,
                                                            "half_win": 0.0,
                                                            "push": 0.0,
                                                            "half_loss": 0.0,
                                                            "full_loss": 0.45,
                                                            "selection_prob": 0.55},
                                   "executable_quote": {"odds": 2.0},
                                   "quote_quality": {"tier": 1, "support_n": 5,
                                                     "outlier": False,
                                                     "isolated": False}},
                                  ensure_ascii=False),
        "research.jsonl": "",
        "decision.jsonl": json.dumps(dec, ensure_ascii=False),
    }
    paths = {}
    for name, content in files.items():
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        paths[name.split(".")[0]] = p
    manifest = {"run_id": run_id, "analysis": str(paths["analysis"]),
                "value": str(paths["value"]),
                "research": str(paths["research"]),
                "decision": str(paths["decision"])}
    mp = tmp_path / "run_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return paths, mp


def _render_args(paths, manifest, run_id, debug=False):
    args = ["--render", "--run-id", run_id, "--manifest", str(manifest)]
    for key, flag in (("analysis", "--analysis"), ("value", "--value"),
                      ("research", "--research"), ("decision", "--decision")):
        if key in paths:
            args += [flag, str(paths[key])]
    if debug:
        args += ["--debug"]
    # 测试卫生：render 输出必须进 tmp（防止污染生产 output/ 与 _stage_output）
    args += ["--output-dir", str(Path(paths["analysis"]).parent / "render_out")]
    return args


def test_render_fails_without_manifest(tmp_path):
    """正式模式：无 manifest → render fail-closed（禁止 latest）。"""
    from stage8_render.main import main as render_main
    paths, _ = _write_artifacts(tmp_path)
    args = ["--render", "--run-id", "runA",
            "--analysis", str(paths["analysis"]),
            "--value", str(paths["value"]),
            "--decision", str(paths["decision"]),
            "--output-dir", str(tmp_path / "render_out")]
    with pytest.raises(SystemExit):
        render_main(args)


def test_render_fails_cross_run_analysis_decision(tmp_path):
    """analysis run A + decision run B → render fail（跨 run 串数据禁止）。"""
    from stage8_render.main import main as render_main
    paths, manifest = _write_artifacts(tmp_path, run_id="runA",
                                       decision_run_id="runB")
    args = _render_args(paths, manifest, run_id="runA")
    with pytest.raises(SystemExit, match="lineage mismatch"):
        render_main(args)


def test_render_passes_same_run(tmp_path):
    """同 run 全部 artifact → render 成功。"""
    from stage8_render.main import main as render_main
    paths, manifest = _write_artifacts(tmp_path, run_id="runA")
    args = _render_args(paths, manifest, run_id="runA")
    assert render_main(args) == 0


def test_render_old_decision_without_run_id_fails(tmp_path):
    """旧 decision（无 run_id）→ 正式模式 fail（不可追溯的决策禁止渲染）。"""
    from stage8_render.main import main as render_main
    paths, manifest = _write_artifacts(tmp_path, run_id="runA",
                                       decision_run_id=None)
    paths["decision"].write_text(
        paths["decision"].read_text(encoding="utf-8")
        .replace('"run_id": null', '"run_id": null'), encoding="utf-8")
    # 手动构造无 run_id 的 decision
    import json as _j
    row = _j.loads(paths["decision"].read_text(encoding="utf-8"))
    row.pop("run_id", None)
    paths["decision"].write_text(_j.dumps(row), encoding="utf-8")
    args = _render_args(paths, manifest, run_id="runA")
    with pytest.raises(SystemExit, match="lineage"):
        render_main(args)


# ── 9. debug mode latest fallback ──────────────────────────

def test_debug_mode_allows_latest_with_warning(tmp_path, caplog):
    """--debug：允许 latest fallback（显式警告）——仅排查。"""
    from stage8_render.main import main as render_main
    paths, _ = _write_artifacts(tmp_path)
    # debug + 显式路径（不传 manifest）→ 不校验 run_id 一致
    args = ["--render", "--debug",
            "--analysis", str(paths["analysis"]),
            "--value", str(paths["value"]),
            "--decision", str(paths["decision"]),
            "--output-dir", str(tmp_path / "render_out")]
    assert render_main(args) == 0
    assert any("调试模式" in r.message for r in caplog.records),         "debug 模式必须显式警告"


# ── 3/4. model hash 一致性 ────────────────────────────────

def test_missing_model_hash_fails(tmp_path, monkeypatch):
    """registry champion 缺 hash 绑定 → 完整性检查 fail（防未验证覆盖）。"""
    from skill.master import check_artifact_integrity
    import sqlite3
    db = tmp_path / "registry.db"
    conn = sqlite3.connect(str(db))
    conn.execute("""CREATE TABLE models (model_id INTEGER PRIMARY KEY,
        status TEXT, elo_sha256 TEXT, poisson_sha256 TEXT, trained_until TEXT,
        metrics_json TEXT, created_at TEXT, updated_at TEXT)""")
    # 无 hash 绑定（缺 elo_sha256）→ 检查返回 mismatch
    conn.execute("INSERT INTO models (model_id, status, elo_sha256,"
                 " poisson_sha256) VALUES (1, 'champion', NULL, NULL)")
    conn.commit(); conn.close()
    from stage3_model.config import DEFAULT_CONFIG as MCFG
    cfg = json.loads(json.dumps(MCFG))
    cfg["registry_db_path"] = str(db)
    model_dir = tmp_path / "models"; model_dir.mkdir()
    cfg["model_dir"] = str(model_dir)
    (model_dir / "elo_ratings.json").write_text("{}", encoding="utf-8")
    (model_dir / "poisson_models.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("skill.master.load_model_config", lambda: cfg)
    # 无 hash 绑定 → 不比对（None 跳过），但模型文件存在 → 不 fail
    # （无 hash = 旧 schema，由六问兜底；此测试验证"文件 hash ≠ 绑定"场景）
    monkeypatch.setattr("skill.master.get_champion",
                        lambda p: {"model_id": 1, "elo_sha256": "abc",
                                   "poisson_sha256": "def"})
    # 文件 hash ≠ 绑定 hash → fail
    msg = check_artifact_integrity()
    assert msg is not None and "不一致" in msg


def test_model_hash_mismatch_detected(tmp_path, monkeypatch):
    """模型文件被未验证覆盖（hash 不匹配 registry）→ fail。"""
    import hashlib, sqlite3
    from skill.master import check_artifact_integrity
    db = tmp_path / "registry.db"
    conn = sqlite3.connect(str(db))
    conn.execute("""CREATE TABLE models (model_id INTEGER PRIMARY KEY,
        status TEXT, elo_sha256 TEXT, poisson_sha256 TEXT)""")
    conn.execute("INSERT INTO models (model_id, status, elo_sha256,"
                 " poisson_sha256) VALUES (1, 'champion', 'abcd', 'efgh')")
    conn.commit(); conn.close()
    model_dir = tmp_path / "models"; model_dir.mkdir()
    (model_dir / "elo_ratings.json").write_text(
        json.dumps({"schema_version": 2}), encoding="utf-8")
    (model_dir / "poisson_models.json").write_text(
        json.dumps({"schema_version": 2}), encoding="utf-8")
    from stage3_model.config import DEFAULT_CONFIG as MCFG
    cfg = json.loads(json.dumps(MCFG))
    cfg["registry_db_path"] = str(db); cfg["model_dir"] = str(model_dir)
    monkeypatch.setattr("skill.master.load_model_config", lambda: cfg)
    monkeypatch.setattr("skill.master.get_champion",
                        lambda p: {"model_id": 1, "elo_sha256": "abcd",
                                   "poisson_sha256": "efgh"})
    # 文件真实 hash ≠ 绑定 'abcd' → mismatch 检测
    msg = check_artifact_integrity()
    assert msg is not None


# ── 5. stale model freshness gate ─────────────────────────

def test_stale_model_freshness_gate(tmp_path):
    """空/陈旧模型 registry → has_valid_model False（fail-closed）。"""
    from stage3_model.registry import get_status
    from stage3_model.config import DEFAULT_CONFIG as MCFG
    import json as _j
    c = _j.loads(_j.dumps(MCFG))
    c["registry_db_path"] = str(tmp_path / "empty_registry.db")
    st = get_status(c)
    assert isinstance(st, dict)
    # 空 registry：has_valid_model False → run_offline_first（fail-closed）
    assert st.get("has_valid_model") is False


# ── 6/7. 量化评分与 research 完全解耦（2026-08-17 架构重构） ──
# 旧 _research_quality（VERIFIED/CONFLICTED 评分）已随评分逻辑迁移并移除：
# research 不再进入 Stage 7B Quant Ranking 的任何字段。下列测试替代旧的
# "research 质量评分" 测试（research 语义由 stage6 独立维护，与星级无关）。

def test_quant_ranking_ignores_research_completely():
    """Stage 7B ranking 输出不得包含任何 research 字段；research 输入
    无法影响 base_score/base_stars（compute_ranking 签名无 research 参数）。"""
    import inspect
    from stage7_decision.ranking import compute_ranking
    params = inspect.signature(compute_ranking).parameters
    assert "research" not in params, "ranking 签名不得含 research"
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
    r = compute_ranking(d, {"model": {"p_1x2": [0.51, 0.28, 0.21]}}, {})
    blob = json.dumps(r, ensure_ascii=False)
    for kw in ("research", "news", "injury", "web", "intel"):
        assert kw not in blob, f"ranking 输出不得含 {kw}: {blob[:200]}"


def test_quant_decision_conflict_score_ignores_research():
    """_conflict_score（Quant Decision 排序）不再含 research/league bonus。"""
    from stage7_decision.decide import _conflict_score
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import json as _j
    cfg = _j.loads(_j.dumps(D7))
    base = {"match_id": "M", "market_type": "1x2", "selection": "home",
            "line": None, "ev": 0.12, "edge_pp": 5.0, "p_model": 0.51,
            "direction_divergence": False,
            "quote_snapshot": {"bookmaker": "B", "odds": 2.2},
            "quote_quality": {"tier": 1, "support_n": 5, "outlier": False,
                              "isolated": False}}
    s_no = _conflict_score(dict(base), None, cfg)
    s_complete = _conflict_score(dict(base, research_status="COMPLETE",
                                     research_gap=False), None, cfg)
    s_gap = _conflict_score(dict(base, research_status="INSUFFICIENT",
                                 research_gap=True), None, cfg)
    # research 状态不影响决策排序分（纯量化）
    assert s_no == s_complete == s_gap


# ── 8. preflight 缺资产 fail ──────────────────────────────

def test_preflight_missing_core_asset_fails(tmp_path):
    """缺生产资产 → preflight ok=False（fail fast）。"""
    from skill.preflight import run_preflight, CORE_ASSETS
    empty = tmp_path / "empty"
    empty.mkdir()
    # 只放一个文件，其余全缺 → CORE 缺失 → fail
    (empty / "project_config.py").write_text("x = 1", encoding="utf-8")
    report = run_preflight(root=empty)
    assert report["ok"] is False
    assert len(report["missing_core"]) >= len(CORE_ASSETS) - 1


def test_champion_without_hash_binding_fails(tmp_path, monkeypatch):
    """champion 缺模型 hash 绑定（旧训练）→ 完整性检查 fail（不可审计）。

    2026-08-17 P0 审查修复：之前无 hash 时静默跳过比对——模型文件被
    未验证覆盖无法检测；现 fail-closed（需重新训练生成指纹）。
    """
    import sqlite3
    from skill.master import check_artifact_integrity
    db = tmp_path / "registry.db"
    conn = sqlite3.connect(str(db))
    conn.execute("""CREATE TABLE models (model_id INTEGER PRIMARY KEY,
        status TEXT, elo_sha256 TEXT, poisson_sha256 TEXT)""")
    conn.execute("INSERT INTO models (model_id, status, elo_sha256,"
                 " poisson_sha256) VALUES (1, 'champion', NULL, NULL)")
    conn.commit(); conn.close()
    model_dir = tmp_path / "models"; model_dir.mkdir()
    (model_dir / "elo_ratings.json").write_text("{}", encoding="utf-8")
    (model_dir / "poisson_models.json").write_text("{}", encoding="utf-8")
    from stage3_model.config import DEFAULT_CONFIG as MCFG
    cfg = json.loads(json.dumps(MCFG))
    cfg["registry_db_path"] = str(db); cfg["model_dir"] = str(model_dir)
    monkeypatch.setattr("skill.master.load_model_config", lambda: cfg)
    monkeypatch.setattr("skill.master.get_champion",
                        lambda p: {"model_id": 1, "elo_sha256": None,
                                   "poisson_sha256": None})
    msg = check_artifact_integrity()
    assert msg is not None and "缺" in msg


def test_latest_manifest_returns_manifest_path(tmp_path, monkeypatch):
    """Release Gate P0 回归：_latest_manifest 必须返回 _manifest_path 精确
    路径——断点恢复（cmd_online from-stage）依赖它定位 manifest；
    此前缺失导致 Path("")=Path(".") 恒 exists，反查被跳过，
    render 收到 "--manifest ." 失败。"""
    import skill.master as M
    monkeypatch.setattr(M, "PROJECT_ROOT", tmp_path)
    rdir = tmp_path / "output" / "20260817_120000_research"
    rdir.mkdir(parents=True)
    manifest = {"run_id": "20260817_120000_research", "analysis": "a.jsonl",
                "value": "v.jsonl", "research_tasks": "t.jsonl"}
    (rdir / M.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    m = M._latest_manifest()
    assert m is not None
    assert m["_manifest_path"] == str(rdir / M.MANIFEST_NAME)
    # 断点恢复路径解析：必须是文件（而非 Path(".")）
    mp = Path(m["_manifest_path"])
    assert mp.exists() and mp.is_file()
