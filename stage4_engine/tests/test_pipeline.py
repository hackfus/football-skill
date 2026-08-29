"""Pipeline 端到端测试：质量过滤、队伍 ID 映射、三引擎聚合输出。"""
import json

from stage4_engine.pipeline import run_pipeline, resolve_team_ids
from stage4_engine.team_resolver import TeamResolver
from .conftest import (make_football_db, make_training_db, make_models,
                       make_quality_jsonl)


def _setup(tmp_path, cfg):
    make_football_db(tmp_path / "football.db")
    make_training_db(tmp_path / "training.db")
    make_models(cfg)
    quality = tmp_path / "quality.jsonl"
    make_quality_jsonl(quality, n_passable=2, n_fail=1)
    return quality


def test_pipeline_end_to_end(tmp_path, cfg):
    quality = _setup(tmp_path, cfg)
    paths = run_pipeline(cfg, quality_path=quality)
    with open(paths["jsonl"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    assert len(records) == 2  # 2 passable，fail 被过滤
    rec = records[0]
    assert rec["match_id"] == "1001"
    assert rec["model"]["p_1x2"] is not None
    assert abs(sum(rec["model"]["p_1x2"]) - 1.0) < 1e-6
    assert rec["model"]["lambda"]["lam_home"] > 0
    assert rec["model"]["score_matrix"] is not None
    assert rec["market"]["current_market"]["n_companies"] == 5
    assert rec["context"]["league"] is not None
    assert rec["quality"]["verdict"] == "PASS"

    with open(paths["summary"], encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["total"] == 2
    assert summary["coverage"]["model_p_1x2"] == 1.0
    # champion 审计元数据（mixed 模式必须有合法 champion）
    assert summary["champion"]["model_mode"] == "mixed"
    assert summary["champion"]["model_id"] is not None
    assert summary["champion"]["weight_elo"] == 0.5
    assert summary["champion"]["champion_version"] == "v-test"


def test_team_id_mapping_sources(tmp_path, cfg):
    """1001 走 analysis 表；1002 无 analysis 记录 → 名称解析。"""
    quality = _setup(tmp_path, cfg)
    paths = run_pipeline(cfg, quality_path=quality)
    with open(paths["jsonl"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    by_id = {r["match_id"]: r for r in records}
    assert by_id["1001"]["team_ids"]["home"] == "27"
    assert by_id["1001"]["team_ids"]["away"] == "29"
    assert by_id["1001"]["team_ids"]["source"] == "analysis"
    assert by_id["1001"]["team_ids"]["resolution"] == \
        {"home": "analysis", "away": "analysis"}
    assert by_id["1002"]["team_ids"]["source"] == "name"
    assert by_id["1002"]["team_ids"]["home"] == "27"
    assert by_id["1002"]["team_ids"]["resolution"]["home"] == "exact"


def test_pipeline_no_passable(tmp_path, cfg):
    make_football_db(tmp_path / "football.db")
    make_training_db(tmp_path / "training.db")
    make_models(cfg)
    quality = tmp_path / "quality.jsonl"
    make_quality_jsonl(quality, n_passable=0, n_fail=2)
    paths = run_pipeline(cfg, quality_path=quality)
    with open(paths["jsonl"], encoding="utf-8") as f:
        assert f.read().strip() == ""
    with open(paths["summary"], encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["total"] == 0


def test_pipeline_skip_quality(tmp_path, cfg):
    make_football_db(tmp_path / "football.db")
    make_training_db(tmp_path / "training.db")
    make_models(cfg)
    paths = run_pipeline(cfg, skip_quality=True)
    with open(paths["jsonl"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == 1
    assert records[0]["quality"] is None  # skip-quality 不带质量信息
    assert records[0]["market"]["current_market"]["n_companies"] == 5


def test_pipeline_limit(tmp_path, cfg):
    quality = _setup(tmp_path, cfg)
    paths = run_pipeline(cfg, quality_path=quality, limit=1)
    with open(paths["jsonl"], encoding="utf-8") as f:
        assert len(f.readlines()) == 1


def test_resolve_team_ids_fallback(tmp_path, cfg):
    """名称解析兜底：analysis 缺失时按名称 + 联赛上下文解析。"""
    import sqlite3
    make_football_db(tmp_path / "football.db", with_analysis=False)
    make_training_db(tmp_path / "training.db")
    fb = sqlite3.connect(str(tmp_path / "football.db"))
    fb.row_factory = sqlite3.Row
    tr = sqlite3.connect(str(tmp_path / "training.db"))
    tr.row_factory = sqlite3.Row
    try:
        resolver = TeamResolver(tr)
        h, a, source, hs, as_ = resolve_team_ids(fb, resolver, {
            "match_id": "1001", "home_team": "主队A", "away_team": "客队B",
            "sclass_id": "36"})
        assert (h, a, source, hs, as_) == ("27", "29", "name", "exact", "exact")
        h, a, source, hs, as_ = resolve_team_ids(fb, resolver, {
            "match_id": "1001", "home_team": "不存在队", "away_team": "也不存在",
            "sclass_id": "36"})
        assert (h, a, source) == (None, None, "none")
        assert hs == "unresolved"
    finally:
        fb.close()
        tr.close()


# ── Neutral venue 在线传递（2026-08-15）──────────────────

def test_pipeline_forwards_neutral_to_model_engine(tmp_path, cfg, monkeypatch):
    """F. quality 记录的 is_neutral → engine_match → model_engine.run(is_neutral)。"""
    quality = _setup(tmp_path, cfg)
    # 给 1001（passable）加 is_neutral=1，1002 保持 0
    recs = []
    with open(quality, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["match_id"] == "1001":
                r["is_neutral"] = 1
            else:
                r["is_neutral"] = 0
            recs.append(r)
    with open(quality, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    captured = []
    from stage4_engine import model_engine as me_mod
    orig_run = me_mod.ModelEngine.run

    def spy_run(self, competition_id, home_id, away_id, is_neutral=False):
        captured.append(is_neutral)
        return orig_run(self, competition_id, home_id, away_id, is_neutral)

    monkeypatch.setattr(me_mod.ModelEngine, "run", spy_run)
    paths = run_pipeline(cfg, quality_path=quality)
    assert captured  # model_engine.run 被调用
    # 1001（is_neutral=1）→ True；1002（0）→ False（调用顺序与 quality 记录一致）
    assert True in captured, f"neutral 未传递: {captured}"
    assert False in captured


def test_pipeline_missing_neutral_warns(tmp_path, cfg, monkeypatch, caplog):
    """is_neutral 缺失（旧 quality 产物）→ 可观测 warning，按默认非中立处理。"""
    quality = _setup(tmp_path, cfg)
    # 移除 is_neutral 字段（模拟旧产物）
    recs = []
    with open(quality, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r.pop("is_neutral", None)
            recs.append(r)
    with open(quality, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import logging
    with caplog.at_level(logging.WARNING, logger="stage4_engine.pipeline"):
        paths = run_pipeline(cfg, quality_path=quality)
    assert any("is_neutral" in m for m in caplog.messages), "缺失警告未输出"
    with open(paths["jsonl"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    assert len(records) == 2  # 默认非中立照常分析


# ── Release Gate：概率 sanity check（fail-closed） ──────────

def test_probability_sane_accepts_normalized():
    from stage4_engine.pipeline import _probability_sane
    assert _probability_sane({"p_1x2": [0.51, 0.28, 0.21],
                              "score_matrix": [[0.1, 0.2], [0.3, 0.4]]}) is True
    # elo_only 无 matrix → 正常
    assert _probability_sane({"p_1x2": [0.5, 0.25, 0.25]}) is True


def test_probability_sane_rejects_non_normalized():
    from stage4_engine.pipeline import _probability_sane
    assert _probability_sane({"p_1x2": [0.6, 0.3, 0.2]}) is False
    assert _probability_sane({"p_1x2": [0.5, 0.25, 0.25],
                              "score_matrix": [[0.3, 0.3], [0.3, 0.3]]}) is False


def test_probability_sane_rejects_nan_inf():
    from stage4_engine.pipeline import _probability_sane
    import math
    assert _probability_sane({"p_1x2": [float('nan'), 0.5, 0.5]}) is False
    assert _probability_sane({"p_1x2": [0.5, 0.25, 0.25],
                              "score_matrix": [[float('inf'), 0.2], [0.3, 0.4]]}) is False
