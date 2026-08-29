"""history_index.py 测试：用临时目录构造假历史数据库结构。"""
import json
from pathlib import Path

from stage2_quality.history_index import (
    build_history_index, load_history_index, save_history_index,
)


def _write_season(league_dir: Path, season: str, match_count: int,
                  finished: int, coverage: float, trainable: bool,
                  extra: dict | None = None) -> None:
    meta = {
        "status": "success",
        "season": season,
        "match_count": match_count,
        "finished_match_count": finished,
        "score_coverage_ratio": coverage,
        "trainable": trainable,
        "coverage_status": "complete" if coverage >= 0.9 else "partial",
    }
    if extra:
        meta.update(extra)
    season_dir = league_dir / season
    season_dir.mkdir(parents=True)
    (season_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def _make_history_root(tmp_path: Path) -> Path:
    root = tmp_path / "历史数据库"
    epl = root / "leagues" / "英格兰" / "628_英超"
    _write_season(epl, "2024-2025", 380, 375, 0.97, True)
    _write_season(epl, "2025-2026", 190, 185, 0.95, True)

    # 杯赛
    fa = root / "cups" / "英格兰" / "17_英足总杯"
    _write_season(fa, "2025-2026", 100, 80, 0.80, False)

    # 目录名不合规（应跳过）
    (root / "leagues" / "英格兰" / "无ID联赛").mkdir(parents=True)
    return root


def test_build_history_index(tmp_path):
    root = _make_history_root(tmp_path)
    index = build_history_index(root)
    assert set(index.keys()) == {"628", "17"}

    epl = index["628"]
    assert epl["name"] == "英超"
    assert epl["country"] == "英格兰"
    assert epl["route"] == "leagues"
    assert epl["season_count"] == 2
    assert epl["finished_total"] == 375 + 185
    assert epl["latest_season"] == "2025-2026"
    assert epl["latest_trainable"] is True

    fa = index["17"]
    assert fa["route"] == "cups"
    assert fa["finished_total"] == 80
    assert fa["latest_trainable"] is False


def test_build_history_index_missing_root(tmp_path):
    index = build_history_index(tmp_path / "不存在")
    assert index == {}


def test_build_history_index_empty_root(tmp_path):
    root = tmp_path / "历史数据库"
    (root / "leagues").mkdir(parents=True)
    index = build_history_index(root)
    assert index == {}


def test_build_history_index_bad_metadata_skipped(tmp_path):
    root = tmp_path / "历史数据库"
    league = root / "leagues" / "中国" / "111_测试联赛"
    season = league / "2025-2026"
    season.mkdir(parents=True)
    (season / "metadata.json").write_text("{ 这不是JSON", encoding="utf-8")
    index = build_history_index(root)
    assert index == {}


def test_save_and_load_index_roundtrip(tmp_path):
    index = {"628": {"name": "英超", "season_count": 3}}
    path = tmp_path / "cache" / "history_index.json"
    save_history_index(index, path)
    loaded = load_history_index(path)
    assert loaded == index


def test_load_history_index_missing(tmp_path):
    assert load_history_index(tmp_path / "不存在.json") is None
    assert load_history_index(None) is None
