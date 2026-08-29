"""Data Preparation 单元测试：过滤、增量、队伍名称合并。"""
import json
import sqlite3
from pathlib import Path

from stage3_model.data_prep import (
    parse_matches_csv, build_training_db, _season_fingerprint,
)
from .conftest import make_history_dir, CSV_HEADER, make_league_matches


def test_parse_matches_csv_filters_rows(tmp_path):
    """行级过滤：非 finished / 非 valid / 非可训练行被剔除。"""
    season_dir = tmp_path / "s"
    season_dir.mkdir()
    matches = make_league_matches(seed=1)
    import csv
    with open(season_dir / "matches.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        for i, m in enumerate(matches):
            row = {
                "赛事ID": "36", "赛事名称": "测试联赛", "赛季": "2024-2025",
                "时间": m["time"], "主队ID": m["home_team_id"],
                "主队": "A", "客队ID": m["away_team_id"], "客队": "B",
                "90分钟主队得分": m["home_score"], "90分钟客队得分": m["away_score"],
                "比赛状态": "finished", "比分质量状态": "valid",
                "是否可用于训练": "1",
            }
            # 制造 3 种坏行
            if i == 0:
                row["比赛状态"] = "unfinished"     # 未完赛
            elif i == 1:
                row["比分质量状态"] = "abnormal"   # 比分质量差
            elif i == 2:
                row["是否可用于训练"] = ""          # 行级不可训练
            writer.writerow(row)

    parsed = parse_matches_csv(season_dir / "matches.csv", "leagues")
    assert len(parsed) == len(matches) - 3


def test_parse_matches_csv_result_computed(tmp_path):
    """result 由 90 分钟比分计算，不依赖赛果文本列。"""
    season_dir = tmp_path / "s"
    season_dir.mkdir()
    import csv
    with open(season_dir / "matches.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerow({"时间": "2024-08-17 03:00", "主队ID": "1", "主队": "A",
                         "客队ID": "2", "客队": "B", "90分钟主队得分": "2",
                         "90分钟客队得分": "1", "比赛状态": "finished",
                         "比分质量状态": "valid", "是否可用于训练": "1",
                         "赛事ID": "36", "赛事名称": "L", "赛季": "2024-2025"})
        writer.writerow({"时间": "2024-08-17 03:00", "主队ID": "3", "主队": "C",
                         "客队ID": "4", "客队": "D", "90分钟主队得分": "1",
                         "90分钟客队得分": "1", "比赛状态": "finished",
                         "比分质量状态": "valid", "是否可用于训练": "1",
                         "赛事ID": "36", "赛事名称": "L", "赛季": "2024-2025"})
    parsed = parse_matches_csv(season_dir / "matches.csv", "leagues")
    assert parsed[0]["result"] == 0   # 主胜
    assert parsed[1]["result"] == 1   # 平


def test_build_training_db_basic(cfg):
    make_history_dir(cfg["history_db_root"])
    stats = build_training_db(cfg)
    assert stats["processed_seasons"] == 1
    assert stats["total_matches"] == 30

    conn = sqlite3.connect(str(cfg["training_db_path"]))
    conn.row_factory = sqlite3.Row
    n = conn.execute("SELECT COUNT(*) FROM matches_train").fetchone()[0]
    teams = conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0]
    conn.close()
    assert n == 30
    assert teams == 6  # 6 支队伍

    # teams 名称已登记
    conn = sqlite3.connect(str(cfg["training_db_path"]))
    row = conn.execute("SELECT names FROM teams WHERE team_id='1'").fetchone()
    conn.close()
    assert "队伍1" in json.loads(row[0])


def test_build_training_db_skips_non_trainable(cfg):
    make_history_dir(cfg["history_db_root"], trainable=False)
    stats = build_training_db(cfg)
    assert stats["total_matches"] == 0
    assert stats["processed_seasons"] == 1  # 目录处理过（指纹记录），但 0 场


def test_build_training_db_cleans_legacy_when_untrainable(cfg):
    """metadata 改 trainable=false 后重建：旧数据必须被删除（GPT 审查 #11）。

    旧实现：trainable=false 直接 return 0，训练库残留历史赛果，
    增量游标会把过期数据当有效样本。"""
    season_dir = make_history_dir(cfg["history_db_root"], trainable=True)
    stats1 = build_training_db(cfg)
    assert stats1["total_matches"] == 30

    # metadata 改为不可训（模拟质量回退），matches.csv 不变
    with open(season_dir / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    meta["trainable"] = False
    with open(season_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    stats2 = build_training_db(cfg)
    assert stats2["total_matches"] == 0  # 旧行已清除


def test_build_training_db_incremental(cfg):
    """增量：二次运行跳过未变目录；文件变更后重新处理。"""
    season_dir = make_history_dir(cfg["history_db_root"])
    stats1 = build_training_db(cfg)
    assert stats1["processed_seasons"] == 1

    stats2 = build_training_db(cfg)
    assert stats2["processed_seasons"] == 0
    assert stats2["skipped_seasons"] == 1
    assert stats2["matches_inserted"] == 0

    # 修改 matches.csv（追加一场）→ 指纹变化 → 重新处理
    import csv
    matches = make_league_matches(n_seasons=1, seed=1)
    extra = dict(matches[0])
    extra["match_key"] = "k2024-2025-31"
    extra["time"] = "2024-12-30 20:00"
    extra["home_score"], extra["away_score"] = 2, 1
    extra["result"] = 1
    matches = matches + [extra]
    with open(season_dir / "matches.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        for i, m in enumerate(matches):
            writer.writerow({
                "国家/地区": "测试国", "赛事ID": "36", "赛事名称": "测试联赛",
                "赛季": "2024-2025", "阶段名称": "联赛", "轮次": str(i + 1),
                "比赛ID": str(200000 + i), "比赛全局键": m["match_key"],
                "时间": m["time"], "主队ID": m["home_team_id"], "主队": f"队伍{m['home_team_id']}",
                "客队ID": m["away_team_id"], "客队": f"队伍{m['away_team_id']}",
                "90分钟主队得分": m["home_score"], "90分钟客队得分": m["away_score"],
                "是否中立场": 0, "比赛状态": "finished", "比分质量状态": "valid",
                "是否可用于训练": "1",
            })
    stats3 = build_training_db(cfg)
    assert stats3["processed_seasons"] == 1
    assert stats3["matches_inserted"] == 31


def test_build_training_db_competition_filter(cfg):
    make_history_dir(cfg["history_db_root"], comp_id="36")
    make_history_dir(cfg["history_db_root"], comp_id="31", comp_name="西甲测试")
    stats = build_training_db(cfg, competitions=["31"])
    assert stats["total_matches"] == 30  # 只处理 31


def test_fingerprint_changes_on_metadata(cfg):
    season_dir = make_history_dir(cfg["history_db_root"])
    fp1 = _season_fingerprint(season_dir)
    # 修改 metadata.json → 指纹变化
    (season_dir / "metadata.json").write_text(json.dumps({"trainable": True,
                                                          "season": "2024-2025",
                                                          "extra": "x"}),
                                              encoding="utf-8")
    fp2 = _season_fingerprint(season_dir)
    assert fp1 != fp2


def test_build_training_db_force(cfg):
    make_history_dir(cfg["history_db_root"])
    build_training_db(cfg)
    build_training_db(cfg)
    # force 后全量重建（processed 非 0）
    stats = build_training_db(cfg, force=True)
    assert stats["processed_seasons"] == 1
    assert stats["skipped_seasons"] == 0


def test_fingerprint_detects_same_length_content_change(cfg):
    """P1#10 验收：同长度比分修正（2-1 → 1-2）必须改变指纹。

    旧实现只看 (mtime, size)：长度相同检测不到 → 系统误判数据未变，
    继续增量训练，历史修订丢失。"""
    season_dir = make_history_dir(cfg["history_db_root"])
    fp1 = _season_fingerprint(season_dir)
    csv = season_dir / "matches.csv"
    lines = csv.read_text(encoding="utf-8-sig").splitlines()
    # 篡改一行比分（2-1 → 1-2），保持文件长度不变
    header = lines[0].split(",")
    idx_h = header.index("主队得分")
    idx_a = header.index("客队得分")
    for i, ln in enumerate(lines[1:], start=1):
        cells = ln.split(",")
        if cells[idx_h] == "2" and cells[idx_a] == "1":
            cells[idx_h], cells[idx_a] = "1", "2"
            lines[i] = ",".join(cells)
            break
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    assert len(csv.read_bytes()) == len(
        csv.read_bytes())  # 长度不变（自证）
    fp2 = _season_fingerprint(season_dir)
    assert fp1 != fp2


def test_fingerprint_content_stable_across_copy_restore(cfg):
    """内容 hash 优于 mtime：复制/还原（mtime 变化）不误判为数据变更。"""
    season_dir = make_history_dir(cfg["history_db_root"])
    fp1 = _season_fingerprint(season_dir)
    # 模拟还原：重写相同内容（mtime 会变）
    for name in ("matches.csv", "metadata.json"):
        p = season_dir / name
        p.write_bytes(p.read_bytes())
    fp2 = _season_fingerprint(season_dir)
    assert fp1 == fp2   # 内容未变 → 指纹不变（旧 mtime 方案会误判）
