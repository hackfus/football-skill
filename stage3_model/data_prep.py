"""
数据准备 — 历史数据库（CSV）→ data/training.db（SQLite，增量）

- 赛季级过滤：metadata.json 的 trainable == true
- 行级过滤：是否可用于训练=1 + 比赛状态=finished + 比分质量状态=valid
- 增量：以赛季目录内 (matches.csv, metadata.json) 的 mtime+size 为指纹，
  未变化的赛季目录跳过；--force 全量重建。
- 队伍：以数字 ID 为主键（跨赛事统一、跨赛季稳定），名称列表记录改名。

训练库只含赛果信息（无赔率），满足"模型输入禁止有赔率"的架构约束。
"""
import csv
import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# matches.csv 关键列名（72 列统一表头，UTF-8-sig + CRLF + 逗号）
COL_TIME = "时间"
COL_SEASON = "赛季"
COL_COMP_ID = "赛事ID"
COL_COMP_NAME = "赛事名称"
COL_COUNTRY = "国家/地区"
COL_STAGE = "阶段名称"
COL_ROUND = "轮次"
COL_MATCH_KEY = "比赛全局键"
COL_HOME_ID = "主队ID"
COL_HOME_NAME = "主队"
COL_AWAY_ID = "客队ID"
COL_AWAY_NAME = "客队"
# 实测：爬虫把完赛比分写在「主队得分/客队得分」，「90分钟主队得分/客队得分」多数为空
COL_HOME_SCORE = "主队得分"
COL_AWAY_SCORE = "客队得分"
COL_HOME_90 = "90分钟主队得分"
COL_AWAY_90 = "90分钟客队得分"
COL_NEUTRAL = "是否中立场"
COL_STATE = "比赛状态"
COL_SCORE_QUALITY = "比分质量状态"
COL_TRAINABLE = "是否可用于训练"

STATE_FINISHED = "finished"
SCORE_QUALITY_VALID = "valid"
TRAINABLE_YES = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS matches_train (
    match_key       TEXT PRIMARY KEY,
    match_id        TEXT,
    time            TEXT NOT NULL,          -- 'YYYY-MM-DD HH:MM' 北京时间
    season          TEXT,
    competition_id  TEXT,
    competition_name TEXT,
    route           TEXT,                   -- leagues / cups
    country         TEXT,
    stage_name      TEXT,
    round_text      TEXT,
    is_neutral      INTEGER DEFAULT 0,
    home_team_id    TEXT,
    away_team_id    TEXT,
    home_score      INTEGER,
    away_score      INTEGER,
    result          INTEGER                 -- 0=主胜 1=平 2=客胜（与概率数组索引一致，按 90 分钟比分）
);
CREATE INDEX IF NOT EXISTS idx_mt_home ON matches_train(home_team_id);
CREATE INDEX IF NOT EXISTS idx_mt_away ON matches_train(away_team_id);
CREATE INDEX IF NOT EXISTS idx_mt_comp_time ON matches_train(competition_id, time);

CREATE TABLE IF NOT EXISTS teams (
    team_id     TEXT PRIMARY KEY,
    names       TEXT NOT NULL,              -- JSON 数组（按出现顺序去重）
    last_seen   TEXT
);

CREATE TABLE IF NOT EXISTS prep_state (
    season_dir  TEXT PRIMARY KEY,           -- 相对历史数据库根的目录路径
    fingerprint TEXT                        -- (matches.csv, metadata.json) 的 mtime+size 指纹
);

CREATE TABLE IF NOT EXISTS prep_meta (
    key     TEXT PRIMARY KEY,
    value   TEXT
);
"""


def _compute_dataset_version(conn: sqlite3.Connection) -> str:
    """全部赛季指纹的聚合 hash —— 任何赛季数据修订（含历史补录/改写）

    都会改变指纹 → dataset_version 变化 → 训练侧据此判定全量重训
    （增量游标只按时间前进，发现不了老数据的修改）。
    """
    rows = conn.execute(
        "SELECT season_dir, fingerprint FROM prep_state ORDER BY season_dir"
    ).fetchall()
    payload = "|".join(f"{r['season_dir']}#{r['fingerprint']}" for r in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _as_int(v) -> Optional[int]:
    try:
        n = int(float(v))
        return n if n >= 0 else None
    except (TypeError, ValueError):
        return None


def _is_true(v) -> bool:
    if v is None:
        return False
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "是", "ok")


def parse_matches_csv(csv_path: Path, route: str) -> list[dict]:
    """解析单个赛季 matches.csv，返回通过行级质量过滤的比赛 dict 列表。"""
    matches: list[dict] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 行级质量过滤
            if row.get(COL_STATE, "").strip() != STATE_FINISHED:
                continue
            if row.get(COL_SCORE_QUALITY, "").strip() != SCORE_QUALITY_VALID:
                continue
            if row.get(COL_TRAINABLE, "").strip() != TRAINABLE_YES:
                continue

            home_id = (row.get(COL_HOME_ID) or "").strip()
            away_id = (row.get(COL_AWAY_ID) or "").strip()
            # 比分来源：主队得分列优先，90 分钟列兜底。
            # 注意不能用 `or` 合并：0 分是合法值（falsy），`0 or None` 会把零封场次丢弃。
            home_main = _as_int(row.get(COL_HOME_SCORE))
            away_main = _as_int(row.get(COL_AWAY_SCORE))
            home_score = home_main if home_main is not None else _as_int(row.get(COL_HOME_90))
            away_score = away_main if away_main is not None else _as_int(row.get(COL_AWAY_90))
            match_time = (row.get(COL_TIME) or "").strip()
            if not (home_id and away_id and match_time):
                continue
            if home_score is None or away_score is None:
                continue  # 完赛但无 90 分钟比分（如判负场），不入训练集

            # result 编码：0=主胜 1=平 2=客胜（与 (p_home, p_draw, p_away) 索引一致）
            if home_score > away_score:
                result = 0
            elif home_score == away_score:
                result = 1
            else:
                result = 2

            matches.append({
                "match_key": (row.get(COL_MATCH_KEY)
                              or f"{route}:{match_time}:{home_id}:{away_id}").strip(),
                "time": match_time,
                "season": (row.get(COL_SEASON) or "").strip(),
                "competition_id": (row.get(COL_COMP_ID) or "").strip(),
                "competition_name": (row.get(COL_COMP_NAME) or "").strip(),
                "route": route,
                "country": (row.get(COL_COUNTRY) or "").strip(),
                "stage_name": (row.get(COL_STAGE) or "").strip(),
                "round_text": (row.get(COL_ROUND) or "").strip(),
                "is_neutral": 1 if _is_true(row.get(COL_NEUTRAL)) else 0,
                "home_team_id": home_id,
                "away_team_id": away_id,
                "home_name": (row.get(COL_HOME_NAME) or "").strip(),
                "away_name": (row.get(COL_AWAY_NAME) or "").strip(),
                "home_score": home_score,
                "away_score": away_score,
                "result": result,
            })
    return matches


def _season_fingerprint(season_dir: Path) -> Optional[str]:
    """(matches.csv, metadata.json) 的内容 SHA-256 指纹；文件缺失返回 None。

    内容 hash 而非 (mtime, size)：同长度比分修正（如 2-1 → 1-2）、文件
    复制/还原等 mtime/size 检测不到的变更也能被发现——否则系统会误判
    "历史数据未变化"而继续增量训练。
    """
    import hashlib
    parts = []
    for name in ("matches.csv", "metadata.json"):
        p = season_dir / name
        if not p.exists():
            return None
        try:
            digest = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        except OSError:
            return None
        parts.append(f"{name}:{digest}")
    return "|".join(parts)


def _iter_season_dirs(history_root: Path):
    """遍历 历史数据库/{leagues,cups}/国家/联赛ID_名称/赛季/ 目录。"""
    for route in ("leagues", "cups"):
        route_dir = history_root / route
        if not route_dir.is_dir():
            continue
        for country_dir in sorted(route_dir.iterdir()):
            if not country_dir.is_dir():
                continue
            for comp_dir in sorted(country_dir.iterdir()):
                if not comp_dir.is_dir():
                    continue
                for season_dir in sorted(comp_dir.iterdir()):
                    if season_dir.is_dir():
                        yield route, season_dir


def _read_season_meta(season_dir: Path) -> Optional[dict]:
    try:
        with open(season_dir / "metadata.json", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _merge_team_names(cursor: sqlite3.Cursor, team_id: str,
                      names: list[str], last_time: str) -> None:
    """登记队伍名称：新名追加到已有列表（记录改名/译名差异）。"""
    seen = [n for n in names if n]
    if not seen:
        return
    row = cursor.execute("SELECT names FROM teams WHERE team_id = ?", (team_id,)).fetchone()
    if row:
        merged = json.loads(row["names"])
        for n in seen:
            if n not in merged:
                merged.append(n)
        cursor.execute("UPDATE teams SET names = ?, last_seen = ? WHERE team_id = ?",
                       (json.dumps(merged, ensure_ascii=False), last_time, team_id))
    else:
        cursor.execute("INSERT INTO teams (team_id, names, last_seen) VALUES (?, ?, ?)",
                       (team_id, json.dumps(seen, ensure_ascii=False), last_time))


def _upsert_season(conn: sqlite3.Connection, route: str, season_dir: Path) -> int:
    """处理一个赛季目录：删除该赛季旧行 + 插入新行，返回插入场次数。

    不可训 / CSV 缺失 / 解析为空时仍删除该赛季旧行——否则 metadata 改成
    trainable=false 或抓取失败后，训练库里会残留历史数据（过时赛果被
    当作有效训练样本，增量游标还会把它们读进模型）。
    """
    meta = _read_season_meta(season_dir)
    csv_path = season_dir / "matches.csv"
    matches = parse_matches_csv(csv_path, route) if csv_path.exists() else []
    # trainable 明确为 False：数据不可用于训练，只删旧行不插入
    if matches and (meta is None or meta.get("trainable")):
        cursor = conn.cursor()
        # 一个赛季目录 = 唯一 (competition_id, season)，先删旧数据（覆盖爬虫修正后的重抓）
        cursor.execute("DELETE FROM matches_train WHERE competition_id = ? AND season = ?",
                       (matches[0]["competition_id"], matches[0]["season"]))

        for m in matches:
            cursor.execute(
                """INSERT OR REPLACE INTO matches_train
                   (match_key, time, season, competition_id, competition_name,
                    route, country, stage_name, round_text, is_neutral,
                    home_team_id, away_team_id, home_score, away_score, result)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (m["match_key"], m["time"], m["season"],
                 m["competition_id"], m["competition_name"], m["route"], m["country"],
                 m["stage_name"], m["round_text"], m["is_neutral"],
                 m["home_team_id"], m["away_team_id"], m["home_score"], m["away_score"],
                 m["result"]),
            )
            _merge_team_names(cursor, m["home_team_id"], [m["home_name"]], m["time"])
            _merge_team_names(cursor, m["away_team_id"], [m["away_name"]], m["time"])

        conn.commit()
        return len(matches)

    # 无可用数据：若元数据能定位该赛季，删除旧行防止残留
    # （competition_id 从目录名前缀取，与联赛过滤口径一致，如 "36_英超" → "36"）
    if meta:
        comp_id = season_dir.parent.name.split("_", 1)[0].strip()
        season = str(meta.get("season") or "").strip()
        if comp_id and season:
            conn.execute("DELETE FROM matches_train WHERE competition_id = ? AND season = ?",
                         (comp_id, season))
            conn.commit()
            logger.info("清理不可训/无数据赛季残留: %s %s", comp_id, season)
    return 0


def build_training_db(cfg: dict, force: bool = False,
                      competitions: Optional[list[str]] = None) -> dict:
    """
    构建 / 增量更新训练库。

    - force=True：清空重建（全量扫描）
    - competitions 非空：只处理指定联赛 ID（用于快速冒烟/聚焦回测）
    返回统计 {processed_seasons, skipped_seasons, matches_inserted, total_matches}
    """
    history_root = cfg["history_db_root"]
    db_path = cfg["training_db_path"]
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        if force:
            conn.execute("DELETE FROM matches_train")
            conn.execute("DELETE FROM teams")
            conn.execute("DELETE FROM prep_state")
            conn.commit()
            logger.info("--force：训练库已清空重建")

        processed = skipped = inserted = 0
        for route, season_dir in _iter_season_dirs(history_root):
            # 联赛过滤（按目录名前缀 ID，如 "36_英超" → "36"）
            if competitions is not None:
                comp_id = season_dir.parent.name.split("_", 1)[0]
                if comp_id not in competitions:
                    continue

            fingerprint = _season_fingerprint(season_dir)
            if fingerprint is None:
                continue
            rel = season_dir.relative_to(history_root).as_posix()
            row = conn.execute(
                "SELECT fingerprint FROM prep_state WHERE season_dir = ?", (rel,)
            ).fetchone()
            if not force and row and row["fingerprint"] == fingerprint:
                skipped += 1
                continue

            n = _upsert_season(conn, route, season_dir)
            conn.execute(
                """INSERT INTO prep_state (season_dir, fingerprint) VALUES (?, ?)
                   ON CONFLICT(season_dir) DO UPDATE SET fingerprint = excluded.fingerprint""",
                (rel, fingerprint),
            )
            conn.commit()
            processed += 1
            inserted += n
            if n:
                logger.info("处理 %s: %d 场", rel, n)

        total = conn.execute("SELECT COUNT(*) FROM matches_train").fetchone()[0]
        # 数据集版本：任何赛季指纹变化（新增/修订/删除）都会改变该值，
        # 训练侧据此检测历史修订并触发全量重训（见 main.py _should_full_retrain）
        ds_ver = _compute_dataset_version(conn)
        conn.execute(
            """INSERT INTO prep_meta (key, value) VALUES ('dataset_version', ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (ds_ver,),
        )
        conn.commit()
        logger.info("训练库构建完成: 处理 %d 赛季, 跳过 %d, 新增 %d 场, 库内共 %d 场"
                    "（dataset_version=%s）",
                    processed, skipped, inserted, total, ds_ver)
        return {"processed_seasons": processed, "skipped_seasons": skipped,
                "matches_inserted": inserted, "total_matches": total,
                "dataset_version": ds_ver}
    finally:
        conn.close()
