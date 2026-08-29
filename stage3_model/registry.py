"""
Model Registry — 持久数据库（data/model_registry.db）

- 只存模型元数据（模型本体在 models/*.json 文件），符合架构：
  "不要把训练后的模型本体全塞数据库，数据库最适合放 Model Registry / Metadata"
- champion 唯一：部分唯一索引保证同一时刻只有一个 champion
- get_status() 服务总控 skill 的检查清单：
    有没有 VALID 模型？trained_until 是什么时候？有没有新增结束比赛？
    Elo 是否需要增量更新？Poisson 是否到了 refit 时间？champion 是否通过 validation？
"""
import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    model_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    model_type      TEXT NOT NULL,               -- elo / poisson / mixed
    version         TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'draft',  -- draft/valid/champion/superseded
    trained_at      TEXT,
    trained_until   TEXT,
    params_json     TEXT,
    metrics_json    TEXT,
    model_path      TEXT,
    weight_elo      REAL,
    weight_poisson  REAL,
    elo_sha256      TEXT,                       -- 该模型对应的 Elo 产物文件 hash
    poisson_sha256  TEXT,                       -- 该模型对应的 Poisson 产物文件 hash
    dataset_version TEXT,                       -- 训练库数据指纹（历史修订检测）
    created_at      TEXT DEFAULT (datetime('now','localtime'))
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_champion
    ON models(status) WHERE status = 'champion';
"""

# 旧库升级：ALTER TABLE 补新列（CREATE TABLE IF NOT EXISTS 不会加列）
_EXTRA_COLUMNS = {
    "elo_sha256": "TEXT",
    "poisson_sha256": "TEXT",
    "dataset_version": "TEXT",
}

STATUS_DRAFT = "draft"
STATUS_VALID = "valid"
STATUS_CHAMPION = "champion"
STATUS_SUPERSEDED = "superseded"


def get_registry_conn(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    # 旧库补列（忽略已存在列）
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(models)")}
    for col, ctype in _EXTRA_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE models ADD COLUMN {col} {ctype}")
    conn.commit()
    return conn


def register_model(db_path: str | Path, model_type: str, version: str,
                   trained_at: Optional[str], trained_until: Optional[str],
                   params: Optional[dict] = None, metrics: Optional[dict] = None,
                   model_path: Optional[str] = None,
                   weight_elo: Optional[float] = None,
                   weight_poisson: Optional[float] = None,
                   status: str = STATUS_DRAFT,
                   elo_sha256: Optional[str] = None,
                   poisson_sha256: Optional[str] = None,
                   dataset_version: Optional[str] = None) -> int:
    """注册模型（默认 draft）。返回 model_id。

    elo_sha256 / poisson_sha256：该模型训练所基于的产物文件 hash——
    champion 绑定具体文件版本，线上链路启动时校验文件未被未验证训练覆盖。
    """
    conn = get_registry_conn(db_path)
    try:
        cur = conn.execute(
            """INSERT INTO models (model_type, version, status, trained_at, trained_until,
                                   params_json, metrics_json, model_path,
                                   weight_elo, weight_poisson,
                                   elo_sha256, poisson_sha256, dataset_version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (model_type, version, status, trained_at, trained_until,
             json.dumps(params or {}, ensure_ascii=False),
             json.dumps(metrics or {}, ensure_ascii=False),
             model_path, weight_elo, weight_poisson,
             elo_sha256, poisson_sha256, dataset_version),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_model(db_path: str | Path, model_id: int) -> Optional[dict]:
    conn = get_registry_conn(db_path)
    try:
        row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for key in ("params_json", "metrics_json"):
        try:
            d[key] = json.loads(d[key]) if d.get(key) else {}
        except (json.JSONDecodeError, TypeError):
            d[key] = {}
    return d


def list_models(db_path: str | Path) -> list[dict]:
    conn = get_registry_conn(db_path)
    try:
        rows = conn.execute("SELECT * FROM models ORDER BY model_id").fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_champion(db_path: str | Path) -> Optional[dict]:
    conn = get_registry_conn(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM models WHERE status = 'champion' ORDER BY model_id DESC LIMIT 1"
        ).fetchone()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()


def set_champion(db_path: str | Path, model_id: int) -> bool:
    """设某模型为 champion；旧 champion 自动降为 superseded。"""
    conn = get_registry_conn(db_path)
    try:
        row = conn.execute("SELECT model_id FROM models WHERE model_id = ?", (model_id,)).fetchone()
        if row is None:
            logger.warning("模型不存在: %d", model_id)
            return False
        conn.execute("UPDATE models SET status = 'superseded' WHERE status = 'champion'")
        conn.execute("UPDATE models SET status = 'champion' WHERE model_id = ?", (model_id,))
        conn.commit()
        logger.info("champion 已切换至 model_id=%d", model_id)
        return True
    finally:
        conn.close()


def set_status(db_path: str | Path, model_id: int, status: str) -> None:
    conn = get_registry_conn(db_path)
    try:
        conn.execute("UPDATE models SET status = ? WHERE model_id = ?", (status, model_id))
        conn.commit()
    finally:
        conn.close()


def get_data_status(cfg: dict) -> dict:
    """training.db 的数据状态（供判断"有没有新增结束比赛"）。"""
    db_path = cfg["training_db_path"]
    if not Path(db_path).exists():
        return {"training_db_exists": False, "total_matches": 0, "last_match_time": None,
                "dataset_refreshed_at": None}
    conn = sqlite3.connect(str(db_path))
    try:
        total = conn.execute("SELECT COUNT(*) FROM matches_train").fetchone()[0]
        row = conn.execute("SELECT MAX(time) FROM matches_train").fetchone()
        # dataset 刷新时间：训练库文件最后写入时间（prep 构建/增量时间）
        refreshed_at = None
        try:
            refreshed_at = datetime.fromtimestamp(
                Path(db_path).stat().st_mtime).astimezone().isoformat(timespec="seconds")
        except OSError:
            pass
        return {"training_db_exists": True, "total_matches": int(total),
                "last_match_time": row[0] if row else None,
                "dataset_refreshed_at": refreshed_at}
    finally:
        conn.close()




def get_freshness(cfg: dict) -> dict:
    """Freshness 三层分离（2026-08-15）：model vs dataset vs 现实时间。

    只比较 trained_until == db_max 无法证明训练库本身已同步到现实——
    训练库可能连续多天没有新数据入库（爬虫/离线链路中断），此时模型
    "追上 dataset"但 dataset 已过期。这里把两个概念分开：
      A. model_vs_dataset_status：模型是否追上训练库最新完赛（synced/behind）
      B. dataset_freshness_status：训练库最新完赛距今天是否超过
         dataset_max_age_days（fresh/stale）——stale 说明数据入口未同步，
         即使模型 synced 也不应宣布整体 freshness 正常
    """
    champion = get_champion(cfg["registry_db_path"])
    data = get_data_status(cfg)
    now = datetime.now().astimezone()

    trained_until = _normalize_trained_until(
        champion.get("trained_until")) if champion else None
    latest = data.get("last_match_time")

    # A. model vs dataset
    if not champion:
        model_vs_dataset = "no_model"
    elif not latest or not trained_until:
        model_vs_dataset = "unknown"
    else:
        model_vs_dataset = "synced" if trained_until >= latest else "behind"

    # B. dataset vs 现实时间（阈值配置化，默认 3 天——离线链路每日节奏）
    max_age = timedelta(days=int(cfg.get("dataset_max_age_days", 3)))
    if not data.get("training_db_exists"):
        dataset_status = "missing"
    elif not latest:
        dataset_status = "no_data"
    else:
        try:
            latest_dt = datetime.strptime(latest, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            try:
                latest_dt = datetime.strptime(latest, "%Y-%m-%d %H:%M")
            except ValueError:
                latest_dt = None
        if latest_dt is None:
            dataset_status = "unknown"
        else:
            # 训练库时间为历史赛程（站点口径无时区）；naive 对比，
            # 阈值天级粒度对 OS 时区差异不敏感
            age = now.replace(tzinfo=None) - latest_dt
            dataset_status = "fresh" if age <= max_age else "stale"

    # 2026-08-17：显式区分"本地训练库是否含新结果"与"外部数据源新鲜度"。
    # 训练库/注册表不含外部 source 刷新时间戳 → 无法确认外部新鲜度 →
    # source_data_freshness 恒 UNKNOWN，绝不写成 fresh。
    return {
        "model_trained_until": trained_until,
        "dataset_latest_finished": latest,
        "dataset_refreshed_at": data.get("dataset_refreshed_at"),
        "model_vs_dataset_status": model_vs_dataset,
        "dataset_freshness_status": dataset_status,
        "local_training_db_has_new_results": bool(
            latest and trained_until and latest > trained_until),
        "source_data_freshness": "UNKNOWN",
        "source_data_freshness_note": ("无外部 source 刷新时间戳可确认——"
                                       "不得据本地库状态推导外部数据源新鲜度"),
        "dataset_max_age_days": int(cfg.get("dataset_max_age_days", 3)),
    }


def _normalize_trained_until(value: Optional[str]) -> Optional[str]:
    """把 trained_until 统一为训练库时间口径 'YYYY-MM-DD HH:MM'。
    早期版本存过 ISO 格式（'2026-08-11T00:56:45+08:00'），与 matches_train.time
    的字符串比较恒错位，这里做兼容归一（'T' 替换为空格）。"""
    if not value:
        return None
    if "T" in value:
        return value[:10] + " " + value[11:16]  # ISO → 'YYYY-MM-DD HH:MM'
    return value[:16]


def get_status(cfg: dict) -> dict:
    """
    总控 skill 状态检查（架构.md 六问的落点）。

    返回：
      has_valid_model       有无 VALID/champion 模型
      champion              当前 champion 元数据（含 trained_until / validation）
      data                  训练库状态（total/last_match_time）
      new_results_since_training  新增完赛场次（last_match_time > champion.trained_until）
      elo_needs_update      Elo 是否需要增量更新（有新增数据）
      poisson_refit_due     Poisson 是否到 3 个月 refit 周期
    """
    champion = get_champion(cfg["registry_db_path"])
    data = get_data_status(cfg)
    now = datetime.now().astimezone()

    new_results = 0
    if champion and data.get("last_match_time"):
        trained_until = _normalize_trained_until(champion.get("trained_until"))
        if trained_until and data["last_match_time"] > trained_until:
            conn = sqlite3.connect(str(cfg["training_db_path"]))
            try:
                new_results = conn.execute(
                    "SELECT COUNT(*) FROM matches_train WHERE time > ?",
                    (trained_until,),
                ).fetchone()[0]
            finally:
                conn.close()

    refit_due = False
    if champion and champion.get("trained_at"):
        try:
            trained_dt = datetime.fromisoformat(champion["trained_at"])
            refit_due = now - trained_dt > timedelta(days=int(cfg["refit_interval_days"]))
        except (ValueError, TypeError):
            refit_due = False

    return {
        "has_valid_model": champion is not None,
        "champion": champion,
        "data": data,
        "new_results_since_training": int(new_results),
        "elo_needs_update": bool(new_results) and (champion is not None),
        "poisson_refit_due": bool(refit_due),
        "refit_interval_days": int(cfg["refit_interval_days"]),
        "freshness": get_freshness(cfg),
        "checked_at": now.isoformat(timespec="seconds"),
    }
