"""
历史数据库索引 — 扫描 历史数据库/{leagues,cups}/… 建立 sclass_id → 覆盖统计 的映射

目录结构（爬虫阶段产出）：
    历史数据库/
      ├── leagues/国家/联赛ID_联赛名/赛季/metadata.json
      └── cups/国家/杯赛ID_杯赛名/赛季/metadata.json

索引条目按联赛 ID（目录名前缀数字，与 matches.sclass_id 对应）聚合：
    赛季数、完赛总数、最新赛季的赛果覆盖率 / trainable 标记。
"""
import json
import re
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# 联赛目录名：如 "1016_英女北"
_LEAGUE_DIR_RE = re.compile(r"^(\d+)_(.+)$")
# 赛季目录名：如 "2020-2021"
_SEASON_DIR_RE = re.compile(r"^\d{4}-\d{4}$")


def _read_metadata(season_dir: Path) -> Optional[dict]:
    meta_path = season_dir / "metadata.json"
    try:
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        logger.warning("metadata.json 读取失败: %s", meta_path)
        return None


def _scan_league_dir(league_dir: Path, country: str, route: str) -> Optional[dict]:
    """扫描单个联赛目录（如 1016_英女北），聚合各赛季统计。"""
    m = _LEAGUE_DIR_RE.match(league_dir.name)
    if not m:
        logger.warning("联赛目录名格式不符，跳过: %s", league_dir)
        return None
    league_id, name = m.group(1), m.group(2)

    seasons: list[str] = []
    per_season: list[dict] = []
    for season_dir in sorted(league_dir.iterdir()):
        if not season_dir.is_dir() or not _SEASON_DIR_RE.match(season_dir.name):
            continue
        meta = _read_metadata(season_dir)
        if meta is None:
            continue
        seasons.append(season_dir.name)
        per_season.append({
            "season": season_dir.name,
            "match_count": meta.get("match_count", 0),
            "finished_match_count": meta.get("finished_match_count", 0),
            "score_coverage_ratio": meta.get("score_coverage_ratio", None),
            "trainable": bool(meta.get("trainable", False)),
            "coverage_status": meta.get("coverage_status", None),
        })

    if not seasons:
        logger.warning("联赛无有效赛季数据，跳过: %s", league_dir)
        return None

    # 最新赛季（目录名 YYYY-YYYY 字符串排序即时间序）
    latest = per_season[-1]
    return {
        "league_id": league_id,
        "name": name,
        "country": country,
        "route": route,
        "season_count": len(seasons),
        "seasons": seasons,
        "finished_total": sum(s["finished_match_count"] for s in per_season),
        "match_total": sum(s["match_count"] for s in per_season),
        "latest_season": latest["season"],
        "latest_score_coverage_ratio": latest["score_coverage_ratio"],
        "latest_trainable": latest["trainable"],
        "latest_coverage_status": latest["coverage_status"],
    }


def build_history_index(history_root: Path) -> dict:
    """
    扫描历史数据库根目录，返回 {league_id: 索引条目}。

    history_root 不存在或为空时返回 {}（调用方应妥善处理"无历史数据"）。
    """
    index: dict[str, dict] = {}
    if not history_root.exists():
        logger.warning("历史数据库目录不存在: %s", history_root)
        return index

    for route in ("leagues", "cups"):
        route_dir = history_root / route
        if not route_dir.is_dir():
            continue
        for country_dir in sorted(route_dir.iterdir()):
            if not country_dir.is_dir():
                continue
            for league_dir in sorted(country_dir.iterdir()):
                if not league_dir.is_dir():
                    continue
                entry = _scan_league_dir(league_dir, country_dir.name, route)
                if entry is not None:
                    index[entry["league_id"]] = entry
    logger.info("历史数据库索引构建完成: %d 个联赛/杯赛", len(index))
    return index


def load_history_index(index_path: str | Path | None) -> Optional[dict]:
    """从缓存 JSON 加载索引；路径无效时返回 None。"""
    if not index_path:
        return None
    path = Path(index_path)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def save_history_index(index: dict, out_path: str | Path) -> None:
    """保存索引缓存到 JSON 文件。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
