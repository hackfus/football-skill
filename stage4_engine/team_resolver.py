"""
Team Resolver — name → team_id 解析（scoped，禁止 first-win，2026-08-16）

问题：旧 build_team_name_index 对同名球队静默取第一个插入的 team_id——
同一 normalized name 对应多个 team_id 时（真实存在：不同联赛/国家同名队），
A 队历史会套到 B 队身上。

规则：
  1. 单候选 → exact（唯一名称正常解析）
  2. 多候选 → 用已有上下文 scoped：
     a. competition 范围（training.matches_train 中该队出现过的联赛）
     b. country 范围（该队出现过的国家）
  3. scoped 后仍有多个候选 → ambiguous（返回 None，宁降级 unknown 不猜）
  4. 无候选 → unresolved（None）
  5. alias 映射（teams.names 一队多名）天然保留：多个名称 → 同一 team_id

数据字段以现有 schema 为准（teams.names / matches_train.competition_id /
matches_train.country），不修改任何表结构。
"""
import json
import logging
import os
import sqlite3
from typing import Optional

logger = logging.getLogger(__name__)

STATUS_EXACT = "exact"
STATUS_SCOPED = "scoped"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_UNRESOLVED = "unresolved"

# 进程内构建缓存（2026-08-16 性能优化）：profile 显示 _build 占
# Stage 4 全量 20%（2.1s/10.4s）——SQL 全表扫描 + 索引构建。
# 同一进程重复运行 pipeline 时按 DB 文件 mtime 复用，避免重复构建。
# 注意：训练 DB 更新（mtime 变化）后自动失效重建。
_resolver_cache: dict[tuple[str, float], "TeamResolver"] = {}


class TeamResolver:
    def __init__(self, tr_conn: sqlite3.Connection, _use_cache: bool = True):
        self.candidates: dict[str, list[str]] = {}
        self.team_comps: dict[str, set[str]] = {}
        self.team_countries: dict[str, set[str]] = {}
        self.comp_country: dict[str, str] = {}
        if _use_cache:
            try:
                # 缓存键 = DB 文件路径 + mtime（文件更新 → 自动失效重建；
                # 内存库/无法取路径 → 不缓存，直接构建）
                db_file = tr_conn.execute("PRAGMA database_list").fetchone()[2]
                if db_file and db_file != ":memory:":
                    key = (db_file, os.path.getmtime(db_file))
                else:
                    key = None
            except Exception:
                key = None
            if key is not None and key in _resolver_cache:
                cached = _resolver_cache[key]
                self.candidates = cached.candidates
                self.team_comps = cached.team_comps
                self.team_countries = cached.team_countries
                self.comp_country = cached.comp_country
                logger.debug("Team Resolver: 命中进程内缓存")
                return
            self._build(tr_conn)
            if key is not None:
                _resolver_cache[key] = self
        else:
            self._build(tr_conn)

    def _build(self, conn: sqlite3.Connection) -> None:
        # 1. 名称 → 候选 team_id 列表（同名单候选，绝不在构建期淘汰）
        rows = conn.execute("SELECT team_id, names FROM teams").fetchall()
        for r in rows:
            try:
                names = json.loads(r["names"])
            except (json.JSONDecodeError, TypeError):
                names = []
            for name in names:
                if not name:
                    continue
                cands = self.candidates.setdefault(name, [])
                if r["team_id"] not in cands:
                    cands.append(r["team_id"])
        # 2. 队伍 → 联赛 / 国家 范围（一次流式扫描 matches_train）
        #    country 与 competition_id 同场出现；competition 唯一确定国家
        seen_comp_country: dict[str, str] = {}
        for row in conn.execute(
                "SELECT home_team_id AS tid, competition_id AS cid, country AS c "
                "FROM matches_train "
                "UNION ALL "
                "SELECT away_team_id AS tid, competition_id AS cid, country AS c "
                "FROM matches_train"):
            tid, cid, c = row["tid"], row["cid"], (row["c"] or "").strip()
            if tid:
                self.team_comps.setdefault(tid, set()).add(cid)
            if tid and c:
                self.team_countries.setdefault(tid, set()).add(c)
            if cid and c and cid not in seen_comp_country:
                seen_comp_country[cid] = c
        self.comp_country = seen_comp_country
        logger.info("Team Resolver: %d 个名称, %d 个队伍范围",
                    len(self.candidates), len(self.team_comps))

    def competition_country(self, competition_id: Optional[str]) -> Optional[str]:
        return self.comp_country.get(competition_id) if competition_id else None

    def resolve(self, name: str, competition_id: Optional[str] = None,
                country: Optional[str] = None) -> tuple[Optional[str], str]:
        """返回 (team_id, status)。多候选且无法 scoped → (None, 'ambiguous')。"""
        name = (name or "").strip()
        if not name:
            return None, STATUS_UNRESOLVED
        cands = self.candidates.get(name)
        if not cands:
            return None, STATUS_UNRESOLVED
        if len(cands) == 1:
            return cands[0], STATUS_EXACT
        # 多候选 → competition 范围
        if competition_id:
            scoped = [t for t in cands if competition_id in self.team_comps.get(t, ())]
            if len(scoped) == 1:
                return scoped[0], STATUS_SCOPED
            if len(scoped) > 1:
                logger.warning("名称 %r 在联赛 %r 内仍有多个候选 %s → AMBIGUOUS",
                               name, competition_id, scoped)
                return None, STATUS_AMBIGUOUS
        # competition 无命中 → country 范围
        if country:
            scoped = [t for t in cands if country in self.team_countries.get(t, ())]
            if len(scoped) == 1:
                return scoped[0], STATUS_SCOPED
            if len(scoped) > 1:
                logger.warning("名称 %r 在国家 %r 内仍有多个候选 %s → AMBIGUOUS",
                               name, country, scoped)
                return None, STATUS_AMBIGUOUS
        logger.warning("名称 %r 多候选 %s 且无可用上下文 → AMBIGUOUS（不猜测）",
                       name, cands)
        return None, STATUS_AMBIGUOUS
