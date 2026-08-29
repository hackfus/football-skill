"""
足球分析工具 - 数据存储层 (v3)
使用 SQLite 存储所有抓取的比赛数据

关键设计：
- 分析数据使用字段级 UPSERT（子页面失败不会覆盖旧字段）
- 欧赔/亚盘/大小球使用事务 + 完整性验证
- 所有数据库路径来自统一配置 core.config
"""
import sqlite3
import json
import logging
import re
import hashlib
import zlib
from datetime import datetime, timedelta
from typing import List, Optional
from .config import DB_PATH
from .match_list import MatchInfo, STATE_NAMES, ACTIVE_STATE_NAMES
from .odds_detail import Odds1x2Data
from .analysis import AnalysisData
from .odds_asian_overdown import (
    ChangeData, parse_asian_handicap, parse_overdown_line,
    build_event_time, calc_minutes_to_kickoff,
    CurrentOddsData, CompanyCurrentOdds, normalize_company_name,
)

logger = logging.getLogger(__name__)

# 旧宽表迁移用的完整公司列；新长表保存不再使用公司白名单。
_LEGACY_COMPANY_KEYS = ['澳*', 'Crow*', '36*', '易胜*', '伟*', '明*', '10*', '12*', '利*', '盈*', '18*']

# 旧宽表各公司的字段后缀
_OLD_ASIAN_SUFFIXES = ['_盘口', '_主水', '_客水']
_OLD_OD_SUFFIXES = ['_盘口', '_大球', '_小球']

# 欧赔完整性阈值：新解析公司数量低于旧记录数量的此比例时拒绝覆盖
_ODDS_VALIDATION_MIN_RATIO = 0.3


class InvalidResponseError(Exception):
    """无效响应错误"""
    pass


class DataValidationError(Exception):
    """数据完整性验证失败"""
    pass


class DatabaseSaveError(Exception):
    """数据库保存失败"""
    pass


def get_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    # 旧库迁移：is_neutral 列（在线源无中立场标记 → 默认 0，保持现有语义）
    try:
        cursor = conn.cursor()
        _ensure_column(cursor, "matches", "is_neutral", "INTEGER DEFAULT 0")
        conn.commit()
    except sqlite3.Error:
        pass
    return conn


def _ensure_column(cursor: sqlite3.Cursor, table: str, column: str, definition: str) -> None:
    columns = {r['name'] for r in cursor.execute(f'PRAGMA table_info({table})').fetchall()}
    if column not in columns:
        cursor.execute(f'ALTER TABLE {table} ADD COLUMN {column} {definition}')


def _dedupe_table(cursor: sqlite3.Cursor, table: str, group_expr: str) -> int:
    """按业务键保留最早一条，返回删除的重复记录数。"""
    before = cursor.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
    cursor.execute(f'''
        DELETE FROM {table}
        WHERE id NOT IN (
            SELECT MIN(id) FROM {table} GROUP BY {group_expr}
        )
    ''')
    after = cursor.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
    return before - after


def _normalize_existing_current_companies(cursor: sqlite3.Cursor, table: str) -> int:
    """迁移旧数据：拆分公司原名/封盘状态，并合并规范名冲突。"""
    rows = cursor.execute(
        f'SELECT id, match_id, company_name, company_name_raw FROM {table} ORDER BY id'
    ).fetchall()
    grouped: dict[tuple[str, str], list[tuple[int, str, int]]] = {}
    for row in rows:
        source_name = row['company_name_raw'] or row['company_name'] or ''
        normalized, raw, is_closed = normalize_company_name(source_name)
        grouped.setdefault((row['match_id'], normalized), []).append((row['id'], raw, is_closed))

    changed = 0
    for (match_id, normalized), items in grouped.items():
        # 保留最后抓到的一条，避免同一公司“封/未封”形成两个身份。
        keep_id, raw, is_closed = items[-1]
        for old_id, _, _ in items[:-1]:
            cursor.execute(f'DELETE FROM {table} WHERE id = ?', (old_id,))
            changed += 1
        cursor.execute(
            f'''UPDATE {table}
                SET company_name = ?, company_name_raw = ?, is_closed = ?
                WHERE id = ?''',
            (normalized, raw, is_closed, keep_id),
        )
    return changed


def _is_old_wide_table(cursor, table_name: str) -> bool:
    """检查是否是旧宽表（有 澳*_盘口 列，且没有新表 company_name 列）"""
    try:
        cursor.execute(f'SELECT "澳*_盘口" FROM {table_name} LIMIT 1')
    except sqlite3.OperationalError:
        return False
    # 双重确认：若已有新表 company_name 列，说明已是长表，不迁移
    try:
        cursor.execute(f'SELECT company_name FROM {table_name} LIMIT 1')
        return False  # 已有新表结构列，跳过迁移
    except sqlite3.OperationalError:
        return True   # 只有旧宽表结构


def _migrate_old_wide_table(cursor, table_name: str, new_create_sql: str,
                            is_asian: bool):
    """
    将旧宽表迁移为新长表。
    旧表: each row = one time point, companies as columns
    新表: each row = one company + one time point
    """
    print(f"  迁移 {table_name} 旧宽表 → 新长表 ...")

    rows = cursor.execute(f'SELECT * FROM {table_name}').fetchall()
    if not rows:
        print(f"  {table_name} 无旧数据，直接重建")
        cursor.execute(f'DROP TABLE IF EXISTS {table_name}')
        cursor.execute(new_create_sql)
        return

    temp_name = f'{table_name}_new'
    cursor.execute(f'DROP TABLE IF EXISTS {temp_name}')
    cursor.execute(new_create_sql.replace(table_name, temp_name))

    inserted = 0
    for row in rows:
        d = dict(row)
        match_id = d.get('match_id', '')
        change_time_raw = d.get('change_time', '') or d.get('change_time_raw', '')
        score_raw = d.get('score', '') or d.get('score_raw', '')
        is_pre = 0 if (score_raw and '-' in score_raw) else 1

        for comp in _LEGACY_COMPANY_KEYS:
            if is_asian:
                h_text = d.get(f'{comp}_盘口', '') or ''
                h_val = parse_asian_handicap(h_text) if h_text else None
                home_w = d.get(f'{comp}_主水')
                away_w = d.get(f'{comp}_客水')
            else:
                h_text = d.get(f'{comp}_盘口', '') or ''
                h_val = parse_overdown_line(h_text) if h_text else None
                home_w = d.get(f'{comp}_大球')
                away_w = d.get(f'{comp}_小球')

            if not h_text and home_w is None and away_w is None:
                continue

            cursor.execute(f'''
                INSERT INTO {temp_name}
                    (match_id, company_name, change_time_raw, score_raw, is_pre_match,
                     {"handicap_text, handicap_value, home_water, away_water"
                      if is_asian else
                      "total_line_text, total_line_value, over_water, under_water"})
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                match_id, comp, change_time_raw, score_raw, is_pre,
                h_text or None, h_val, home_w, away_w
            ))
            inserted += 1
    print(f"  迁移完成: {inserted} 条长表记录")

    cursor.execute(f'DROP TABLE IF EXISTS {table_name}')
    cursor.execute(f'ALTER TABLE {temp_name} RENAME TO {table_name}')


def init_db():
    """初始化数据库表。自动从旧宽表迁移到新长表。"""
    conn = get_db()
    cursor = conn.cursor()

    # ── 检查旧 schema 迁移 ──
    old_schema = False
    try:
        cursor.execute("SELECT handicap FROM matches LIMIT 1")
        old_schema = True
    except sqlite3.OperationalError:
        pass
    if old_schema:
        print("检测到 v1 旧数据库，正在迁移到 v2 ...")
        for t in ['odds_1x2', 'odds_1x2_change', 'odds_overdown', 'odds_asian',
                   'odds_asian_change', 'odds_overdown_change',
                   'analysis', 'matches', 'fetch_log']:
            cursor.execute(f"DROP TABLE IF EXISTS {t}")
        conn.commit()

    # ── v2→v3: sb_standings ──
    try:
        cursor.execute("SELECT sb_standings FROM analysis LIMIT 1")
    except sqlite3.OperationalError:
        try:
            cursor.execute("ALTER TABLE analysis ADD COLUMN sb_standings TEXT")
            conn.commit()
        except sqlite3.OperationalError:
            pass

    # ── v3→v4: home_team_id ──
    try:
        cursor.execute("SELECT home_team_id FROM analysis LIMIT 1")
    except sqlite3.OperationalError:
        try:
            for col in ['home_team_id', 'away_team_id']:
                cursor.execute(f"ALTER TABLE analysis ADD COLUMN {col} TEXT")
            conn.commit()
        except sqlite3.OperationalError:
            pass

    # ── v4→v5: h2h_data ──
    for col in ['h2h_data', 'home_recent2', 'away_recent2']:
        try:
            cursor.execute(f"SELECT {col} FROM analysis LIMIT 1")
        except sqlite3.OperationalError:
            try:
                cursor.execute(f"ALTER TABLE analysis ADD COLUMN {col} TEXT")
                conn.commit()
            except sqlite3.OperationalError:
                pass

    # ════════════════════════════════════════════════════
    # 亚盘变化快照 — 新长表
    # ════════════════════════════════════════════════════
    _ASIAN_CHANGE_SQL = '''
    CREATE TABLE IF NOT EXISTS odds_asian_change (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id            TEXT NOT NULL,
        company_name        TEXT NOT NULL,
        change_time_raw     TEXT,
        event_time          TEXT,
        minutes_to_kickoff  INTEGER,
        score_raw           TEXT,
        is_pre_match        INTEGER DEFAULT 1,
        handicap_text       TEXT,
        handicap_value      REAL,
        home_water          REAL,
        away_water          REAL,
        created_at          TEXT DEFAULT (datetime('now','localtime')),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    '''

    if _is_old_wide_table(cursor, 'odds_asian_change'):
        _migrate_old_wide_table(cursor, 'odds_asian_change',
                                _ASIAN_CHANGE_SQL, is_asian=True)
    else:
        cursor.execute(_ASIAN_CHANGE_SQL)

    # ════════════════════════════════════════════════════
    # 大小球变化快照 — 新长表
    # ════════════════════════════════════════════════════
    _OD_CHANGE_SQL = '''
    CREATE TABLE IF NOT EXISTS odds_overdown_change (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id            TEXT NOT NULL,
        company_name        TEXT NOT NULL,
        change_time_raw     TEXT,
        event_time          TEXT,
        minutes_to_kickoff  INTEGER,
        score_raw           TEXT,
        is_pre_match        INTEGER DEFAULT 1,
        total_line_text     TEXT,
        total_line_value    REAL,
        over_water          REAL,
        under_water         REAL,
        created_at          TEXT DEFAULT (datetime('now','localtime')),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    '''

    if _is_old_wide_table(cursor, 'odds_overdown_change'):
        _migrate_old_wide_table(cursor, 'odds_overdown_change',
                                _OD_CHANGE_SQL, is_asian=False)
    else:
        cursor.execute(_OD_CHANGE_SQL)

    # ── 其余表 ──
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS matches (
        match_id        TEXT PRIMARY KEY,
        league_name     TEXT,
        home_team       TEXT,
        away_team       TEXT,
        match_time_str  TEXT,
        match_date      TEXT,
        match_year      INTEGER,
        match_state     TEXT,
        home_score      INTEGER DEFAULT 0,
        away_score      INTEGER DEFAULT 0,
        ht_home_score   INTEGER DEFAULT 0,
        ht_away_score   INTEGER DEFAULT 0,
        home_red        INTEGER DEFAULT 0,
        away_red        INTEGER DEFAULT 0,
        sclass_id       TEXT,
        lottery_id      TEXT,
        is_neutral      INTEGER DEFAULT 0,
        raw_data        TEXT,
        created_at      TEXT DEFAULT (datetime('now','localtime')),
        updated_at      TEXT DEFAULT (datetime('now','localtime'))
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS odds_1x2 (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id        TEXT NOT NULL,
        league_name     TEXT,
        home_team       TEXT,
        away_team       TEXT,
        company_id      TEXT,
        company_name    TEXT,
        init_home_win   REAL,
        init_draw       REAL,
        init_away_win   REAL,
        live_home_win   REAL,
        live_draw       REAL,
        live_away_win   REAL,
        home_prob       REAL,
        draw_prob       REAL,
        away_prob       REAL,
        return_rate     REAL,
        kelly_home      REAL,
        kelly_draw      REAL,
        kelly_away      REAL,
        created_at      TEXT DEFAULT (datetime('now','localtime')),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    ''')

    # 欧赔变化快照 — 每行 = 一家公司 + 一个时间点
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS odds_1x2_change (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id            TEXT NOT NULL,
        company_id          TEXT,
        company_name        TEXT NOT NULL,
        change_time_raw     TEXT,
        event_time          TEXT,
        minutes_to_kickoff  INTEGER,
        is_pre_match        INTEGER DEFAULT 1,
        source_kickoff_time TEXT,
        source_minutes_to_kickoff INTEGER,
        source_is_pre_match INTEGER,
        home_win            REAL,
        draw                REAL,
        away_win            REAL,
        home_prob           REAL,
        draw_prob           REAL,
        away_prob           REAL,
        return_rate         REAL,
        source_year         INTEGER,
        raw_data            TEXT,
        created_at          TEXT DEFAULT (datetime('now','localtime')),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS analysis (
        match_id            TEXT PRIMARY KEY,
        home_team           TEXT,
        away_team           TEXT,
        league_name         TEXT,
        match_time          TEXT,
        venue               TEXT,
        weather             TEXT,
        temperature         TEXT,
        media_prediction    TEXT,
        home_standings      TEXT,
        away_standings      TEXT,
        home_future         TEXT,
        away_future         TEXT,
        home_season_stats   TEXT,
        away_season_stats   TEXT,
        home_comparison     TEXT,
        away_comparison     TEXT,
        h2h_data            TEXT,
        home_recent2        TEXT,
        away_recent2        TEXT,
        home_team_id        TEXT,
        away_team_id        TEXT,
        created_at          TEXT DEFAULT (datetime('now','localtime')),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS fetch_log (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id    TEXT,
        data_type   TEXT,
        status      TEXT,
        message     TEXT,
        created_at  TEXT DEFAULT (datetime('now','localtime'))
    )
    ''')

    # 保存每场、每类数据最后一次成功解析的原始响应（zlib 压缩）。
    # 这使数据库可以离线复核“解析结果是否与原网站响应一致”，而不依赖网页仍在线。
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_fetch_log_type_status ON fetch_log(data_type, status)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_fetch_log_match_type ON fetch_log(match_id, data_type)')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS source_payloads (
        match_id          TEXT NOT NULL,
        data_type         TEXT NOT NULL,
        source_url        TEXT,
        content_sha256    TEXT NOT NULL,
        content_length    INTEGER NOT NULL,
        compressed_data   BLOB NOT NULL,
        captured_at       TEXT DEFAULT (datetime('now','localtime')),
        PRIMARY KEY (match_id, data_type),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    ''')

    # ── 索引 ──
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_state ON matches(match_state)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_league ON matches(league_name)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_odds_1x2_match ON odds_1x2(match_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_odds_1x2_change_match ON odds_1x2_change(match_id)')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_odds_1x2_change_company_time
        ON odds_1x2_change(match_id, company_name, event_time)
    ''')

    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_asian_change_match
        ON odds_asian_change(match_id)
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_asian_change_company
        ON odds_asian_change(match_id, company_name)
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_asian_change_time
        ON odds_asian_change(match_id, company_name, event_time)
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_overdown_change_match
        ON odds_overdown_change(match_id)
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_overdown_change_company
        ON odds_overdown_change(match_id, company_name)
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_overdown_change_time
        ON odds_overdown_change(match_id, company_name, event_time)
    ''')

    # ════════════════════════════════════════════════════
    # 亚盘即时盘口（初盘 + 即时盘）— 每场比赛每家公司一行
    # ════════════════════════════════════════════════════
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS odds_asian_current (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id            TEXT NOT NULL,
        company_name        TEXT NOT NULL,
        company_name_raw    TEXT,
        company_id          TEXT,
        is_closed           INTEGER DEFAULT 0,
        init_home_water     REAL,
        init_handicap_text  TEXT,
        init_handicap_value REAL,
        init_away_water     REAL,
        init_change_time    TEXT,
        live_home_water     REAL,
        live_handicap_text  TEXT,
        live_handicap_value REAL,
        live_away_water     REAL,
        created_at          TEXT DEFAULT (datetime('now','localtime')),
        UNIQUE(match_id, company_name),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_asian_current_match
        ON odds_asian_current(match_id)
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_asian_current_company
        ON odds_asian_current(match_id, company_name)
    ''')

    # ════════════════════════════════════════════════════
    # 大小球即时盘口（初盘 + 即时盘）— 每场比赛每家公司一行
    # ════════════════════════════════════════════════════
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS odds_overdown_current (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id            TEXT NOT NULL,
        company_name        TEXT NOT NULL,
        company_name_raw    TEXT,
        company_id          TEXT,
        is_closed           INTEGER DEFAULT 0,
        init_over_water     REAL,
        init_total_line_text TEXT,
        init_total_line_value REAL,
        init_under_water    REAL,
        init_change_time    TEXT,
        live_over_water     REAL,
        live_total_line_text TEXT,
        live_total_line_value REAL,
        live_under_water    REAL,
        created_at          TEXT DEFAULT (datetime('now','localtime')),
        UNIQUE(match_id, company_name),
        FOREIGN KEY (match_id) REFERENCES matches(match_id)
    )
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_overdown_current_match
        ON odds_overdown_current(match_id)
    ''')
    cursor.execute('''
        CREATE INDEX IF NOT EXISTS idx_overdown_current_company
        ON odds_overdown_current(match_id, company_name)
    ''')

    # ── 增量迁移与数据约束 ──
    _ensure_column(cursor, 'matches', 'match_year', 'INTEGER')
    _ensure_column(cursor, 'odds_1x2', 'company_id', 'TEXT')
    _ensure_column(cursor, 'odds_1x2_change', 'source_kickoff_time', 'TEXT')
    _ensure_column(cursor, 'odds_1x2_change', 'source_minutes_to_kickoff', 'INTEGER')
    _ensure_column(cursor, 'odds_1x2_change', 'source_is_pre_match', 'INTEGER')

    # 旧库没有 match_year；从原始 bfdata 字段 12 回填，避免快照跨年推断依赖运行当天。
    for row in cursor.execute('''
        SELECT match_id, raw_data FROM matches
        WHERE match_year IS NULL AND raw_data IS NOT NULL AND raw_data <> ''
    ''').fetchall():
        fields = (row['raw_data'] or '').split('^')
        explicit_year = fields[43].strip() if len(fields) > 43 else ''
        source_time = fields[12] if len(fields) > 12 else ''
        m = re.fullmatch(r'20\d{2}', explicit_year) or re.search(r'(?<!\d)(20\d{2})(?!\d)', source_time)
        if m:
            cursor.execute(
                'UPDATE matches SET match_year = ? WHERE match_id = ?',
                (int(m.group(0)), row['match_id']),
            )

    for table in ('odds_asian_current', 'odds_overdown_current'):
        _ensure_column(cursor, table, 'company_name_raw', 'TEXT')
        _ensure_column(cursor, table, 'company_id', 'TEXT')
        _ensure_column(cursor, table, 'is_closed', 'INTEGER DEFAULT 0')
        _normalize_existing_current_companies(cursor, table)

    # 欧赔当前表旧版本没有 company_id。gameDetail 的同场“公司名→公司ID”映射
    # 在现有数据中是一对一的，可安全回填；无法唯一映射时保持 NULL。
    cursor.execute('''
        UPDATE odds_1x2
        SET company_id = (
            SELECT MIN(c.company_id)
            FROM odds_1x2_change c
            WHERE c.match_id = odds_1x2.match_id
              AND c.company_name = odds_1x2.company_name
            GROUP BY c.match_id, c.company_name
            HAVING COUNT(DISTINCT c.company_id) = 1
        )
        WHERE company_id IS NULL OR company_id = ''
    ''')

    # 旧欧赔快照的 minutes_to_kickoff 基于 1x2 JS 的 MatchTime，可能与比赛列表
    # 的最新开赛时间不同。先保存源端口径，再把通用字段统一为 matches 表口径。
    for row in cursor.execute('''
        SELECT c.id, c.event_time, c.minutes_to_kickoff, c.is_pre_match,
               c.source_kickoff_time, c.source_minutes_to_kickoff,
               m.match_date, m.match_time_str, m.match_year
        FROM odds_1x2_change c
        JOIN matches m ON m.match_id = c.match_id
        WHERE c.event_time IS NOT NULL AND c.event_time <> ''
          AND (
              c.source_kickoff_time IS NULL
              OR c.source_minutes_to_kickoff IS NULL
              OR c.source_is_pre_match IS NULL
          )
    ''').fetchall():
        source_minutes = (
            row['source_minutes_to_kickoff']
            if row['source_minutes_to_kickoff'] is not None
            else row['minutes_to_kickoff']
        )
        source_kickoff = row['source_kickoff_time']
        if not source_kickoff and source_minutes is not None:
            try:
                event_dt = datetime.strptime(row['event_time'], '%Y-%m-%d %H:%M:%S')
                source_kickoff = (
                    event_dt + timedelta(minutes=int(source_minutes))
                ).strftime('%Y-%m-%d %H:%M:%S')
            except (TypeError, ValueError):
                source_kickoff = None

        kickoff = (
            f"{row['match_date']} {row['match_time_str']}"
            if row['match_date'] and row['match_time_str'] else ''
        )
        canonical_minutes = _minutes_from_event_time(
            row['event_time'], kickoff, row['match_year']
        )
        canonical_pre = (
            1 if canonical_minutes is not None and canonical_minutes >= 0 else 0
        ) if canonical_minutes is not None else row['is_pre_match']

        cursor.execute('''
            UPDATE odds_1x2_change
            SET source_kickoff_time = ?,
                source_minutes_to_kickoff = ?,
                source_is_pre_match = COALESCE(source_is_pre_match, ?),
                minutes_to_kickoff = ?,
                is_pre_match = ?
            WHERE id = ?
        ''', (
            source_kickoff, source_minutes, row['is_pre_match'],
            canonical_minutes, canonical_pre, row['id'],
        ))

    # 修正已存在数据库中的高大小球盘口数值。
    for row in cursor.execute('''
        SELECT id, total_line_text FROM odds_overdown_change
        WHERE total_line_text IS NOT NULL AND total_line_value IS NULL
    ''').fetchall():
        parsed = parse_overdown_line(row['total_line_text'])
        if parsed is not None:
            cursor.execute(
                'UPDATE odds_overdown_change SET total_line_value = ? WHERE id = ?',
                (parsed, row['id']),
            )

    duplicate_counts = {
        'odds_1x2': _dedupe_table(
            cursor, 'odds_1x2',
            "match_id, COALESCE(company_id, ''), COALESCE(company_name, '')"
        ),
        'odds_1x2_change': _dedupe_table(
            cursor, 'odds_1x2_change',
            "match_id, COALESCE(company_id, ''), company_name, "
            "COALESCE(change_time_raw, ''), COALESCE(home_win, -1), "
            "COALESCE(draw, -1), COALESCE(away_win, -1)"
        ),
        'odds_asian_change': _dedupe_table(
            cursor, 'odds_asian_change',
            "match_id, company_name, COALESCE(change_time_raw, ''), "
            "COALESCE(score_raw, ''), COALESCE(handicap_text, ''), "
            "COALESCE(home_water, -999), COALESCE(away_water, -999)"
        ),
        'odds_overdown_change': _dedupe_table(
            cursor, 'odds_overdown_change',
            "match_id, company_name, COALESCE(change_time_raw, ''), "
            "COALESCE(score_raw, ''), COALESCE(total_line_text, ''), "
            "COALESCE(over_water, -999), COALESCE(under_water, -999)"
        ),
    }
    removed = sum(duplicate_counts.values())
    if removed:
        logger.info('数据库迁移去除重复赔率快照 %d 条: %s', removed, duplicate_counts)

    cursor.execute('DROP INDEX IF EXISTS uq_odds_1x2_company')
    cursor.execute('''
        CREATE UNIQUE INDEX IF NOT EXISTS uq_odds_1x2_company_identity
        ON odds_1x2(
            match_id, COALESCE(company_id, ''), COALESCE(company_name, '')
        )
    ''')
    cursor.execute('''
        CREATE UNIQUE INDEX IF NOT EXISTS uq_odds_1x2_change_snapshot
        ON odds_1x2_change(
            match_id, COALESCE(company_id, ''), company_name,
            COALESCE(change_time_raw, ''), COALESCE(home_win, -1),
            COALESCE(draw, -1), COALESCE(away_win, -1)
        )
    ''')
    cursor.execute('''
        CREATE UNIQUE INDEX IF NOT EXISTS uq_asian_change_snapshot
        ON odds_asian_change(
            match_id, company_name, COALESCE(change_time_raw, ''),
            COALESCE(score_raw, ''), COALESCE(handicap_text, ''),
            COALESCE(home_water, -999), COALESCE(away_water, -999)
        )
    ''')
    cursor.execute('''
        CREATE UNIQUE INDEX IF NOT EXISTS uq_overdown_change_snapshot
        ON odds_overdown_change(
            match_id, company_name, COALESCE(change_time_raw, ''),
            COALESCE(score_raw, ''), COALESCE(total_line_text, ''),
            COALESCE(over_water, -999), COALESCE(under_water, -999)
        )
    ''')

    conn.commit()
    conn.close()


# ═══════════════════════════════════════════════════════════════
# 保存操作
# ═══════════════════════════════════════════════════════════════

def save_matches(matches: List[MatchInfo]) -> int:
    conn = get_db()
    cursor = conn.cursor()
    saved = 0
    for match in matches:
        try:
            old_schedule = cursor.execute(
                'SELECT match_date, match_time_str, match_year FROM matches WHERE match_id=?',
                (match.match_id,),
            ).fetchone()
            cursor.execute('''
            INSERT INTO matches (
                match_id, league_name, home_team, away_team,
                match_time_str, match_date, match_year, match_state,
                home_score, away_score, ht_home_score, ht_away_score,
                home_red, away_red, sclass_id, lottery_id, is_neutral,
                raw_data, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now','localtime'))
            ON CONFLICT(match_id) DO UPDATE SET
                league_name = excluded.league_name,
                home_team = excluded.home_team,
                away_team = excluded.away_team,
                match_time_str = excluded.match_time_str,
                match_date = excluded.match_date,
                match_year = COALESCE(excluded.match_year, matches.match_year),
                match_state = excluded.match_state,
                home_score = excluded.home_score,
                away_score = excluded.away_score,
                ht_home_score = excluded.ht_home_score,
                ht_away_score = excluded.ht_away_score,
                home_red = excluded.home_red,
                away_red = excluded.away_red,
                sclass_id = excluded.sclass_id,
                lottery_id = excluded.lottery_id,
                is_neutral = excluded.is_neutral,
                raw_data = excluded.raw_data,
                updated_at = excluded.updated_at
            ''', (
                match.match_id, match.league_name, match.home_team, match.away_team,
                match.match_time_str, match.match_date, match.match_year, match.state_name,
                match.home_score, match.away_score, match.ht_home_score, match.ht_away_score,
                match.home_red, match.away_red, match.sclass_id, match.lottery_id,
                int(bool(getattr(match, "is_neutral", 0))),
                '^'.join(match.raw_fields) if match.raw_fields else '',
            ))
            schedule_changed = (
                old_schedule is not None
                and (
                    (old_schedule['match_date'] or '') != (match.match_date or '')
                    or (old_schedule['match_time_str'] or '') != (match.match_time_str or '')
                    or old_schedule['match_year'] != match.match_year
                )
            )
            if schedule_changed:
                kickoff = (
                    f'{match.match_date} {match.match_time_str}'
                    if match.match_date and match.match_time_str else ''
                )
                _refresh_1x2_canonical_minutes_for_match(
                    cursor, match.match_id, kickoff, match.match_year
                )
            saved += 1
        except Exception as e:
            _log_fetch(cursor, match.match_id, 'match_list', 'error', str(e))
    conn.commit()
    conn.close()
    return saved




def _validate_current_odds(new_count: int, old_count: int, match_id: str,
                           label: str, valid_row_count: int) -> None:
    """AH/OU current 完整性校验（与 1X2 同级，2026-08-15）。

    更新前检查（校验失败 → 抛 DataValidationError，绝不执行 DELETE）：
      1. 相对 coverage：新公司数 vs 旧公司数比例 < _ODDS_VALIDATION_MIN_RATIO
         （API 本次只返回部分博彩公司时，拒绝用残缺结果覆盖完整 current 表）
      2. 数据合法性：全部行都无有效水位/盘口（明显异常）→ 拒绝
    """
    if not _validate_odds_snapshot(new_count, old_count, match_id):
        detail = (f"新解析 {new_count} 家, 数据库原有 {old_count} 家"
                  f"（比例 {new_count / old_count:.2f} < {_ODDS_VALIDATION_MIN_RATIO}）"
                  if old_count else f"新解析 {new_count} 家为 0")
        raise DataValidationError(
            f"{label} 完整性验证失败 [match_id={match_id}]: {detail}，拒绝覆盖")
    if new_count > 0 and valid_row_count == 0:
        raise DataValidationError(
            f"{label} 数据合法性验证失败 [match_id={match_id}]: "
            f"全部 {new_count} 行水位/盘口无效，拒绝覆盖")


def _validate_odds_snapshot(
    new_company_count: int,
    old_company_count: int,
    match_id: str,
) -> bool:
    """
    验证欧赔新数据是否足够完整以替换旧数据。

    若旧数据存在且新数据远少于旧数据（低于阈值），返回 False。
    """
    if old_company_count == 0:
        return True
    if new_company_count == 0:
        return False
    ratio = new_company_count / old_company_count
    if ratio < _ODDS_VALIDATION_MIN_RATIO:
        logger.warning(
            "欧赔完整性验证失败 [%s]: 新=%d 旧=%d 比例=%.2f < %.2f, 拒绝覆盖",
            match_id, new_company_count, old_company_count,
            ratio, _ODDS_VALIDATION_MIN_RATIO,
        )
        return False
    return True


def _upsert_source_payload(
    cursor: sqlite3.Cursor,
    match_id: str,
    data_type: str,
    source_url: str,
    raw_content: str,
) -> None:
    """在当前事务内保存最后一次成功解析的原始响应。"""
    if not match_id or not raw_content:
        return
    raw_bytes = raw_content.encode('utf-8', errors='replace')
    cursor.execute('''
        INSERT INTO source_payloads (
            match_id, data_type, source_url, content_sha256,
            content_length, compressed_data, captured_at
        ) VALUES (?, ?, ?, ?, ?, ?, datetime('now','localtime'))
        ON CONFLICT(match_id, data_type) DO UPDATE SET
            source_url = excluded.source_url,
            content_sha256 = excluded.content_sha256,
            content_length = excluded.content_length,
            compressed_data = excluded.compressed_data,
            captured_at = excluded.captured_at
    ''', (
        match_id, data_type, source_url or None,
        hashlib.sha256(raw_bytes).hexdigest(), len(raw_bytes),
        sqlite3.Binary(zlib.compress(raw_bytes, level=6)),
    ))


def _minutes_from_event_time(
    event_time: str,
    kickoff_time: str,
    match_year: Optional[int],
) -> Optional[int]:
    """按 matches 表开赛时间计算完整 event_time 距开赛分钟。"""
    if not event_time or not kickoff_time:
        return None
    try:
        event_dt = datetime.strptime(event_time, '%Y-%m-%d %H:%M:%S')
    except (TypeError, ValueError):
        return None

    parts = kickoff_time.split()
    if len(parts) != 2:
        return None
    date_match = re.fullmatch(r'(\d{1,2})[-/](\d{1,2})', parts[0])
    time_match = re.fullmatch(r'(\d{1,2}):(\d{2})', parts[1])
    if not date_match or not time_match:
        return None
    effective_year = int(match_year) if match_year else event_dt.year
    try:
        kickoff_dt = datetime(
            effective_year, int(date_match.group(1)), int(date_match.group(2)),
            int(time_match.group(1)), int(time_match.group(2)),
        )
    except ValueError:
        return None
    return int((kickoff_dt - event_dt).total_seconds() // 60)


def _refresh_1x2_canonical_minutes_for_match(
    cursor: sqlite3.Cursor,
    match_id: str,
    kickoff_time: str,
    match_year: Optional[int],
) -> int:
    """比赛列表开赛时间变化后，刷新该场欧赔快照的统一时间口径。"""
    rows = cursor.execute('''
        SELECT id, event_time, is_pre_match
        FROM odds_1x2_change
        WHERE match_id=? AND event_time IS NOT NULL AND event_time<>''
    ''', (match_id,)).fetchall()
    updates = []
    for row in rows:
        minutes = _minutes_from_event_time(row['event_time'], kickoff_time, match_year)
        if minutes is None:
            continue
        updates.append((minutes, 1 if minutes >= 0 else 0, row['id']))
    if updates:
        cursor.executemany('''
            UPDATE odds_1x2_change
            SET minutes_to_kickoff=?, is_pre_match=?
            WHERE id=?
        ''', updates)
    return len(updates)


def save_odds_1x2(data: Odds1x2Data):
    """
    保存欧赔当前数据和历史快照。

    两张表在同一事务内更新；只有 JS 明确包含 gameDetail 变量时才覆盖
    odds_1x2_change，避免临时缺字段的响应误删旧快照。
    """
    conn = get_db()
    cursor = conn.cursor()
    try:
        old_count = cursor.execute(
            'SELECT COUNT(*) FROM odds_1x2 WHERE match_id = ?',
            (data.match_id,)
        ).fetchone()[0]

        if not _validate_odds_snapshot(len(data.companies), old_count, data.match_id):
            raise DataValidationError(
                f"欧赔完整性验证失败 [match_id={data.match_id}]: "
                f"新解析 {len(data.companies)} 家, "
                f"数据库原有 {old_count} 家"
            )

        conn.execute("BEGIN IMMEDIATE")
        _upsert_source_payload(cursor, data.match_id, 'odds_1x2_js', data.source_url, data.source_raw)
        cursor.execute('DELETE FROM odds_1x2 WHERE match_id = ?', (data.match_id,))
        company_rows = {}
        for company in data.companies:
            if not company.company_name:
                continue
            identity = (company.company_id or '', company.company_name)
            company_rows[identity] = (
                data.match_id, data.league_name, data.home_team, data.away_team,
                company.company_id or None, company.company_name,
                company.init_home_win, company.init_draw, company.init_away_win,
                company.live_home_win, company.live_draw, company.live_away_win,
                company.live_home_prob, company.live_draw_prob, company.live_away_prob,
                company.live_return_rate, company.kelly_home, company.kelly_draw, company.kelly_away,
            )
        rows = list(company_rows.values())
        if rows:
            cursor.executemany('''
            INSERT INTO odds_1x2 (
                match_id, league_name, home_team, away_team, company_id, company_name,
                init_home_win, init_draw, init_away_win,
                live_home_win, live_draw, live_away_win,
                home_prob, draw_prob, away_prob,
                return_rate, kelly_home, kelly_draw, kelly_away
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', rows)

        if data.snapshots_present:
            cursor.execute('DELETE FROM odds_1x2_change WHERE match_id = ?', (data.match_id,))
            snapshot_rows_by_key = {}
            match_date, kickoff, match_year = _get_match_context(cursor, data.match_id)
            for snap in data.snapshots:
                key = (
                    snap.company_id or '', snap.company_name, snap.change_time or '',
                    snap.home_win, snap.draw, snap.away_win,
                )
                canonical_minutes = _minutes_from_event_time(
                    snap.event_time, kickoff, match_year
                )
                canonical_pre = (
                    1 if canonical_minutes is not None and canonical_minutes >= 0 else 0
                ) if canonical_minutes is not None else snap.is_pre_match
                snapshot_rows_by_key[key] = (
                    data.match_id,
                    snap.company_id or None,
                    snap.company_name,
                    snap.change_time or None,
                    snap.event_time or None,
                    canonical_minutes,
                    canonical_pre,
                    data.match_datetime or None,
                    snap.minutes_to_kickoff,
                    snap.is_pre_match,
                    snap.home_win,
                    snap.draw,
                    snap.away_win,
                    snap.home_prob,
                    snap.draw_prob,
                    snap.away_prob,
                    snap.return_rate,
                    snap.source_year,
                    snap.raw_data or None,
                )
            snapshot_rows = list(snapshot_rows_by_key.values())
            if snapshot_rows:
                cursor.executemany('''
                INSERT INTO odds_1x2_change (
                    match_id, company_id, company_name,
                    change_time_raw, event_time, minutes_to_kickoff, is_pre_match,
                    source_kickoff_time, source_minutes_to_kickoff, source_is_pre_match,
                    home_win, draw, away_win,
                    home_prob, draw_prob, away_prob, return_rate,
                    source_year, raw_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', snapshot_rows)

        conn.commit()
    except DataValidationError:
        raise
    except Exception as e:
        conn.rollback()
        logger.exception("欧赔保存失败 [%s]", data.match_id)
        raise DatabaseSaveError(f"欧赔保存失败: {e}") from e
    finally:
        conn.close()

def _get_match_context(cursor, match_id: str) -> tuple[str, str, Optional[int]]:
    """返回 (比赛日期, MM-DD HH:MM 开赛字符串, 来源年份)。"""
    r = cursor.execute(
        'SELECT match_date, match_time_str, match_year FROM matches WHERE match_id = ?',
        (match_id,)
    ).fetchone()
    if not r:
        return '', '', None
    match_date = r['match_date'] or ''
    kickoff = f"{match_date} {r['match_time_str']}" if match_date and r['match_time_str'] else ''
    return match_date, kickoff, r['match_year']


def _validate_change_data(
    data: ChangeData,
    table_name: str,
) -> None:
    """验证变化数据的完整性"""
    if not data.match_id:
        raise DataValidationError(f"{table_name}: match_id 为空")
    if not data.snapshots:
        return
    for snap in data.snapshots:
        if not snap.change_time:
            raise DataValidationError(
                f"{table_name} [{data.match_id}]: 存在空 change_time"
            )
        for comp, c in snap.companies.items():
            if not c:
                continue
            if c.get('line') is None and c.get('blue') is None and c.get('green') is None:
                continue  # 空数据跳过
            if c.get('blue') is not None and (c['blue'] < 0 or c['blue'] > 50):
                logger.warning(
                    "%s [%s] %s %s: blue=%.2f 异常",
                    table_name, data.match_id, comp, snap.change_time, c['blue'],
                )


def save_odds_asian_change(data: ChangeData):
    """保存亚盘变化快照 — 使用事务保护。"""
    if not data or not data.snapshots:
        return
    _validate_change_data(data, 'odds_asian_change')

    conn = get_db()
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _upsert_source_payload(cursor, data.match_id, 'asian_page', data.source_url, data.source_raw)
        cursor.execute('DELETE FROM odds_asian_change WHERE match_id = ?', (data.match_id,))

        match_date, kickoff, match_year = _get_match_context(cursor, data.match_id)

        rows_by_key = {}
        for snap in data.snapshots:
            score_raw = snap.score or None
            is_pre = 0 if (score_raw and '-' in score_raw) else 1
            evt = build_event_time(snap.change_time, match_date, match_year)
            mins = calc_minutes_to_kickoff(snap.change_time, kickoff, match_year)

            for comp, c in snap.companies.items():
                if not c:
                    continue
                h_text = c.get('line') or None
                h_val = parse_asian_handicap(h_text) if h_text else None
                key = (
                    comp, snap.change_time, score_raw or '', h_text or '',
                    c.get('blue'), c.get('green'),
                )
                rows_by_key[key] = (
                    data.match_id, comp, snap.change_time, evt,
                    mins, score_raw, is_pre,
                    h_text, h_val,
                    c.get('blue'), c.get('green'),
                )
        rows = list(rows_by_key.values())
        if rows:
            cursor.executemany('''
                INSERT INTO odds_asian_change
                    (match_id, company_name, change_time_raw, event_time,
                     minutes_to_kickoff, score_raw, is_pre_match,
                     handicap_text, handicap_value, home_water, away_water)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', rows)
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.exception("亚盘变化保存失败 [%s]", data.match_id)
        raise DatabaseSaveError(f"亚盘变化保存失败: {e}") from e
    finally:
        conn.close()


def save_odds_overdown_change(data: ChangeData):
    """保存大小球变化快照 — 使用事务保护。"""
    if not data or not data.snapshots:
        return
    _validate_change_data(data, 'odds_overdown_change')

    conn = get_db()
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _upsert_source_payload(cursor, data.match_id, 'overdown_page', data.source_url, data.source_raw)
        cursor.execute('DELETE FROM odds_overdown_change WHERE match_id = ?', (data.match_id,))

        match_date, kickoff, match_year = _get_match_context(cursor, data.match_id)

        rows_by_key = {}
        for snap in data.snapshots:
            score_raw = snap.score or None
            is_pre = 0 if (score_raw and '-' in score_raw) else 1
            evt = build_event_time(snap.change_time, match_date, match_year)
            mins = calc_minutes_to_kickoff(snap.change_time, kickoff, match_year)

            for comp, c in snap.companies.items():
                if not c:
                    continue
                t_text = c.get('line') or None
                t_val = parse_overdown_line(t_text) if t_text else None
                key = (
                    comp, snap.change_time, score_raw or '', t_text or '',
                    c.get('blue'), c.get('green'),
                )
                rows_by_key[key] = (
                    data.match_id, comp, snap.change_time, evt,
                    mins, score_raw, is_pre,
                    t_text, t_val,
                    c.get('blue'), c.get('green'),
                )
        rows = list(rows_by_key.values())
        if rows:
            cursor.executemany('''
                INSERT INTO odds_overdown_change
                    (match_id, company_name, change_time_raw, event_time,
                     minutes_to_kickoff, score_raw, is_pre_match,
                     total_line_text, total_line_value, over_water, under_water)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', rows)
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.exception("大小球变化保存失败 [%s]", data.match_id)
        raise DatabaseSaveError(f"大小球变化保存失败: {e}") from e
    finally:
        conn.close()


def save_odds_asian_current(data: CurrentOddsData):
    """
    保存亚盘即时盘口（初盘 + 即时盘）。
    每场比赛每家公司一行；保存前整场替换，并由 UNIQUE 约束防止重复。
    """
    if not data or not data.companies:
        return
    conn = get_db()
    cursor = conn.cursor()
    try:
        # 完整性校验（与 1X2 同级）：部分响应/全部行无效 → 拒绝，不触碰现有数据
        old_count = cursor.execute(
            'SELECT COUNT(*) FROM odds_asian_current WHERE match_id = ?',
            (data.match_id,)).fetchone()[0]
        valid_rows = sum(
            1 for c in data.companies
            if (c.live_home_water or c.live_away_water)
            and c.live_handicap_value is not None)
        _validate_current_odds(len(data.companies), old_count, data.match_id,
                               "亚盘即时盘口", valid_rows)
        conn.execute("BEGIN IMMEDIATE")
        _upsert_source_payload(cursor, data.match_id, 'asian_page', data.source_url, data.source_raw)
        # 删除该比赛所有旧记录（包括非目标公司，避免遗留）
        cursor.execute('DELETE FROM odds_asian_current WHERE match_id = ?', (data.match_id,))
        rows = [
            (
                data.match_id, c.company_name, c.company_name_raw or c.company_name,
                c.company_id or None, int(bool(c.is_closed)),
                c.init_home_water, c.init_handicap_text, c.init_handicap_value,
                c.init_away_water, c.init_change_time,
                c.live_home_water, c.live_handicap_text, c.live_handicap_value,
                c.live_away_water,
            )
            for c in data.companies
        ]
        cursor.executemany('''
            INSERT INTO odds_asian_current
                (match_id, company_name, company_name_raw, company_id, is_closed,
                 init_home_water, init_handicap_text, init_handicap_value,
                 init_away_water, init_change_time,
                 live_home_water, live_handicap_text, live_handicap_value,
                 live_away_water)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', rows)
        conn.commit()
    except DataValidationError:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.exception("亚盘即时盘口保存失败 [%s]", data.match_id)
        raise DatabaseSaveError(f"亚盘即时盘口保存失败: {e}") from e
    finally:
        conn.close()


def save_odds_overdown_current(data: CurrentOddsData):
    """
    保存大小球即时盘口（初盘 + 即时盘）。
    每场比赛每家公司一行；保存前整场替换，并由 UNIQUE 约束防止重复。
    """
    if not data or not data.companies:
        return
    conn = get_db()
    cursor = conn.cursor()
    try:
        # 完整性校验（与 1X2 同级）：部分响应/全部行无效 → 拒绝，不触碰现有数据
        old_count = cursor.execute(
            'SELECT COUNT(*) FROM odds_overdown_current WHERE match_id = ?',
            (data.match_id,)).fetchone()[0]
        valid_rows = sum(
            1 for c in data.companies
            if (c.live_home_water or c.live_away_water)
            and c.live_handicap_value is not None)
        _validate_current_odds(len(data.companies), old_count, data.match_id,
                               "大小球即时盘口", valid_rows)
        conn.execute("BEGIN IMMEDIATE")
        _upsert_source_payload(cursor, data.match_id, 'overdown_page', data.source_url, data.source_raw)
        cursor.execute('DELETE FROM odds_overdown_current WHERE match_id = ?', (data.match_id,))
        rows = [
            (
                data.match_id, c.company_name, c.company_name_raw or c.company_name,
                c.company_id or None, int(bool(c.is_closed)),
                c.init_home_water, c.init_handicap_text, c.init_handicap_value,
                c.init_away_water, c.init_change_time,
                c.live_home_water, c.live_handicap_text, c.live_handicap_value,
                c.live_away_water,
            )
            for c in data.companies
        ]
        cursor.executemany('''
            INSERT INTO odds_overdown_current
                (match_id, company_name, company_name_raw, company_id, is_closed,
                 init_over_water, init_total_line_text, init_total_line_value,
                 init_under_water, init_change_time,
                 live_over_water, live_total_line_text, live_total_line_value,
                 live_under_water)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', rows)
        conn.commit()
    except DataValidationError:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.exception("大小球即时盘口保存失败 [%s]", data.match_id)
        raise DatabaseSaveError(f"大小球即时盘口保存失败: {e}") from e
    finally:
        conn.close()


def save_analysis(data: AnalysisData):
    """
    保存分析数据 — 字段级 UPSERT。
    仅更新 data 中有值（非空）的字段，保留旧字段值。
    """
    conn = get_db()
    cursor = conn.cursor()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _upsert_source_payload(cursor, data.match_id, 'analysis_cn', data.source_url, data.source_raw)
        _upsert_source_payload(cursor, data.match_id, 'analysis_sb', data.sb_source_url, data.sb_source_raw)
        # 对于 JSON 字段，空字符串 "" 和 [] 表示"未成功获取"，使用 COALESCE 保留旧值
        # None 会被 INSERT 为 NULL，然后 COALESCE 保留旧值
        cursor.execute('''
        INSERT INTO analysis (
            match_id, home_team, away_team, league_name, match_time,
            venue, weather, temperature, media_prediction,
            home_standings, away_standings,
            home_future, away_future, home_season_stats, away_season_stats,
            home_comparison, away_comparison,
            h2h_data, home_recent2, away_recent2,
            home_team_id, away_team_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id) DO UPDATE SET
            home_team = COALESCE(NULLIF(excluded.home_team, ''), analysis.home_team),
            away_team = COALESCE(NULLIF(excluded.away_team, ''), analysis.away_team),
            league_name = COALESCE(NULLIF(excluded.league_name, ''), analysis.league_name),
            match_time = COALESCE(NULLIF(excluded.match_time, ''), analysis.match_time),
            venue = COALESCE(NULLIF(excluded.venue, ''), analysis.venue),
            weather = COALESCE(NULLIF(excluded.weather, ''), analysis.weather),
            temperature = COALESCE(NULLIF(excluded.temperature, ''), analysis.temperature),
            media_prediction = COALESCE(NULLIF(excluded.media_prediction, ''), analysis.media_prediction),
            home_standings = COALESCE(excluded.home_standings, analysis.home_standings),
            away_standings = COALESCE(excluded.away_standings, analysis.away_standings),
            home_future = COALESCE(NULLIF(excluded.home_future, '[]'), analysis.home_future),
            away_future = COALESCE(NULLIF(excluded.away_future, '[]'), analysis.away_future),
            home_season_stats = COALESCE(NULLIF(excluded.home_season_stats, ''), analysis.home_season_stats),
            away_season_stats = COALESCE(NULLIF(excluded.away_season_stats, ''), analysis.away_season_stats),
            home_comparison = COALESCE(NULLIF(excluded.home_comparison, ''), analysis.home_comparison),
            away_comparison = COALESCE(NULLIF(excluded.away_comparison, ''), analysis.away_comparison),
            h2h_data = COALESCE(NULLIF(excluded.h2h_data, ''), analysis.h2h_data),
            home_recent2 = COALESCE(NULLIF(excluded.home_recent2, ''), analysis.home_recent2),
            away_recent2 = COALESCE(NULLIF(excluded.away_recent2, ''), analysis.away_recent2),
            home_team_id = COALESCE(NULLIF(excluded.home_team_id, ''), analysis.home_team_id),
            away_team_id = COALESCE(NULLIF(excluded.away_team_id, ''), analysis.away_team_id)
        ''', (
            data.match_id, data.home_team or None, data.away_team or None,
            data.league_name or None, data.match_time or None,
            data.venue or None, data.weather or None, data.temperature or None,
            data.media_prediction or None,
            json.dumps(_standing_to_dict(data.home_standing), ensure_ascii=False) if data.home_standing else None,
            json.dumps(_standing_to_dict(data.away_standing), ensure_ascii=False) if data.away_standing else None,
            json.dumps([vars(f) for f in data.home_future], ensure_ascii=False) if data.home_future else None,
            json.dumps([vars(f) for f in data.away_future], ensure_ascii=False) if data.away_future else None,
            data.home_season_stats or None,
            data.away_season_stats or None,
            data.home_comparison or None,
            data.away_comparison or None,
            data.h2h_data or None,
            data.home_recent2 or None,
            data.away_recent2 or None,
            data.home_team_id or None,
            data.away_team_id or None,
        ))
        conn.commit()
    except Exception as e:
        conn.rollback()
        logger.exception("分析数据保存失败 [%s]", data.match_id)
        raise DatabaseSaveError(f"分析数据保存失败: {e}") from e
    finally:
        conn.close()


def _standing_to_dict(st):
    if st is None:
        return None
    return {
        'total': {'played': st.total_played, 'win': st.total_win, 'draw': st.total_draw,
                   'lose': st.total_lose, 'gf': st.total_goals_for, 'ga': st.total_goals_against,
                   'gd': st.total_goal_diff, 'pts': st.total_points, 'rank': st.total_rank,
                   'win_rate': st.total_win_rate},
    }


# ═══════════════════════════════════════════════════════════════
# 查询操作
# ═══════════════════════════════════════════════════════════════

def get_match_ids(state: Optional[int] = None) -> List[str]:
    conn = get_db()
    if state is not None:
        state_name = STATE_NAMES.get(state, '')
        rows = conn.execute('SELECT match_id FROM matches WHERE match_state = ?', (state_name,)).fetchall()
    else:
        rows = conn.execute('SELECT match_id FROM matches').fetchall()
    conn.close()
    return [r['match_id'] for r in rows]


def get_match_ids_without_odds() -> List[str]:
    conn = get_db()
    placeholders = ','.join('?' for _ in ACTIVE_STATE_NAMES)
    rows = conn.execute(f'''
        SELECT m.match_id FROM matches m
        LEFT JOIN odds_1x2 o1 ON m.match_id = o1.match_id
        WHERE m.match_state IN ({placeholders})
        GROUP BY m.match_id
        HAVING COUNT(o1.id) = 0
        ORDER BY m.match_year, m.match_date, m.match_time_str, m.match_id
    ''', ACTIVE_STATE_NAMES).fetchall()
    conn.close()
    return [r['match_id'] for r in rows]


def get_fetch_stats() -> dict:
    conn = get_db()
    stats = {}
    stats['total_matches'] = conn.execute('SELECT COUNT(*) FROM matches').fetchone()[0]
    stats['odds_1x2_count'] = conn.execute('SELECT COUNT(DISTINCT match_id) FROM odds_1x2').fetchone()[0]
    stats['odds_1x2_change_count'] = conn.execute('SELECT COUNT(DISTINCT match_id) FROM odds_1x2_change').fetchone()[0]
    stats['odds_asian_change_count'] = conn.execute('SELECT COUNT(DISTINCT match_id) FROM odds_asian_change').fetchone()[0]
    stats['odds_overdown_change_count'] = conn.execute('SELECT COUNT(DISTINCT match_id) FROM odds_overdown_change').fetchone()[0]
    stats['odds_asian_current_count'] = conn.execute('SELECT COUNT(DISTINCT match_id) FROM odds_asian_current').fetchone()[0]
    stats['odds_overdown_current_count'] = conn.execute('SELECT COUNT(DISTINCT match_id) FROM odds_overdown_current').fetchone()[0]
    stats['analysis_count'] = conn.execute('SELECT COUNT(*) FROM analysis').fetchone()[0]
    conn.close()
    return stats


def get_match_meta(match_id: str) -> Optional[dict]:
    conn = get_db()
    row = conn.execute(
        'SELECT league_name, home_team, away_team, match_time_str, match_date FROM matches WHERE match_id = ?',
        (match_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_match_date_raw(match_id: str) -> Optional[str]:
    """获取比赛的原始 match_date (MM-DD)"""
    conn = get_db()
    row = conn.execute(
        'SELECT match_date FROM matches WHERE match_id = ?',
        (match_id,)
    ).fetchone()
    conn.close()
    return row['match_date'] if row else None


# ═══════════════════════════════════════════════════════════════
# 结构化分析函数
# ═══════════════════════════════════════════════════════════════

def build_odds_change_summary(match_id: str) -> dict:
    """为 AI 和其他模块提供结构化赔率变化摘要"""
    conn = get_db()
    result = {
        'match_id': match_id,
        'asian': {},
        'overdown': {},
        'features': {
            'asian_change_count': 0,
            'overdown_change_count': 0,
            'asian_companies': [],
            'overdown_companies': [],
            'has_asian_company_disagreement': False,
            'has_overdown_company_disagreement': False,
        },
    }

    # 亚盘
    rows = conn.execute('''
        SELECT company_name, change_time_raw, event_time,
               minutes_to_kickoff, handicap_text, handicap_value,
               home_water, away_water
        FROM odds_asian_change
        WHERE match_id = ?
        ORDER BY company_name, event_time, change_time_raw
    ''', (match_id,)).fetchall()

    if rows:
        asian_data = {}
        for r in rows:
            d = dict(r)
            comp = d['company_name']
            if comp not in asian_data:
                asian_data[comp] = []
            asian_data[comp].append({
                'change_time_raw': d['change_time_raw'],
                'event_time': d['event_time'],
                'minutes_to_kickoff': d['minutes_to_kickoff'],
                'handicap_text': d['handicap_text'],
                'handicap_value': d['handicap_value'],
                'home_water': d['home_water'],
                'away_water': d['away_water'],
            })
        result['asian'] = asian_data
        result['features']['asian_companies'] = list(asian_data.keys())
        result['features']['asian_change_count'] = len(rows)
        result['features']['has_asian_company_disagreement'] = _check_disagreement(rows)

    # 大小球
    rows = conn.execute('''
        SELECT company_name, change_time_raw, event_time,
               minutes_to_kickoff, total_line_text, total_line_value,
               over_water, under_water
        FROM odds_overdown_change
        WHERE match_id = ?
        ORDER BY company_name, event_time, change_time_raw
    ''', (match_id,)).fetchall()

    if rows:
        od_data = {}
        for r in rows:
            d = dict(r)
            comp = d['company_name']
            if comp not in od_data:
                od_data[comp] = []
            od_data[comp].append({
                'change_time_raw': d['change_time_raw'],
                'event_time': d['event_time'],
                'minutes_to_kickoff': d['minutes_to_kickoff'],
                'total_line_text': d['total_line_text'],
                'total_line_value': d['total_line_value'],
                'over_water': d['over_water'],
                'under_water': d['under_water'],
            })
        result['overdown'] = od_data
        result['features']['overdown_companies'] = list(od_data.keys())
        result['features']['overdown_change_count'] = len(rows)
        result['features']['has_overdown_company_disagreement'] = _check_disagreement(rows)

    conn.close()
    return result


def _check_disagreement(rows: list) -> bool:
    """简单检测同一时间点不同公司是否有分歧"""
    companies = set(r['company_name'] for r in rows)
    if len(companies) < 2:
        return False
    last_by_comp = {}
    for r in rows:
        d = dict(r)
        last_by_comp[d['company_name']] = d
    if len(last_by_comp) < 2:
        return False
    vals = []
    for d in last_by_comp.values():
        v = d.get('handicap_value')
        if v is None:
            v = d.get('total_line_value')
        if v is not None:
            vals.append(v)
    return len(set(vals)) > 1 if len(vals) >= 2 else False


def _log_fetch(cursor, match_id: str, data_type: str, status: str, message: str = ''):
    cursor.execute(
        'INSERT INTO fetch_log (match_id, data_type, status, message) VALUES (?, ?, ?, ?)',
        (match_id, data_type, status, message)
    )


def record_fetch_results(rows: list[tuple[str, str, str, str]]) -> None:
    """批量保存每场每类数据的最后一次最终抓取结果。"""
    if not rows:
        return
    normalized = [
        (match_id, data_type, status, (message or '')[:8000])
        for match_id, data_type, status, message in rows
    ]
    conn = get_db()
    try:
        conn.execute('BEGIN IMMEDIATE')
        conn.executemany(
            'DELETE FROM fetch_log WHERE match_id = ? AND data_type = ?',
            [(r[0], r[1]) for r in normalized],
        )
        conn.executemany(
            'INSERT INTO fetch_log (match_id, data_type, status, message) VALUES (?, ?, ?, ?)',
            normalized,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def record_fetch_result(
    match_id: str,
    data_type: str,
    status: str,
    message: str = '',
) -> None:
    """保存单场最终抓取结果；批量任务优先使用 record_fetch_results。"""
    record_fetch_results([(match_id, data_type, status, message)])


def get_failed_fetch_ids(data_type: str, retryable_only: bool = False) -> List[str]:
    """
    返回当前活动比赛中最后一次指定抓取仍失败的比赛 ID。

    retryable_only=True 时仅返回重新发起 HTTP 请求可能恢复的状态；数据库保存、
    数据校验和内部代码错误不会通过重复访问网站来掩盖。
    """
    statuses = (
        ('fetch_failed', 'invalid_response', 'parse_failed')
        if retryable_only else
        ('fetch_failed', 'invalid_response', 'parse_failed',
         'validation_failed', 'database_failed', 'internal_error')
    )
    conn = get_db()
    try:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fetch_log'"
        ).fetchone()
        if table_exists is None:
            raise DataValidationError(
                "数据库缺少 fetch_log 表：请先运行 init_db() 完成初始化，"
                "或确认数据库 schema 未被破坏"
            )
        state_placeholders = ','.join('?' for _ in ACTIVE_STATE_NAMES)
        status_placeholders = ','.join('?' for _ in statuses)
        rows = conn.execute(f'''
            SELECT f.match_id
            FROM fetch_log f
            JOIN matches m ON m.match_id = f.match_id
            WHERE f.data_type = ?
              AND f.status IN ({status_placeholders})
              AND m.match_state IN ({state_placeholders})
            ORDER BY m.match_year, m.match_date, m.match_time_str, m.match_id
        ''', (data_type, *statuses, *ACTIVE_STATE_NAMES)).fetchall()
    finally:
        conn.close()
    return [r['match_id'] for r in rows]
