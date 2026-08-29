"""SQLite 数据质量审计。

只做只读检查，不访问网络，不修改数据库。可用于每次爬取后快速发现：
- 表/外键/重复记录问题
- 盘口文字未转换
- 公司封盘后缀污染身份
- 欧赔当前值与历史首末快照不一致
- 当前公司覆盖与历史快照覆盖差异
"""
from __future__ import annotations

import json
import math
import sqlite3
import hashlib
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import DB_PATH
from .odds_asian_overdown import parse_asian_handicap, parse_overdown_line

ODDS_TABLES = (
    'odds_1x2', 'odds_1x2_change',
    'odds_asian_change', 'odds_asian_current',
    'odds_overdown_change', 'odds_overdown_current',
)


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _scalar(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> Any:
    row = conn.execute(sql, params).fetchone()
    return row[0] if row else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator * 100.0 / denominator, 4) if denominator else None


def _duplicate_extras(conn: sqlite3.Connection, table: str, columns: str) -> int:
    return int(_scalar(conn, f'''
        SELECT COALESCE(SUM(cnt - 1), 0)
        FROM (SELECT COUNT(*) cnt FROM {table} GROUP BY {columns} HAVING COUNT(*) > 1)
    ''') or 0)


def _recompute_probabilities(home: float, draw: float, away: float) -> tuple[float, float, float, float]:
    inv_sum = 1.0 / home + 1.0 / draw + 1.0 / away
    return (
        100.0 / home / inv_sum,
        100.0 / draw / inv_sum,
        100.0 / away / inv_sum,
        100.0 / inv_sum,
    )


def audit_database(db_path: str | Path = DB_PATH) -> dict[str, Any]:
    db_path = Path(db_path)
    conn = sqlite3.connect(f'file:{db_path.as_posix()}?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    report: dict[str, Any] = {
        'database': str(db_path),
        'integrity_check': _scalar(conn, 'PRAGMA integrity_check'),
        'foreign_key_violations': len(conn.execute('PRAGMA foreign_key_check').fetchall()),
        'counts': {},
        'orphan_rows': {},
        'duplicate_extra_rows': {},
        'conversion_errors': {},
        'company_identity': {},
        'odds_1x2_consistency': {},
        'source_time_consistency': {},
        'coverage': {},
        'match_raw_consistency': {},
        'analysis_coverage': {},
        'source_payloads': {},
    }

    tables = ['matches', *ODDS_TABLES, 'analysis', 'fetch_log', 'source_payloads']
    for table in tables:
        if _table_exists(conn, table):
            report['counts'][table] = int(_scalar(conn, f'SELECT COUNT(*) FROM {table}') or 0)

    if _table_exists(conn, 'matches'):
        for table in ODDS_TABLES + ('analysis',):
            if _table_exists(conn, table):
                report['orphan_rows'][table] = int(_scalar(conn, f'''
                    SELECT COUNT(*) FROM {table} t
                    LEFT JOIN matches m ON m.match_id=t.match_id
                    WHERE m.match_id IS NULL
                ''') or 0)

    duplicate_specs = {
        'odds_1x2': (
            "match_id, COALESCE(company_id,''), COALESCE(company_name,'')"
        ),
        'odds_1x2_change': (
            "match_id, COALESCE(company_id,''), company_name, COALESCE(change_time_raw,''), "
            "COALESCE(home_win,-1), COALESCE(draw,-1), COALESCE(away_win,-1)"
        ),
        'odds_asian_change': (
            "match_id, company_name, COALESCE(change_time_raw,''), COALESCE(score_raw,''), "
            "COALESCE(handicap_text,''), COALESCE(home_water,-999), COALESCE(away_water,-999)"
        ),
        'odds_overdown_change': (
            "match_id, company_name, COALESCE(change_time_raw,''), COALESCE(score_raw,''), "
            "COALESCE(total_line_text,''), COALESCE(over_water,-999), COALESCE(under_water,-999)"
        ),
    }
    for table, columns in duplicate_specs.items():
        if _table_exists(conn, table):
            report['duplicate_extra_rows'][table] = _duplicate_extras(conn, table, columns)

    # 重新用当前解析器验证文字盘口，避免只检查 NULL 而漏掉错误数值。
    if _table_exists(conn, 'odds_asian_change'):
        bad = []
        for row in conn.execute('''
            SELECT handicap_text, handicap_value, COUNT(*) cnt
            FROM odds_asian_change
            WHERE handicap_text IS NOT NULL AND handicap_text <> ''
            GROUP BY handicap_text, handicap_value
        '''):
            expected = parse_asian_handicap(row['handicap_text'])
            stored = row['handicap_value']
            if expected is None or stored is None or not math.isclose(expected, stored, abs_tol=1e-9):
                bad.append({'text': row['handicap_text'], 'stored': stored, 'expected': expected, 'rows': row['cnt']})
        report['conversion_errors']['asian'] = bad

    if _table_exists(conn, 'odds_overdown_change'):
        bad = []
        for row in conn.execute('''
            SELECT total_line_text, total_line_value, COUNT(*) cnt
            FROM odds_overdown_change
            WHERE total_line_text IS NOT NULL AND total_line_text <> ''
            GROUP BY total_line_text, total_line_value
        '''):
            expected = parse_overdown_line(row['total_line_text'])
            stored = row['total_line_value']
            if expected is None or stored is None or not math.isclose(expected, stored, abs_tol=1e-9):
                bad.append({'text': row['total_line_text'], 'stored': stored, 'expected': expected, 'rows': row['cnt']})
        report['conversion_errors']['overdown'] = bad

    current_conversion_specs = (
        ('asian_current_init', 'odds_asian_current', 'init_handicap_text', 'init_handicap_value', parse_asian_handicap),
        ('asian_current_live', 'odds_asian_current', 'live_handicap_text', 'live_handicap_value', parse_asian_handicap),
        ('overdown_current_init', 'odds_overdown_current', 'init_total_line_text', 'init_total_line_value', parse_overdown_line),
        ('overdown_current_live', 'odds_overdown_current', 'live_total_line_text', 'live_total_line_value', parse_overdown_line),
    )
    for key, table, text_col, value_col, parser in current_conversion_specs:
        if not _table_exists(conn, table):
            continue
        bad = []
        for row in conn.execute(f'''
            SELECT {text_col} line_text, {value_col} line_value, COUNT(*) cnt
            FROM {table}
            WHERE {text_col} IS NOT NULL AND {text_col} <> ''
            GROUP BY {text_col}, {value_col}
        '''):
            expected = parser(row['line_text'])
            stored = row['line_value']
            if expected is None or stored is None or not math.isclose(expected, stored, abs_tol=1e-9):
                bad.append({
                    'text': row['line_text'], 'stored': stored,
                    'expected': expected, 'rows': row['cnt'],
                })
        report['conversion_errors'][key] = bad

    for table in ('odds_asian_current', 'odds_overdown_current'):
        if _table_exists(conn, table):
            cols = {r['name'] for r in conn.execute(f'PRAGMA table_info({table})')}
            report['company_identity'][table] = {
                'canonical_name_ends_with_closed_marker': int(_scalar(
                    conn, f"SELECT COUNT(*) FROM {table} WHERE company_name LIKE '%封'"
                ) or 0),
                'closed_rows': int(_scalar(
                    conn, f"SELECT COUNT(*) FROM {table} WHERE is_closed=1"
                ) or 0) if 'is_closed' in cols else None,
                'raw_name_preserved': int(_scalar(
                    conn, f"SELECT COUNT(*) FROM {table} WHERE company_name_raw IS NOT NULL"
                ) or 0) if 'company_name_raw' in cols else None,
            }

    if _table_exists(conn, 'odds_1x2'):
        cols = {r['name'] for r in conn.execute('PRAGMA table_info(odds_1x2)')}
        report['company_identity']['odds_1x2'] = {
            'missing_company_id': int(_scalar(
                conn,
                "SELECT COUNT(*) FROM odds_1x2 WHERE company_id IS NULL OR company_id=''"
            ) or 0) if 'company_id' in cols else None,
        }

    if _table_exists(conn, 'odds_1x2') and _table_exists(conn, 'odds_1x2_change'):
        # 业务一致性：game 当前值应通常等于 gameDetail 最后一条；初盘通常等于第一条。
        rows = conn.execute('''
            WITH ranked AS (
                SELECT c.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY c.match_id, COALESCE(c.company_id,''), c.company_name
                           ORDER BY COALESCE(c.event_time, '') ASC, c.id ASC
                       ) first_rn,
                       ROW_NUMBER() OVER (
                           PARTITION BY c.match_id, COALESCE(c.company_id,''), c.company_name
                           ORDER BY COALESCE(c.event_time, '') DESC, c.id DESC
                       ) last_rn
                FROM odds_1x2_change c
            ), ends AS (
                SELECT match_id,
                       company_id,
                       company_name company_key,
                       MAX(CASE WHEN first_rn=1 THEN home_win END) first_home,
                       MAX(CASE WHEN first_rn=1 THEN draw END) first_draw,
                       MAX(CASE WHEN first_rn=1 THEN away_win END) first_away,
                       MAX(CASE WHEN last_rn=1 THEN home_win END) last_home,
                       MAX(CASE WHEN last_rn=1 THEN draw END) last_draw,
                       MAX(CASE WHEN last_rn=1 THEN away_win END) last_away
                FROM ranked GROUP BY match_id, company_id, company_key
            )
            SELECT o.*, e.*
            FROM odds_1x2 o JOIN ends e
              ON e.match_id=o.match_id
             AND COALESCE(e.company_id,'')=COALESCE(o.company_id,'')
             AND e.company_key=o.company_name
        ''').fetchall()
        live_exact = init_exact = probability_bad = 0
        for r in rows:
            # NULL 值（迁移残留/部分公司缺行）不能参与 isclose 比较，缺失即计不一致
            if all(r[a] is not None and r[b] is not None
                   and math.isclose(float(r[a]), float(r[b]), abs_tol=1e-9)
                   for a, b in (('live_home_win', 'last_home'), ('live_draw', 'last_draw'),
                                ('live_away_win', 'last_away'))):
                live_exact += 1
            if all(r[a] is not None and r[b] is not None
                   and math.isclose(float(r[a]), float(r[b]), abs_tol=1e-9)
                   for a, b in (('init_home_win', 'first_home'), ('init_draw', 'first_draw'),
                                ('init_away_win', 'first_away'))):
                init_exact += 1
            try:
                hp, dp, ap, rr = _recompute_probabilities(
                    float(r['live_home_win']), float(r['live_draw']), float(r['live_away_win'])
                )
                # 原站字段通常保留 1-2 位小数，允许 0.11 个百分点舍入误差。
                if any(abs(float(r[name]) - expected) > 0.11 for name, expected in (
                    ('home_prob', hp), ('draw_prob', dp),
                    ('away_prob', ap), ('return_rate', rr),
                )):
                    probability_bad += 1
            except (TypeError, ValueError, ZeroDivisionError):
                probability_bad += 1
        total = len(rows)
        report['odds_1x2_consistency'] = {
            'joined_company_rows': total,
            'live_equals_latest_snapshot': live_exact,
            'live_equals_latest_snapshot_pct': _ratio(live_exact, total),
            'initial_equals_earliest_snapshot': init_exact,
            'initial_equals_earliest_snapshot_pct': _ratio(init_exact, total),
            'probability_or_return_rate_mismatch_rows': probability_bad,
        }

        # 逐条核对 gameDetail 原始字符串，证明赔率/时间字段没有错位。
        raw_checked = raw_mismatch = 0
        for r in conn.execute('''
            SELECT home_win, draw, away_win, change_time_raw, raw_data
            FROM odds_1x2_change
            WHERE raw_data IS NOT NULL AND raw_data <> ''
        '''):
            fields = r['raw_data'].split('|')
            if len(fields) < 4:
                raw_mismatch += 1
                continue
            raw_checked += 1
            try:
                expected = (float(fields[0]), float(fields[1]), float(fields[2]))
                actual = (float(r['home_win']), float(r['draw']), float(r['away_win']))
                if (
                    not all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(expected, actual))
                    or fields[3].strip() != (r['change_time_raw'] or '')
                ):
                    raw_mismatch += 1
            except (TypeError, ValueError):
                raw_mismatch += 1
        report['odds_1x2_consistency']['raw_snapshot_rows_checked'] = raw_checked
        report['odds_1x2_consistency']['raw_snapshot_field_mismatch_rows'] = raw_mismatch

        # 欧赔 JS 的 MatchTime 与比赛列表开赛时间偶尔不同。源端时间单独保存，
        # minutes_to_kickoff 则统一按 matches 表口径；这里同时审计两套时间。
        time_rows = conn.execute('''
            SELECT c.match_id, c.source_kickoff_time,
                   m.match_date, m.match_time_str, m.match_year
            FROM odds_1x2_change c
            JOIN matches m ON m.match_id=c.match_id
            WHERE c.source_kickoff_time IS NOT NULL AND c.source_kickoff_time <> ''
            GROUP BY c.match_id, c.source_kickoff_time,
                     m.match_date, m.match_time_str, m.match_year
        ''').fetchall()
        divergence = Counter()
        for r in time_rows:
            try:
                source_dt = datetime.strptime(r['source_kickoff_time'], '%Y-%m-%d %H:%M:%S')
                month, day = map(int, (r['match_date'] or '').replace('/', '-').split('-'))
                hour, minute = map(int, (r['match_time_str'] or '').split(':')[:2])
                canonical_dt = datetime(int(r['match_year']), month, day, hour, minute)
                divergence[int((canonical_dt - source_dt).total_seconds() // 60)] += 1
            except (TypeError, ValueError):
                divergence['unparseable'] += 1

        canonical_bad = 0
        for r in conn.execute('''
            SELECT c.event_time, c.minutes_to_kickoff,
                   m.match_date, m.match_time_str, m.match_year
            FROM odds_1x2_change c JOIN matches m ON m.match_id=c.match_id
            WHERE c.event_time IS NOT NULL AND c.minutes_to_kickoff IS NOT NULL
        '''):
            try:
                event_dt = datetime.strptime(r['event_time'], '%Y-%m-%d %H:%M:%S')
                month, day = map(int, r['match_date'].replace('/', '-').split('-'))
                hour, minute = map(int, r['match_time_str'].split(':')[:2])
                kickoff_dt = datetime(int(r['match_year']), month, day, hour, minute)
                expected = int((kickoff_dt - event_dt).total_seconds() // 60)
                if expected != r['minutes_to_kickoff']:
                    canonical_bad += 1
            except (TypeError, ValueError):
                canonical_bad += 1
        report['source_time_consistency'] = {
            'matches_checked': len(time_rows),
            'matches_source_kickoff_differs': sum(
                count for diff, count in divergence.items() if diff not in (0, 'unparseable')
            ),
            'difference_minutes_distribution': {
                str(k): v for k, v in sorted(
                    divergence.items(), key=lambda item: str(item[0])
                )
            },
            'canonical_minutes_mismatch_rows': canonical_bad,
        }

    for kind, current_table, change_table in (
        ('asian', 'odds_asian_current', 'odds_asian_change'),
        ('overdown', 'odds_overdown_current', 'odds_overdown_change'),
    ):
        if _table_exists(conn, current_table) and _table_exists(conn, change_table):
            rows = conn.execute(f'''
                WITH cur AS (
                    SELECT match_id, COUNT(DISTINCT company_name) n FROM {current_table} GROUP BY match_id
                ), hist AS (
                    SELECT match_id, COUNT(DISTINCT company_name) n FROM {change_table} GROUP BY match_id
                )
                SELECT cur.match_id, cur.n current_n, COALESCE(hist.n,0) history_n
                FROM cur LEFT JOIN hist USING(match_id)
            ''').fetchall()
            report['coverage'][kind] = {
                'matches_with_current': len(rows),
                'avg_current_companies': round(sum(r['current_n'] for r in rows) / len(rows), 4) if rows else 0,
                'avg_history_companies': round(sum(r['history_n'] for r in rows) / len(rows), 4) if rows else 0,
                'max_current_companies': max((r['current_n'] for r in rows), default=0),
                'max_history_companies': max((r['history_n'] for r in rows), default=0),
                'matches_current_exceeds_history': sum(r['current_n'] > r['history_n'] for r in rows),
            }

    if _table_exists(conn, 'matches'):
        cols = {r['name'] for r in conn.execute('PRAGMA table_info(matches)')}
        report['match_raw_consistency']['missing_raw_data'] = int(_scalar(
            conn, "SELECT COUNT(*) FROM matches WHERE raw_data IS NULL OR raw_data=''"
        ) or 0) if 'raw_data' in cols else None
        report['match_raw_consistency']['missing_match_year'] = int(_scalar(
            conn, 'SELECT COUNT(*) FROM matches WHERE match_year IS NULL'
        ) or 0) if 'match_year' in cols else None
        mismatch = 0
        checked = 0
        if 'raw_data' in cols:
            for row in conn.execute('SELECT match_id, match_date, match_time_str, raw_data FROM matches WHERE raw_data IS NOT NULL'):
                fields = row['raw_data'].split('^')
                if len(fields) < 12:
                    mismatch += 1
                    continue
                checked += 1
                # bfdata field 0=id, field 11=HH:MM, field 36=M-D。
                raw_id = fields[0].strip()
                raw_time = fields[11].strip()[:5] if len(fields) > 11 else ''
                raw_date = fields[36].strip() if len(fields) > 36 else ''
                if raw_id != row['match_id'] or raw_date != (row['match_date'] or '') or raw_time != (row['match_time_str'] or ''):
                    mismatch += 1
        report['match_raw_consistency']['checked_rows'] = checked
        report['match_raw_consistency']['id_or_time_mismatch_rows'] = mismatch

    if _table_exists(conn, 'analysis'):
        analysis_columns = [
            'venue', 'weather', 'temperature', 'media_prediction',
            'home_standings', 'away_standings', 'home_future', 'away_future',
            'home_season_stats', 'away_season_stats',
            'home_comparison', 'away_comparison', 'h2h_data',
            'home_recent2', 'away_recent2', 'home_team_id', 'away_team_id',
        ]
        for column in analysis_columns:
            report['analysis_coverage'][column] = int(_scalar(
                conn, f"SELECT COUNT(*) FROM analysis WHERE {column} IS NOT NULL AND {column} <> ''"
            ) or 0)

    if _table_exists(conn, 'source_payloads'):
        payload_rows = conn.execute('''
            SELECT data_type, content_sha256, content_length, compressed_data
            FROM source_payloads
        ''').fetchall()
        by_type: dict[str, int] = {}
        corrupt = 0
        for row in payload_rows:
            by_type[row['data_type']] = by_type.get(row['data_type'], 0) + 1
            try:
                raw = zlib.decompress(row['compressed_data'])
                if len(raw) != row['content_length'] or hashlib.sha256(raw).hexdigest() != row['content_sha256']:
                    corrupt += 1
            except Exception:
                corrupt += 1
        report['source_payloads'] = {
            'rows': len(payload_rows),
            'by_type': by_type,
            'corrupt_rows': corrupt,
        }

    conn.close()
    return report


def format_audit_report(report: dict[str, Any]) -> str:
    lines = [
        '=' * 68,
        '足球数据库审计',
        '=' * 68,
        f"数据库: {report['database']}",
        f"完整性: {report['integrity_check']} | 外键违规: {report['foreign_key_violations']}",
        '',
        '记录数:',
    ]
    for table, count in report['counts'].items():
        lines.append(f'  {table:28s} {count:>10,d}')
    lines.extend(['', '重复额外记录:'])
    for table, count in report['duplicate_extra_rows'].items():
        lines.append(f'  {table:28s} {count:>10,d}')
    lines.extend(['', '孤儿记录:'])
    for table, count in report['orphan_rows'].items():
        lines.append(f'  {table:28s} {count:>10,d}')

    c = report.get('odds_1x2_consistency') or {}
    if c:
        lines.extend([
            '', '欧赔内部源数据一致性:',
            f"  即时值 = 最新快照: {c['live_equals_latest_snapshot']:,}/{c['joined_company_rows']:,} ({c['live_equals_latest_snapshot_pct']}%)",
            f"  初盘值 = 最早快照: {c['initial_equals_earliest_snapshot']:,}/{c['joined_company_rows']:,} ({c['initial_equals_earliest_snapshot_pct']}%)",
            f"  概率/返还率重算异常: {c['probability_or_return_rate_mismatch_rows']:,}",
            f"  原始 gameDetail 字段错位: {c.get('raw_snapshot_field_mismatch_rows', 0):,}/{c.get('raw_snapshot_rows_checked', 0):,}",
        ])
    t = report.get('source_time_consistency') or {}
    if t:
        lines.extend([
            '', '开赛时间口径:',
            f"  欧赔源端 MatchTime 与比赛列表不同: {t.get('matches_source_kickoff_differs', 0)}/{t.get('matches_checked', 0)} 场",
            f"  统一口径 minutes_to_kickoff 异常: {t.get('canonical_minutes_mismatch_rows', 0):,} 行",
            f"  差值分布(分钟): {t.get('difference_minutes_distribution', {})}",
        ])
    lines.extend(['', '盘口转换异常:'])
    for kind in (
        'asian', 'overdown',
        'asian_current_init', 'asian_current_live',
        'overdown_current_init', 'overdown_current_live',
    ):
        bad = report['conversion_errors'].get(kind, [])
        lines.append(f"  {kind:28s} {sum(x['rows'] for x in bad):>10,d} 行 / {len(bad)} 种")
    lines.extend(['', '公司覆盖（当前页 vs 历史矩阵）:'])
    for kind, item in report.get('coverage', {}).items():
        lines.append(
            f"  {kind}: 当前均值 {item['avg_current_companies']}, 历史均值 {item['avg_history_companies']}, "
            f"当前>历史 {item['matches_current_exceeds_history']}/{item['matches_with_current']} 场"
        )
    a = report.get('analysis_coverage') or {}
    if a:
        lines.extend([
            '', '分析页字段覆盖:',
            f"  积分排名: 主 {a.get('home_standings', 0)} / 客 {a.get('away_standings', 0)}",
            f"  未来赛程: 主 {a.get('home_future', 0)} / 客 {a.get('away_future', 0)}",
            f"  赛季统计: 主 {a.get('home_season_stats', 0)} / 客 {a.get('away_season_stats', 0)}",
            f"  对比数据: 主 {a.get('home_comparison', 0)} / 客 {a.get('away_comparison', 0)}",
        ])
    payload = report.get('source_payloads') or {}
    if payload:
        lines.extend([
            '', '原始响应留档:',
            f"  记录 {payload.get('rows', 0):,} | 哈希/解压异常 {payload.get('corrupt_rows', 0):,}",
            f"  类型: {payload.get('by_type', {})}",
        ])
    return '\n'.join(lines)


def write_audit_json(report: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
