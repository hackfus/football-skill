#!/usr/bin/env python3
"""
足球数据抓取工具 — 从 titan007.com 抓取比赛数据并存入 SQLite
"""
import sys
import os
import time
import random
import argparse
import sqlite3
import threading
import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

# 允许从任意工作目录运行：core 包位于 stage1_crawler/ 内（core.config 自行解析项目根）
STAGE1_DIR = Path(__file__).resolve().parent
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from filelock import FileLock, Timeout

from core import (
    init_db, fetch_match_list, save_matches, select_active_matches, ACTIVE_STATE_NAMES,
    fetch_odds_1x2, save_odds_1x2,
    fetch_asian_combined, save_odds_asian_change, save_odds_asian_current,
    fetch_overdown_combined, save_odds_overdown_change, save_odds_overdown_current,
    fetch_analysis, save_analysis,
    get_match_ids, get_match_ids_without_odds, get_fetch_stats,
    get_match_meta, record_fetch_results, get_failed_fetch_ids,
    audit_database, format_audit_report, write_audit_json,
    FetchError, DataValidationError, DatabaseSaveError,
)
from core.config import DB_PATH, LOCK_PATH
from core.odds_asian_overdown import FetchResult as AsianFetchResult
from core.odds_detail import FetchResult as OddsFetchResult
from core.analysis import FetchResult as AnalysisFetchResult

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# 通用页面并发度。欧赔使用独立的低速配置，避免 1x2 接口限流。
MAX_WORKERS = 6
MAX_WORKERS_ODDS_DEFAULT = 3
# vip.titan007.com（亚盘/大小球）有并发限流（HTTP 443），降到 3
MAX_WORKERS_VIP = 3
BATCH_DELAY = 0.5
# 每请求前的随机延迟范围（秒），用于平滑请求速率
REQUEST_DELAY_MIN = 0.2
REQUEST_DELAY_MAX = 0.8
db_lock = threading.Lock()



def _get_active_ids() -> List[str]:
    """只返回未开始或正在进行的比赛，排除完场/取消/延期/中断等状态。"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    placeholders = ','.join('?' for _ in ACTIVE_STATE_NAMES)
    rows = conn.execute(
        f"SELECT match_id, match_state, match_year, match_date, match_time_str "
        f"FROM matches WHERE match_state IN ({placeholders}) "
        "ORDER BY match_year, match_date, match_time_str, match_id",
        ACTIVE_STATE_NAMES,
    ).fetchall()
    conn.close()

    # “进行中(推算)”来自无实时状态的静态 Next 页面，不能永久留在活动集合。
    try:
        window = int(os.getenv('FOOTBALL_STATIC_RUNNING_WINDOW_MINUTES', '210'))
    except ValueError:
        window = 210
    window = max(60, min(window, 360))
    now = datetime.now(ZoneInfo('Asia/Shanghai'))

    result = []
    for row in rows:
        if row['match_state'] != '进行中(推算)':
            result.append(row['match_id'])
            continue
        try:
            month_s, day_s = (row['match_date'] or '').split('-', 1)
            hour_s, minute_s = (row['match_time_str'] or '').split(':', 1)
            kickoff = datetime(
                int(row['match_year'] or now.year), int(month_s), int(day_s),
                int(hour_s), int(minute_s), tzinfo=now.tzinfo,
            )
            elapsed = (now - kickoff).total_seconds() / 60
        except (ValueError, TypeError):
            continue
        if -5 <= elapsed <= window:
            result.append(row['match_id'])
    return result


def _get_non_finished_ids() -> List[str]:
    """兼容旧调用；语义已收紧为真正的活动比赛集合。"""
    return _get_active_ids()


def _get_upcoming_ids() -> List[str]:
    """仅返回未开始的比赛，用于只抓赛前数据的独立命令。"""
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute("SELECT match_id FROM matches WHERE match_state = '未开始'").fetchall()
    conn.close()
    return [r[0] for r in rows]


def _delete_matches_not_in(match_ids: List[str]) -> int:
    """把临时数据库同步为指定比赛集合，并显式清理所有关联表。"""
    ids = list(dict.fromkeys(match_ids))
    if not ids:
        raise ValueError('拒绝把数据库同步到空比赛集合')

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute('PRAGMA foreign_keys=ON')
    placeholders = ','.join('?' for _ in ids)
    old_count = conn.execute(
        f"SELECT COUNT(*) FROM matches WHERE match_id NOT IN ({placeholders})",
        ids,
    ).fetchone()[0]
    if old_count:
        child_tables = [
            'odds_1x2', 'odds_1x2_change',
            'odds_asian_change', 'odds_overdown_change',
            'odds_asian_current', 'odds_overdown_current',
            'analysis', 'source_payloads', 'fetch_log',
        ]
        for table in child_tables:
            conn.execute(
                f"DELETE FROM {table} WHERE match_id NOT IN ({placeholders})",
                ids,
            )
        conn.execute(
            f"DELETE FROM matches WHERE match_id NOT IN ({placeholders})",
            ids,
        )
    conn.commit()
    conn.close()
    return old_count



def _verify_active_scope(expected_ids: List[str]) -> bool:
    """确认临时库只包含本次活动比赛，且比赛集合没有被后续阶段扩大。"""
    expected = set(expected_ids)
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute('SELECT match_id, match_state FROM matches').fetchall()
    conn.close()
    actual = {row[0] for row in rows}
    inactive = [(row[0], row[1]) for row in rows if row[1] not in ACTIVE_STATE_NAMES]
    missing = expected - actual
    extras = actual - expected
    if inactive or missing or extras:
        print(
            f"  活动范围校验失败: 非活动状态 {len(inactive)}, "
            f"缺失 {len(missing)}, 额外 {len(extras)}"
        )
        return False
    print(f"  活动范围校验通过: 数据库与本次目标均为 {len(expected)} 场。")
    return True

def _build_kickoff_str(mid: str) -> str:
    meta = get_match_meta(mid)
    if meta:
        md = meta.get('match_date', '')
        mt = meta.get('match_time_str', '')
        if md and mt:
            return f'{md} {mt}'
    return ''


def _batch_load_kickoff_times(match_ids: List[str]) -> dict:
    """批量预加载开赛时间，避免每个线程单独查数据库"""
    if not match_ids:
        return {}
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    placeholders = ','.join('?' for _ in match_ids)
    rows = conn.execute(
        f'SELECT match_id, match_date, match_time_str FROM matches '
        f'WHERE match_id IN ({placeholders})',
        match_ids
    ).fetchall()
    conn.close()
    result = {}
    for r in rows:
        md = r['match_date'] or ''
        mt = r['match_time_str'] or ''
        if md and mt:
            result[r['match_id']] = f'{md} {mt}'
    return result


# ═══════════════════════════════════════════════════════════════
# 比赛列表
# ═══════════════════════════════════════════════════════════════

def cmd_fetch_matches(
    prune_missing: bool = False,
    match_list_file: str = None,
    active_only: bool = False,
    purge_inactive: bool = False,
    captured_match_ids: List[str] = None,
) -> int:
    print("=" * 60)
    print("[比赛列表]")
    print("=" * 60)
    try:
        matches = fetch_match_list(local_file=match_list_file)
    except FetchError as e:
        print(f"  抓取失败: {e}")
        return 1

    # ═══════════════════════════════════════════════════════════
    # 空比赛列表保护：解析结果为空时拒绝清理数据库
    # ═══════════════════════════════════════════════════════════
    if not matches:
        print("  错误: 比赛列表解析为空，拒绝清理数据库。")
        print("  可能是页面结构变化、验证码页或临时故障。")
        return 1

    finished = sum(1 for m in matches if m.is_finished)
    running = sum(1 for m in matches if m.is_running)
    upcoming = sum(1 for m in matches if m.is_upcoming)
    abnormal = len(matches) - finished - running - upcoming
    print(
        f"  来源共 {len(matches)} 场 | 完场:{finished} 进行中:{running} "
        f"未开始:{upcoming} 取消/延期等:{abnormal}"
    )

    selected = select_active_matches(matches) if active_only else matches
    if active_only:
        estimated = sum(1 for m in selected if m.state_name == '进行中(推算)')
        selected_running = sum(1 for m in selected if m.is_running)
        selected_upcoming = sum(1 for m in selected if m.is_upcoming)
        print(
            f"  活动比赛筛选后 {len(selected)} 场 | 进行中:{selected_running} "
            f"未开始:{selected_upcoming}（静态页推算进行中:{estimated}）"
        )
    if not selected:
        print("  错误: 活动比赛筛选结果为空，拒绝清理数据库。")
        return 1

    # 先完整保存本次目标，再执行清理。若保存不完整，保留旧窗口，避免网络成功但
    # 单条数据库异常时把临时库清空到一个残缺集合。
    saved = save_matches(selected)
    if saved != len(selected):
        print(f"  错误: 目标 {len(selected)} 场，仅保存 {saved} 场；拒绝清理旧数据。")
        return 1

    # 普通 --matches 不自动清历史；--all 的活动模式会同步临时库，显式
    # --prune-missing 也会执行清理。
    if prune_missing or purge_inactive:
        removed = _delete_matches_not_in([m.match_id for m in selected])
        if removed:
            reason = '--prune-missing' if prune_missing and not purge_inactive else '活动比赛同步'
            print(f"  按{reason}清理 {removed} 场非目标比赛及关联数据")

    if captured_match_ids is not None:
        captured_match_ids.clear()
        captured_match_ids.extend(m.match_id for m in selected)
    print(f"  已保存 {saved} 场\n")
    return 0


# ═══════════════════════════════════════════════════════════════
# 欧赔 — 完整状态分类
# ═══════════════════════════════════════════════════════════════

def _read_int_env(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(low, min(value, high))


def _read_float_env(name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(low, min(value, high))


def cmd_fetch_odds_1x2(match_ids: List[str] = None, max_matches: int = None) -> int:
    print("=" * 60)
    print("[欧赔 1X2]")
    print("=" * 60)
    if match_ids is None:
        match_ids = get_match_ids_without_odds()
    # 保序去重，避免来源列表或调用方重复 ID 造成额外请求。
    match_ids = list(dict.fromkeys(match_ids))
    if max_matches:
        match_ids = match_ids[:max_matches]
    total = len(match_ids)

    stats = {
        'success': 0,
        'no_odds': 0,
        'fetch_failed': 0,
        'invalid_response': 0,
        'parse_failed': 0,
        'validation_failed': 0,
        'database_failed': 0,
        'internal_error': 0,
    }
    print(f"  待抓取: {total} 场")
    if total == 0:
        print("  无待抓取比赛，跳过\n")
        return 0

    workers = _read_int_env('FOOTBALL_ODDS_WORKERS', MAX_WORKERS_ODDS_DEFAULT, 1, 6)
    retry_passes = _read_int_env('FOOTBALL_ODDS_RETRY_PASSES', 3, 1, 6)
    retry_cooldown = _read_float_env('FOOTBALL_ODDS_RETRY_COOLDOWN', 8.0, 0.0, 120.0)
    curl_on_final = os.getenv('FOOTBALL_ODDS_CURL_FINAL', '1').strip().lower() not in {'0', 'false', 'no'}
    print(
        f"  限速配置: {workers} 并发，来源间隔 "
        f"{os.getenv('FOOTBALL_ODDS_MIN_INTERVAL', '0.50')} 秒，最多 {retry_passes} 轮"
    )

    def _fetch_one(mid: str, pass_no: int, final_pass: bool = False) -> dict:
        """返回结构化结果；抓取、解析、保存错误保持独立分类。"""
        try:
            fetched = fetch_odds_1x2(
                mid,
                allow_curl_fallback=(final_pass and curl_on_final),
                attempt_no=pass_no,
            )
            common = {
                'mid': mid,
                'error': '; '.join(fetched.errors),
            }
            if fetched.status == 'invalid_response':
                return {'status': 'invalid_response', **common}
            if fetched.status == 'parse_failed':
                return {'status': 'parse_failed', **common}
            if fetched.status == 'no_data':
                source = fetched.data.source_url if fetched.data else ''
                return {'status': 'no_odds', 'source_url': source, **common}
            if fetched.status != 'success':
                return {'status': 'fetch_failed', **common}
            if not fetched.data or not fetched.data.companies:
                return {'status': 'no_odds', **common}
            d = fetched.data
            with db_lock:
                save_odds_1x2(d)
            return {
                'status': 'success', 'mid': mid,
                'count': len(d.companies),
                'snapshot_count': len(d.snapshots),
                'source_url': d.source_url,
                'error': '; '.join(fetched.errors),
            }
        except FetchError as e:
            return {'status': 'fetch_failed', 'mid': mid, 'error': str(e)}
        except DataValidationError as e:
            return {'status': 'validation_failed', 'mid': mid, 'error': str(e)}
        except DatabaseSaveError as e:
            return {'status': 'database_failed', 'mid': mid, 'error': str(e)}
        except Exception as e:
            logger.exception(f"欧赔解析/保存失败 [{mid}]")
            return {'status': 'internal_error', 'mid': mid, 'error': str(e)}

    pending = list(match_ids)
    final_results: dict[str, dict] = {}
    history: dict[str, list[str]] = {mid: [] for mid in match_ids}
    attempts: dict[str, int] = {mid: 0 for mid in match_ids}
    retryable_statuses = {'fetch_failed', 'invalid_response', 'parse_failed'}

    for pass_no in range(1, retry_passes + 1):
        if not pending:
            break
        pass_workers = workers if pass_no == 1 else (1 if pass_no == retry_passes else min(workers, 2))
        print(f"  第 {pass_no}/{retry_passes} 轮: {len(pending)} 场，{pass_workers} 并发")
        retry_ids: list[str] = []
        pass_counts = {key: 0 for key in stats}
        with ThreadPoolExecutor(max_workers=pass_workers) as ex:
            futures = {
                ex.submit(_fetch_one, mid, pass_no, pass_no == retry_passes): mid
                for mid in pending
            }
            for i, f in enumerate(as_completed(futures)):
                mid = futures[f]
                try:
                    result = f.result()
                except Exception as exc:
                    logger.exception("欧赔线程异常 [%s]", mid)
                    result = {'status': 'internal_error', 'mid': mid, 'error': str(exc)}

                attempts[mid] = attempts.get(mid, 0) + 1
                status = result.get('status', 'internal_error')
                error = result.get('error', '')
                if error:
                    history[mid].append(f'第{pass_no}轮: {error}')

                # 网络失败、无效正文和解析失败都可能来自临时空响应、WAF 页面或
                # 被截断的 JS，因此进入下一轮。校验、保存和内部错误保留现场，
                # 不通过重复访问网站来掩盖。
                if status in retryable_statuses and pass_no < retry_passes:
                    retry_ids.append(mid)
                else:
                    final_results[mid] = result
                    pass_counts[status if status in pass_counts else 'internal_error'] += 1

                if (i + 1) % 25 == 0 or i + 1 == len(futures):
                    print(
                        f"    进度: {i + 1}/{len(futures)} "
                        f"成功:{pass_counts['success']} 无赔率:{pass_counts['no_odds']} "
                        f"待重试:{len(retry_ids)} 其他失败:"
                        f"{sum(pass_counts[k] for k in pass_counts if k not in ('success','no_odds','fetch_failed'))}"
                    )

        pending = retry_ids
        if pending and pass_no < retry_passes:
            delay = min(120.0, retry_cooldown * (2 ** (pass_no - 1)))
            print(
                f"  本轮 {len(pending)} 场可恢复失败（请求/无效正文/解析），"
                f"冷却 {delay:g} 秒后降低并发重试。"
            )
            if delay > 0:
                time.sleep(delay)

    # 理论上只会在异常中断时残留；仍明确归入请求失败。
    for mid in pending:
        final_results.setdefault(mid, {
            'status': 'fetch_failed', 'mid': mid,
            'error': '重试轮次结束后仍未取得响应',
        })

    log_rows = []
    for mid in match_ids:
        result = final_results.get(mid, {
            'status': 'internal_error', 'mid': mid,
            'error': '未生成最终结果',
        })
        status = result.get('status', 'internal_error')
        if status not in stats:
            status = 'internal_error'
        stats[status] += 1

        details = []
        if result.get('source_url'):
            details.append(f"source={result['source_url']}")
        if status == 'success':
            details.append(f"companies={result.get('count', 0)}")
            details.append(f"snapshots={result.get('snapshot_count', 0)}")
        if history.get(mid):
            details.append(' | '.join(history[mid]))
        elif result.get('error'):
            details.append(result['error'])
        log_rows.append((mid, 'odds_1x2', status, '; '.join(details)))

    try:
        record_fetch_results(log_rows)
    except Exception:
        logger.exception("批量写入欧赔抓取日志失败")

    recovered = sum(
        1 for mid, result in final_results.items()
        if result.get('status') == 'success' and attempts.get(mid, 0) > 1
    )
    source_counts = {}
    for result in final_results.values():
        url = result.get('source_url', '')
        if result.get('status') != 'success' or not url:
            continue
        host = url.split('/')[2] if '://' in url else url
        source_counts[host] = source_counts.get(host, 0) + 1

    print(f"  完成: 成功 {stats['success']}, 确实无赔率 {stats['no_odds']}, "
          f"请求失败 {stats['fetch_failed']}, 无效响应 {stats['invalid_response']}, "
          f"解析失败 {stats['parse_failed']}, 校验失败 {stats['validation_failed']}, "
          f"保存失败 {stats['database_failed']}, 内部错误 {stats['internal_error']}")
    if source_counts:
        print(f"  成功来源分布: {source_counts}")
    if recovered:
        print(f"  自动回收失败队列后恢复: {recovered} 场")
    print()

    failure_statuses = ['fetch_failed', 'invalid_response', 'parse_failed',
                        'validation_failed', 'database_failed', 'internal_error']
    failed = sum(stats[s] for s in failure_statuses)
    if failed:
        print("  自动多轮重试后仍失败的明细已写入 football.db 的 fetch_log。\n")
    return 1 if failed > 0 else 0


# ═══════════════════════════════════════════════════════════════
# 亚盘变化快照
# ═══════════════════════════════════════════════════════════════

def cmd_fetch_asian_change(match_ids: List[str] = None, max_matches: int = None) -> int:
    print("=" * 60)
    print("[亚盘变化快照]")
    print("=" * 60)
    if match_ids is None:
        match_ids = _get_upcoming_ids()
    if max_matches:
        match_ids = match_ids[:max_matches]
    success = fail = no_data = invalid = 0
    total = len(match_ids)
    if total == 0:
        print("  无未开始比赛，跳过\n")
        return 0
    print(f"  待抓取: {total} 场")

    # 批量预加载开赛时间
    kickoff_cache = _batch_load_kickoff_times(match_ids)

    def _fetch_one(mid: str) -> str:
        try:
            kickoff = kickoff_cache.get(mid, '')
            result = fetch_asian_change(mid, kickoff)
            if result.status == 'success' and result.data and result.data.snapshots:
                with db_lock:
                    save_odds_asian_change(result.data)
                return 'success'
            elif result.status == 'no_data':
                return 'no_data'
            elif result.status == 'invalid_response':
                return 'invalid_response'
            return 'failed'
        except Exception as e:
            logger.exception(f"亚盘抓取失败 [{mid}]")
            return 'failed'

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_VIP) as ex:
        futures = {ex.submit(_fetch_one, mid): mid for mid in match_ids}
        for i, f in enumerate(as_completed(futures)):
            try:
                status = f.result()
                if status == 'success':
                    success += 1
                elif status == 'no_data':
                    no_data += 1
                elif status == 'invalid_response':
                    invalid += 1
                else:
                    fail += 1
            except Exception:
                fail += 1
            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{total} (成功:{success} 无数据:{no_data} 无效:{invalid} 失败:{fail})")
    print(f"  完成: 成功 {success}, 无数据 {no_data}, 无效响应 {invalid}, 失败 {fail}\n")
    return 1 if fail > 0 else 0


# ═══════════════════════════════════════════════════════════════
# 大小球变化快照
# ═══════════════════════════════════════════════════════════════

def cmd_fetch_overdown_change(match_ids: List[str] = None, max_matches: int = None) -> int:
    print("=" * 60)
    print("[大小球变化快照]")
    print("=" * 60)
    if match_ids is None:
        match_ids = _get_upcoming_ids()
    if max_matches:
        match_ids = match_ids[:max_matches]
    success = fail = no_data = invalid = 0
    total = len(match_ids)
    if total == 0:
        print("  无未开始比赛，跳过\n")
        return 0
    print(f"  待抓取: {total} 场")

    # 批量预加载开赛时间
    kickoff_cache = _batch_load_kickoff_times(match_ids)

    def _fetch_one(mid: str) -> str:
        try:
            kickoff = kickoff_cache.get(mid, '')
            result = fetch_overdown_change(mid, kickoff)
            if result.status == 'success' and result.data and result.data.snapshots:
                with db_lock:
                    save_odds_overdown_change(result.data)
                return 'success'
            elif result.status == 'no_data':
                return 'no_data'
            elif result.status == 'invalid_response':
                return 'invalid_response'
            return 'failed'
        except Exception as e:
            logger.exception(f"大小球抓取失败 [{mid}]")
            return 'failed'

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_VIP) as ex:
        futures = {ex.submit(_fetch_one, mid): mid for mid in match_ids}
        for i, f in enumerate(as_completed(futures)):
            try:
                status = f.result()
                if status == 'success':
                    success += 1
                elif status == 'no_data':
                    no_data += 1
                elif status == 'invalid_response':
                    invalid += 1
                else:
                    fail += 1
            except Exception:
                fail += 1
            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{total} (成功:{success} 无数据:{no_data} 无效:{invalid} 失败:{fail})")
    print(f"  完成: 成功 {success}, 无数据 {no_data}, 无效响应 {invalid}, 失败 {fail}\n")
    return 1 if fail > 0 else 0


# ═══════════════════════════════════════════════════════════════
# 亚盘 + 大小球 合并抓取（一次访问同时抓变化快照 + 即时盘口）
# AsianOdds_n.aspx / OverDown_n.aspx 同页面包含两表：
#   - id="oddsDetail" → 变化快照
#   - id="odds"       → 即时盘口（初盘 + 即时盘）
# ═══════════════════════════════════════════════════════════════

def cmd_fetch_asian_and_overdown(match_ids: List[str] = None, max_matches: int = None) -> int:
    """
    亚盘+大小球在同一个线程池并行抓取。
    每场比赛每个页面只访问一次，同时解析变化快照和即时盘口并保存到两张表。
    vip.titan007.com 对 AsianOdds/OverDown 分别限流（各 ~2 req/s），
    合并后吞吐量翻倍（~4 req/s）。
    """
    print("=" * 60)
    print("[亚盘+大小球 合并抓取（变化快照 + 即时盘口）]")
    print("=" * 60)
    if match_ids is None:
        match_ids = _get_active_ids()
    if max_matches:
        match_ids = match_ids[:max_matches]
    total = len(match_ids)
    if total == 0:
        print("  无未开始或进行中比赛，跳过\n")
        return 0
    print(f"  待抓取: {total} 场（每场抓亚盘+大小球 2 个页面，每页一次抓取变化快照+即时盘口）")

    kickoff_cache = _batch_load_kickoff_times(match_ids)

    # 两类数据各自统计（每类同时含变化快照和即时盘口）
    stats = {
        'asian': {'success': 0, 'no_data': 0, 'invalid': 0, 'fail': 0},
        'overdown': {'success': 0, 'no_data': 0, 'invalid': 0, 'fail': 0},
    }

    def _fetch_one(mid: str) -> dict:
        """每场串行抓亚盘+大小球，每页面一次 fetch 同时解析两表"""
        kickoff = kickoff_cache.get(mid, '')
        result = {'asian': 'fail', 'overdown': 'fail'}

        # 亚盘（一次 fetch 同时拿变化快照 + 即时盘口）
        try:
            r = fetch_asian_combined(mid, kickoff)
            if r.status == 'success' and r.source_valid:
                # 保存变化快照
                if r.change_data and r.change_data.snapshots:
                    with db_lock:
                        save_odds_asian_change(r.change_data)
                # 保存即时盘口
                if r.current_data and r.current_data.companies:
                    with db_lock:
                        save_odds_asian_current(r.current_data)
                result['asian'] = 'success'
            elif r.status == 'no_data':
                # 即使变化快照为空，也保存即时盘口（如果有）
                if r.current_data and r.current_data.companies:
                    with db_lock:
                        save_odds_asian_current(r.current_data)
                result['asian'] = 'no_data'
            elif r.status == 'invalid_response':
                result['asian'] = 'invalid'
        except Exception:
            logger.exception(f"亚盘合并抓取失败 [{mid}]")

        # 大小球（一次 fetch 同时拿变化快照 + 即时盘口）
        try:
            r = fetch_overdown_combined(mid, kickoff)
            if r.status == 'success' and r.source_valid:
                if r.change_data and r.change_data.snapshots:
                    with db_lock:
                        save_odds_overdown_change(r.change_data)
                if r.current_data and r.current_data.companies:
                    with db_lock:
                        save_odds_overdown_current(r.current_data)
                result['overdown'] = 'success'
            elif r.status == 'no_data':
                if r.current_data and r.current_data.companies:
                    with db_lock:
                        save_odds_overdown_current(r.current_data)
                result['overdown'] = 'no_data'
            elif r.status == 'invalid_response':
                result['overdown'] = 'invalid'
        except Exception:
            logger.exception(f"大小球合并抓取失败 [{mid}]")

        return result

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_VIP) as ex:
        futures = {ex.submit(_fetch_one, mid): mid for mid in match_ids}
        for i, f in enumerate(as_completed(futures)):
            try:
                r = f.result()
                for key in ('asian', 'overdown'):
                    stats[key][r[key]] = stats[key].get(r[key], 0) + 1
            except Exception:
                stats['asian']['fail'] += 1
                stats['overdown']['fail'] += 1
            if (i + 1) % 10 == 0:
                a, o = stats['asian'], stats['overdown']
                print(f"  进度: {i+1}/{total} "
                      f"亚盘(成功:{a['success']} 无数据:{a['no_data']} 失败:{a['fail']}) "
                      f"大小球(成功:{o['success']} 无数据:{o['no_data']} 失败:{o['fail']})")

    a, o = stats['asian'], stats['overdown']
    print(f"  亚盘完成:   成功 {a['success']}, 无数据 {a['no_data']}, 无效 {a['invalid']}, 失败 {a['fail']}")
    print(f"  大小球完成: 成功 {o['success']}, 无数据 {o['no_data']}, 无效 {o['invalid']}, 失败 {o['fail']}\n")
    return 1 if (a['fail'] > 0 or o['fail'] > 0) else 0


# ═══════════════════════════════════════════════════════════════
# 分析数据
# ═══════════════════════════════════════════════════════════════

def cmd_fetch_analysis(match_ids: List[str] = None, max_matches: int = None) -> int:
    print("=" * 60)
    print("[分析数据]")
    print("=" * 60)
    if match_ids is None:
        match_ids = _get_active_ids()
    if max_matches:
        match_ids = match_ids[:max_matches]
    success = fail = 0
    total = len(match_ids)
    print(f"  待抓取: {total} 场")

    def _fetch_one(mid) -> bool:
        try:
            result = fetch_analysis(mid)
            if result.status == 'success' and result.data:
                with db_lock:
                    save_analysis(result.data)
                return True
            return False
        except Exception as e:
            logger.exception(f"分析数据抓取失败 [{mid}]")
            return False

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_fetch_one, mid): mid for mid in match_ids}
        for i, f in enumerate(as_completed(futures)):
            try:
                if f.result():
                    success += 1
                else:
                    fail += 1
            except Exception:
                fail += 1
            if (i + 1) % 10 == 0:
                print(f"  进度: {i+1}/{total} (成功:{success} 失败:{fail})")
    print(f"  完成: 成功 {success}, 失败 {fail}\n")
    return 1 if fail > 0 else 0


# ═══════════════════════════════════════════════════════════════
# 统计
# ═══════════════════════════════════════════════════════════════

def cmd_audit(json_path: str | None = None) -> int:
    report = audit_database(DB_PATH)
    print(format_audit_report(report))
    if json_path:
        write_audit_json(report, json_path)
        print(f"\n  JSON 审计结果已写入: {json_path}")

    severe = (
        report.get('integrity_check') != 'ok'
        or report.get('foreign_key_violations', 0) > 0
        or any(report.get('duplicate_extra_rows', {}).values())
        or any(report.get('orphan_rows', {}).values())
        or any(report.get('conversion_errors', {}).values())
    )
    return 1 if severe else 0


def cmd_stats() -> int:
    stats = get_fetch_stats()
    print("=" * 30)
    print("  数据库统计")
    print("=" * 30)
    print(f"  比赛总数:              {stats['total_matches']}")
    print(f"  欧赔(1x2):             {stats['odds_1x2_count']} 场")
    print(f"  欧赔变化快照:          {stats.get('odds_1x2_change_count', 0)} 场")
    print(f"  亚盘变化快照:          {stats.get('odds_asian_change_count', 0)} 场")
    print(f"  大小球变化快照:        {stats.get('odds_overdown_change_count', 0)} 场")
    print(f"  亚盘即时盘口:          {stats.get('odds_asian_current_count', 0)} 场")
    print(f"  大小球即时盘口:        {stats.get('odds_overdown_current_count', 0)} 场")
    print(f"  分析数据:              {stats['analysis_count']} 场")
    return 0


def _retry_unresolved_odds_after_pipeline(match_ids: List[str], max_matches: int = None) -> int:
    """
    --all 的尾部自动补抓。

    亚盘、大小球和分析阶段本身会形成较长自然冷却窗口；完成后再次读取 fetch_log，
    只回收本次活动集合中仍为请求失败、无效正文或解析失败的欧赔，不要求用户另跑命令。
    """
    target = set(match_ids or [])
    retry_ids = [
        mid for mid in get_failed_fetch_ids('odds_1x2', retryable_only=True)
        if mid in target
    ]
    if max_matches:
        retry_ids = retry_ids[:max_matches]
    if not retry_ids:
        print("[欧赔尾部自动补抓] 无剩余可重试场次。\n")
        return 0

    print("=" * 60)
    print("[欧赔尾部自动补抓]")
    print("=" * 60)
    print(
        f"  亚盘/大小球/分析完成后仍有 {len(retry_ids)} 场欧赔可恢复失败，"
        "现在自动再次回收。"
    )
    return cmd_fetch_odds_1x2(match_ids=retry_ids, max_matches=None)


# ═══════════════════════════════════════════════════════════════
# 入口 — 含跨进程文件锁
# ═══════════════════════════════════════════════════════════════

def _run(args) -> int:
    """实际执行逻辑，在文件锁保护下运行"""
    init_db()

    cmds = [args.matches, args.odds, getattr(args, 'odds_asian_change'),
            getattr(args, 'odds_overdown_change'),
            getattr(args, 'odds_asian_overdown', False),
            args.analysis,
            args.all, args.stats, args.audit_db, args.refresh_odds, getattr(args, 'retry_failed_odds', False) is True]
    if not any(cmds):
        args.matches = True

    if args.audit_db:
        return cmd_audit(args.audit_json)

    if args.stats:
        return cmd_stats()

    if args.refresh_odds:
        all_ids = _get_active_ids()
        print(f'将刷新 {len(all_ids)} 场未开始或进行中比赛的欧赔')
        return cmd_fetch_odds_1x2(match_ids=all_ids, max_matches=args.limit)

    if getattr(args, 'retry_failed_odds', False) is True:
        failed_ids = get_failed_fetch_ids('odds_1x2')
        if failed_ids:
            print(f'将重试 {len(failed_ids)} 场上次仍失败的欧赔')
        else:
            failed_ids = get_match_ids_without_odds()
            print(
                'fetch_log 中没有新版失败记录；改为重试数据库中 '
                f'{len(failed_ids)} 场尚无欧赔的活动比赛。'
            )
        return cmd_fetch_odds_1x2(match_ids=failed_ids, max_matches=args.limit)

    if getattr(args, 'odds_asian_change', False):
        return cmd_fetch_asian_change(max_matches=args.limit)

    if getattr(args, 'odds_overdown_change', False):
        return cmd_fetch_overdown_change(max_matches=args.limit)

    if getattr(args, 'odds_asian_overdown', False):
        return cmd_fetch_asian_and_overdown(max_matches=args.limit)

    if args.all:
        # 比赛列表决定后续任务的比赛集合。列表抓取失败时继续执行会使用数据库中的
        # 旧窗口，产生“本次全量抓取成功但实际抓的是旧比赛”的隐蔽数据错误，因此
        # 默认立即终止；其他子任务失败仍继续，便于尽量完成可用部分。
        fallback_match_ids = None
        current_active_ids: List[str] = []
        include_finished = getattr(args, 'include_finished', False) is True
        matches_ret = cmd_fetch_matches(
            prune_missing=args.prune_missing,
            match_list_file=getattr(args, 'match_list_file', None),
            active_only=not include_finished,
            purge_inactive=not include_finished,
            captured_match_ids=current_active_ids,
        )
        fresh_list_updated = matches_ret == 0
        if matches_ret:
            if getattr(args, 'use_existing_matches', False) is not True:
                print("  已终止 --all：比赛列表未更新，未使用旧数据库窗口继续抓取。")
                print("  可使用 --match-list-file 导入浏览器保存的 bfdata/赛程页，")
                print("  或明确加 --use-existing-matches 继续处理数据库现有活动比赛。")
                return matches_ret
            existing = _get_non_finished_ids()
            if not existing:
                print("  --use-existing-matches 无法继续：数据库中没有未开始或进行中的比赛。")
                return matches_ret
            fallback_match_ids = existing
            print(f"  警告: 比赛列表未更新；按显式选项使用数据库现有 {len(existing)} 场活动比赛继续。")
        else:
            fallback_match_ids = current_active_ids
            print(f"  后续欧赔、亚盘、大小球和分析统一使用 {len(fallback_match_ids)} 场活动比赛 ID。")

        exit_code = 0
        time.sleep(BATCH_DELAY)

        odds_ret = cmd_fetch_odds_1x2(match_ids=fallback_match_ids, max_matches=args.limit)
        if odds_ret:
            logger.debug("欧赔首阶段仍有失败，继续执行后续任务并在流水线尾部自动补抓")
        time.sleep(BATCH_DELAY)

        for fn in [
            lambda: cmd_fetch_asian_and_overdown(match_ids=fallback_match_ids, max_matches=args.limit),
            lambda: cmd_fetch_analysis(match_ids=fallback_match_ids, max_matches=args.limit),
        ]:
            ret = fn()
            if ret:
                logger.debug(f"子任务返回退出码 {ret}，继续执行后续任务")
                exit_code = 1
            time.sleep(BATCH_DELAY)

        # 不要求用户另跑 --retry-failed-odds。利用后续页面抓取耗时作为自然冷却，
        # 自动回收欧赔中的请求失败、无效响应和临时解析失败。
        _retry_unresolved_odds_after_pipeline(fallback_match_ids, max_matches=args.limit)
        remaining_odds_failures = {
            mid for mid in get_failed_fetch_ids('odds_1x2')
            if mid in set(fallback_match_ids)
        }
        if remaining_odds_failures:
            print(f"  欧赔最终仍有 {len(remaining_odds_failures)} 场失败，详见 fetch_log。")
            exit_code = 1
        elif odds_ret:
            print("  欧赔首阶段失败已在流水线尾部全部恢复。")

        if fresh_list_updated and not include_finished and not _verify_active_scope(fallback_match_ids):
            exit_code = 1
        return exit_code

    if args.matches:
        return cmd_fetch_matches(
            prune_missing=args.prune_missing,
            match_list_file=getattr(args, 'match_list_file', None),
            active_only=not (getattr(args, 'include_finished', False) is True),
            purge_inactive=False,
        )
    if args.odds:
        return cmd_fetch_odds_1x2(max_matches=args.limit)
    if args.analysis:
        return cmd_fetch_analysis(max_matches=args.limit)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description='足球数据抓取工具 — 从 titan007.com 抓取数据',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  python main.py                              # 抓取比赛列表
  python main.py --odds                       # 抓取欧赔
  python main.py --odds-asian-change          # 抓取亚盘变化快照
  python main.py --odds-overdown-change       # 抓取大小球变化快照
  python main.py --odds-asian-overdown        # 合并抓取亚盘+大小球（变化快照+即时盘口，单次访问）
  python main.py --analysis                   # 抓取分析数据
  python main.py --all                        # 仅抓未开始+进行中，并同步临时库
  python main.py --all --match-list-file bfdata_ut.js
                                             # 从浏览器保存的比赛列表继续全量抓取
  python main.py --all --use-existing-matches
                                             # 网络完全不可达时显式使用数据库旧窗口
  python main.py --stats                      # 查看统计
  python main.py --audit-db                   # 只读深度审计数据库
  python main.py --limit 20                   # 限制数量
  FOOTBALL_DB_PATH=/path/to/db python main.py --stats  # 自定义数据库路径
        '''
    )
    parser.add_argument('--matches', action='store_true', help='抓取比赛列表')
    parser.add_argument('--odds', action='store_true', help='抓取欧赔')
    parser.add_argument('--odds-asian-change', action='store_true', help='抓取亚盘变化快照')
    parser.add_argument('--odds-overdown-change', action='store_true', help='抓取大小球变化快照')
    parser.add_argument('--odds-asian-overdown', action='store_true',
                        help='合并抓取亚盘+大小球（推荐：每页面一次访问，同时抓变化快照+即时盘口）')
    parser.add_argument('--analysis', action='store_true', help='抓取分析数据')
    parser.add_argument('--all', action='store_true',
                        help='抓取未开始+进行中比赛，并让各赔率阶段使用同一比赛ID集合')
    parser.add_argument('--stats', action='store_true', help='查看数据库统计')
    parser.add_argument('--audit-db', action='store_true', help='只读审计数据库完整性、重复、转换和赔率一致性')
    parser.add_argument('--audit-json', default=None, help='配合 --audit-db 输出 JSON 报告路径')
    parser.add_argument('--limit', type=int, default=None, help='限制数量')
    parser.add_argument('--days-ahead', type=int, default=1,
                        help='已弃用：比赛列表始终只按 oldIndexall.aspx 窗口抓取（当日全天+次日凌晨），此参数不再生效')
    parser.add_argument('--static-running-window', type=int, default=210,
                        help='静态Next页中开赛后仍视作可能进行中的分钟数；默认210')
    parser.add_argument('--refresh-odds', action='store_true', help='刷新所有未开始或进行中比赛的欧赔')
    parser.add_argument('--retry-failed-odds', action='store_true',
                        help='仅重试 fetch_log 中上次仍失败的活动比赛欧赔')
    parser.add_argument('--odds-workers', type=int, default=3,
                        help='欧赔并发数，默认3，建议不要超过4')
    parser.add_argument('--odds-min-interval', type=float, default=0.50,
                        help='所有欧赔线程共享的最小请求启动间隔秒数，默认0.50')
    parser.add_argument('--odds-retry-passes', type=int, default=3,
                        help='欧赔请求失败、无效正文和解析失败的自动抓取轮数，默认3')
    parser.add_argument('--odds-retry-cooldown', type=float, default=10.0,
                        help='欧赔失败重试基础冷却秒数，后续轮次指数增加；默认10')
    parser.add_argument('--include-finished', action='store_true',
                        help='保留旧行为：比赛列表和 --all 包含完场/异常状态，且不自动清理临时库')
    parser.add_argument('--prune-missing', action='store_true',
                        help='危险选项：删除不在本次比赛列表窗口中的历史比赛及关联数据')
    parser.add_argument('--match-list-file', action='append', default=None,
                        help='从本地 bfdata JS 或静态 Next/Over HTML 文件导入；可重复指定多个文件')
    parser.add_argument('--match-list-url', action='append', default=None,
                        help='额外比赛列表脚本/镜像 URL；可重复指定，优先于内置来源')
    parser.add_argument('--proxy', default=None,
                        help='HTTP/HTTPS 代理，例如 http://127.0.0.1:7890；同时供 curl 降级使用')
    parser.add_argument('--use-existing-matches', action='store_true',
                        help='仅配合 --all：所有比赛列表来源失败时，明确允许继续处理数据库现有活动比赛')

    args = parser.parse_args()

    os.environ['FOOTBALL_STATIC_RUNNING_WINDOW_MINUTES'] = str(
        max(60, min(args.static_running_window, 360))
    )

    os.environ['FOOTBALL_ODDS_WORKERS'] = str(max(1, min(args.odds_workers, 6)))
    os.environ['FOOTBALL_ODDS_MIN_INTERVAL'] = str(max(0.10, min(args.odds_min_interval, 5.0)))
    os.environ['FOOTBALL_ODDS_RETRY_PASSES'] = str(max(1, min(args.odds_retry_passes, 6)))
    os.environ['FOOTBALL_ODDS_RETRY_COOLDOWN'] = str(max(0.0, min(args.odds_retry_cooldown, 120.0)))

    if args.proxy:
        os.environ['HTTP_PROXY'] = args.proxy
        os.environ['HTTPS_PROXY'] = args.proxy
        os.environ['http_proxy'] = args.proxy
        os.environ['https_proxy'] = args.proxy
    if args.match_list_url:
        existing = os.getenv('FOOTBALL_MATCH_LIST_URLS', '')
        merged = list(args.match_list_url)
        if existing:
            merged.append(existing)
        os.environ['FOOTBALL_MATCH_LIST_URLS'] = ';'.join(merged)

    # ═══════════════════════════════════════════════════════════
    # 跨进程文件锁 — 绑定绝对数据库路径
    # 在 init_db 之前获得锁，确保第二个进程不会初始化数据库
    # ═══════════════════════════════════════════════════════════
    lock = FileLock(str(LOCK_PATH), timeout=0)
    try:
        with lock:
            return _run(args)
    except Timeout:
        logger.error("已有足球爬虫任务正在运行，本次任务未执行。 (锁文件: %s)", LOCK_PATH)
        print("错误: 已有足球爬虫任务正在运行，本次任务未执行。")
        return 2


if __name__ == '__main__':
    sys.exit(main())
