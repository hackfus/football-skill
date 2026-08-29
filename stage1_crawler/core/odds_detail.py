"""
足球分析工具 - 欧赔详情与历史快照解析器
数据源:
  欧赔: 1x2d.titan007.com/{match_id}.js (JS 数据文件)

同一份 JS 中：
- game       = 每家公司的初盘/即时盘
- gameDetail = 每家公司的历史赔率快照
"""
import hashlib
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional
from .fetcher import fetch, FetchError, close_all_connections

# ── URL 常量 ──
# 移动端当前页面和近期用户脚本使用 txt.titan007.com/1x2/{id}.js；
# 桌面欧赔页仍使用 1x2d.titan007.com/{id}.js。两者目前采用同一套
# game/gameDetail 变量格式，按顺序切换可以避免单一域名限流导致整场缺失。
ODDS_1X2_SOURCES = (
    (
        'txt',
        'https://txt.titan007.com/1x2/{match_id}.js',
        'https://m.titan007.com/analy/Analysis/{match_id}',
    ),
    (
        'desktop',
        'https://1x2d.titan007.com/{match_id}.js',
        'https://1x2.titan007.com/Oddslist/{match_id}_2.htm',
    ),
)
# 向后兼容外部引用。
ODDS_1X2_JS_URL = ODDS_1X2_SOURCES[1][1]

# 所有欧赔线程共享一个启动速率限制器。原实现 6 并发在约 68 秒内完成
# 580 个成功响应，容易触发连接重置；默认控制为约 2 次请求/秒。
_rate_lock = threading.Lock()
_next_request_at = 0.0


def _source_definitions() -> list[tuple[str, str, str]]:
    """返回可配置的欧赔来源列表。"""
    custom = os.getenv('FOOTBALL_ODDS_1X2_URLS', '').strip()
    if not custom:
        return list(ODDS_1X2_SOURCES)
    result = []
    for i, template in enumerate(part.strip() for part in custom.split(';') if part.strip()):
        if '{match_id}' not in template:
            continue
        result.append((f'custom_{i + 1}', template, 'https://1x2.titan007.com/'))
    return result or list(ODDS_1X2_SOURCES)


def _wait_for_request_slot() -> None:
    """跨线程平滑欧赔请求启动时间，避免并发突发。"""
    global _next_request_at
    try:
        interval = float(os.getenv('FOOTBALL_ODDS_MIN_INTERVAL', '0.50'))
    except ValueError:
        interval = 0.50
    try:
        jitter = float(os.getenv('FOOTBALL_ODDS_INTERVAL_JITTER', '0.12'))
    except ValueError:
        jitter = 0.12
    interval = max(0.10, min(interval, 5.0))
    jitter = max(0.0, min(jitter, 2.0))

    now = time.monotonic()
    with _rate_lock:
        target = max(now, _next_request_at)
        _next_request_at = target + interval + random.uniform(0.0, jitter)
    delay = target - now
    if delay > 0:
        time.sleep(delay)

# 有效JS页面的关键标记
_VALID_JS_MARKERS = [
    'var game=Array', 'var game = Array',
    'var hometeam_cn=', 'var guestteam_cn=',
    'var gameDetail=Array', 'var gameDetail = Array',
]

# gameDetail 时间跨年判断阈值
_CROSS_YEAR_THRESHOLD = timedelta(days=60)


# ═══════════════════════════════════════════════════════════════
# 抓取结果状态
# ═══════════════════════════════════════════════════════════════

SUCCESS = "success"
NO_DATA = "no_data"
FAILED = "failed"
INVALID_RESPONSE = "invalid_response"
PARSE_FAILED = "parse_failed"
INTERNAL_ERROR = "internal_error"


@dataclass
class Odds1x2Company:
    company_name: str = ''
    company_id: str = ''
    init_home_win: float = 0.0
    init_draw: float = 0.0
    init_away_win: float = 0.0
    init_home_prob: float = 0.0
    init_draw_prob: float = 0.0
    init_away_prob: float = 0.0
    init_return_rate: float = 0.0
    live_home_win: float = 0.0
    live_draw: float = 0.0
    live_away_win: float = 0.0
    live_home_prob: float = 0.0
    live_draw_prob: float = 0.0
    live_away_prob: float = 0.0
    live_return_rate: float = 0.0
    kelly_home: float = 0.0
    kelly_draw: float = 0.0
    kelly_away: float = 0.0
    change_time: str = ''
    is_mainstream: bool = False


@dataclass
class Odds1x2Snapshot:
    """单家公司在一个时间点的欧赔快照。"""
    company_id: str = ''
    company_name: str = ''
    change_time: str = ''
    event_time: str = ''
    minutes_to_kickoff: Optional[int] = None
    is_pre_match: int = 1
    home_win: float = 0.0
    draw: float = 0.0
    away_win: float = 0.0
    home_prob: float = 0.0
    draw_prob: float = 0.0
    away_prob: float = 0.0
    return_rate: float = 0.0
    source_year: Optional[int] = None
    raw_data: str = ''


@dataclass
class Odds1x2Data:
    match_id: str = ''
    league_name: str = ''
    home_team: str = ''
    away_team: str = ''
    match_datetime: str = ''
    companies: List[Odds1x2Company] = field(default_factory=list)
    snapshots: List[Odds1x2Snapshot] = field(default_factory=list)
    source_url: str = ''
    source_raw: str = ''
    # 区分数组不存在和数组存在但为空，避免截断正文被误判成确实无赔率。
    companies_present: bool = False
    snapshots_present: bool = False


@dataclass
class FetchResult:
    """结构化抓取结果"""
    status: str = FAILED
    data: Optional[Odds1x2Data] = None
    errors: list[str] = field(default_factory=list)
    parsed_count: int = 0
    expected_count: int | None = None
    source_valid: bool = False


def _response_preview(js: str, limit: int = 120) -> str:
    """生成可安全写入日志的响应摘要，不保存整页 HTML。"""
    text = (js or '').replace('\r', ' ').replace('\n', ' ').strip()
    text = re.sub(r'\s+', ' ', text)
    return text[:limit]


def _classify_js_response(js: str) -> str:
    """
    对 HTTP 200 正文做语义分类。

    返回值：valid / empty / missing / challenge / html / unknown。
    空正文和明确的“无文件/无数据”占位属于确定性无赔率候选；验证码、WAF、
    HTML 错误页及未知非空正文仍需重试，不能误判成无赔率。
    """
    if js is None:
        return 'empty'
    stripped = js.lstrip('\ufeff').strip()
    if not stripped:
        return 'empty'

    lowered = stripped.lower()
    if any(marker.lower() in lowered for marker in _VALID_JS_MARKERS):
        return 'valid'
    # 兼容可选 var、new Array 和不一致空格。
    if re.search(r'\bgame\s*=\s*(?:new\s+)?array\s*\(', stripped, re.I):
        return 'valid'
    if re.search(r'\bmatchtime\s*=\s*["\']', stripped, re.I):
        return 'valid'

    challenge_markers = (
        '验证码', '请输入验证码', 'captcha', 'access denied',
        'too many requests', 'rate limit', 'cloudflare', '系统维护',
        'service unavailable', 'temporarily unavailable',
    )
    if any(marker in lowered for marker in challenge_markers):
        return 'challenge'
    if '<!doctype html' in lowered or '<html' in lowered or '<body' in lowered:
        return 'html'

    compact = re.sub(r'\s+', '', lowered).strip(';')
    missing_values = {
        '404', '404notfound', 'notfound', 'null', 'undefined', '[]', '{}',
        'nodata', 'noodds', '暂无数据', '暂无赔率', '没有公司开盘',
    }
    if compact in missing_values:
        return 'missing'
    if len(stripped) <= 80 and any(token in lowered for token in (
        '404', 'not found', 'no data', 'no odds', '暂无数据', '暂无赔率',
    )):
        return 'missing'
    return 'unknown'


def _is_valid_js_response(js: str) -> bool:
    """向后兼容的布尔校验接口。"""
    return _classify_js_response(js) == 'valid'


def fetch_odds_1x2(
    match_id: str,
    allow_curl_fallback: bool = False,
    attempt_no: int = 1,
) -> FetchResult:
    """
    从多个独立域名抓取欧赔当前值和历史快照。

    批次级重试由 main.py 管理。重试轮次会轮换来源顺序、禁用缓存，并在最终
    轮使用新连接，避免同一个 CDN 节点或失效 keep-alive 被连续命中。
    """
    errors: list[str] = []
    valid_no_data: Optional[Odds1x2Data] = None
    saw_invalid = False
    saw_parse_error = False
    deterministic_missing = 0
    sources = _source_definitions()
    attempt_no = max(1, int(attempt_no or 1))
    if len(sources) > 1:
        offset = (attempt_no - 1) % len(sources)
        sources = sources[offset:] + sources[:offset]

    if attempt_no > 1:
        # 线程级连接池可能仍指向上一轮返回异常正文的边缘节点；重试时强制重建。
        close_all_connections()

    request_headers = {
        'Accept': 'application/javascript,text/javascript,*/*;q=0.8',
        'Cache-Control': 'no-cache',
        'Pragma': 'no-cache',
    }
    if attempt_no > 1:
        request_headers['Connection'] = 'close'

    for index, (source_name, template, referer_template) in enumerate(sources):
        url = template.format(match_id=match_id)
        separator = '&' if '?' in url else '?'
        url = f'{url}{separator}r={int(time.time() * 1000)}_{attempt_no}_{index}'
        referer = referer_template.format(match_id=match_id)
        _wait_for_request_slot()
        try:
            js = fetch(
                url,
                referer=referer,
                retries=1,
                headers=request_headers,
                allow_curl_fallback=allow_curl_fallback,
            )
        except FetchError as exc:
            message = str(exc)
            errors.append(f'{source_name}: {message}')
            if 'HTTP 404 ' in message or 'HTTP 410 ' in message:
                deterministic_missing += 1
            continue

        response_kind = _classify_js_response(js)
        if response_kind not in {'valid', 'empty', 'missing'} and allow_curl_fallback:
            # Python TLS/HTTP 栈可能拿到边缘节点的挑战页；最终轮低并发时再用
            # 系统 curl 独立请求一次。只有正文语义改善时才替换原响应。
            try:
                _wait_for_request_slot()
                curl_js = fetch(
                    url,
                    referer=referer,
                    retries=1,
                    headers=request_headers,
                    allow_curl_fallback=False,
                    force_curl=True,
                )
                curl_kind = _classify_js_response(curl_js)
                errors.append(
                    f'{source_name}: curl复核 kind={curl_kind}, len={len(curl_js or "")}'
                )
                if curl_kind in {'valid', 'empty', 'missing'}:
                    js = curl_js
                    response_kind = curl_kind
            except FetchError as exc:
                errors.append(f'{source_name}: curl复核失败: {exc}')

        if response_kind in {'empty', 'missing'}:
            deterministic_missing += 1
            digest = hashlib.sha256((js or '').encode('utf-8', errors='replace')).hexdigest()[:12]
            errors.append(
                f'{source_name}: HTTP 200但无赔率正文 '
                f'(kind={response_kind}, len={len(js or "")}, sha256={digest})'
            )
            continue
        if response_kind != 'valid':
            saw_invalid = True
            digest = hashlib.sha256((js or '').encode('utf-8', errors='replace')).hexdigest()[:12]
            preview = _response_preview(js)
            errors.append(
                f'{source_name}: JS响应无效 '
                f'(kind={response_kind}, len={len(js or "")}, sha256={digest}, preview={preview!r})'
            )
            # 不复用刚返回异常正文的连接。
            close_all_connections()
            continue

        try:
            data = parse_odds_1x2_js(match_id, js)
            data.source_url = url
            data.source_raw = js
        except Exception as exc:
            saw_parse_error = True
            errors.append(f'{source_name}: 解析失败: {exc}')
            close_all_connections()
            continue

        if data.companies:
            return FetchResult(
                status=SUCCESS, data=data, errors=errors,
                parsed_count=len(data.companies), source_valid=True,
            )

        if data.companies_present:
            # game 数组真实存在但为空，才可以作为“确实无赔率”的证据。
            valid_no_data = data
            errors.append(f'{source_name}: 有效JS且game数组为空')
        else:
            saw_parse_error = True
            errors.append(f'{source_name}: 正文缺少game数组，可能响应被截断')

    if valid_no_data is not None:
        return FetchResult(
            status=NO_DATA, data=valid_no_data, errors=errors,
            parsed_count=0, source_valid=True,
        )
    if sources and deterministic_missing == len(sources):
        return FetchResult(
            status=NO_DATA, errors=errors, parsed_count=0, source_valid=True,
        )
    if saw_parse_error:
        return FetchResult(status=PARSE_FAILED, errors=errors, source_valid=True)
    if saw_invalid:
        return FetchResult(status=INVALID_RESPONSE, errors=errors, source_valid=False)
    return FetchResult(status=FAILED, errors=errors, source_valid=False)


def parse_odds_1x2_js(match_id: str, js: str) -> Odds1x2Data:
    """解析一份 1x2 JS，同时提取当前欧赔和 gameDetail 历史快照。"""
    data = Odds1x2Data(match_id=match_id)
    data.home_team = _extract_js_var(js, 'hometeam_cn')
    data.away_team = _extract_js_var(js, 'guestteam_cn')
    data.league_name = _extract_js_var(js, 'matchname_cn')

    match_dt = _extract_match_datetime(js)
    if match_dt:
        data.match_datetime = match_dt.strftime('%Y-%m-%d %H:%M:%S')

    company_by_id: dict[str, str] = {}
    game_body = _extract_array_body(js, 'game')
    data.companies_present = game_body is not None
    if game_body is not None:
        for entry in _extract_array_entries(game_body):
            fields = entry.split('|')
            if len(fields) < 21:
                continue
            company = Odds1x2Company()
            company.company_id = fields[1].strip() if len(fields) > 1 else ''
            # 现有桌面 JS 的详细公司名通常在 21；兼容旧格式回退到 2。
            company.company_name = (
                fields[21].strip() if len(fields) > 21 and fields[21].strip()
                else (fields[2].strip() if len(fields) > 2 else '')
            )
            company.init_home_win = _sf(fields[3])
            company.init_draw = _sf(fields[4])
            company.init_away_win = _sf(fields[5])
            company.init_home_prob = _sf(fields[6])
            company.init_draw_prob = _sf(fields[7])
            company.init_away_prob = _sf(fields[8])
            company.init_return_rate = _sf(fields[9])
            company.live_home_win = _sf(fields[10])
            company.live_draw = _sf(fields[11])
            company.live_away_win = _sf(fields[12])
            company.live_home_prob = _sf(fields[13])
            company.live_draw_prob = _sf(fields[14])
            company.live_away_prob = _sf(fields[15])
            company.live_return_rate = _sf(fields[16])
            company.kelly_home = _sf(fields[17])
            company.kelly_draw = _sf(fields[18])
            company.kelly_away = _sf(fields[19])
            company.change_time = fields[20].strip() if len(fields) > 20 else ''
            company.is_mainstream = fields[22].strip() == '1' if len(fields) > 22 else False
            data.companies.append(company)
            if company.company_id:
                company_by_id[company.company_id] = company.company_name

    detail_body = _extract_array_body(js, 'gameDetail')
    if detail_body is not None:
        data.snapshots = _parse_game_detail(detail_body, company_by_id, match_dt)
        # 空数组可以安全清空旧记录；非空数组却一条都没解析到时视为结构异常，保护旧快照。
        data.snapshots_present = (not detail_body.strip()) or bool(data.snapshots)

    return data


def _parse_game_detail(
    detail_body: str,
    company_by_id: dict[str, str],
    match_dt: Optional[datetime],
) -> List[Odds1x2Snapshot]:
    snapshots: List[Odds1x2Snapshot] = []
    seen: set[tuple] = set()
    for company_block in _extract_array_entries(detail_body):
        if '^' not in company_block:
            continue
        company_id, entries_text = company_block.split('^', 1)
        company_id = company_id.strip()
        company_name = company_by_id.get(company_id, f'company_{company_id}' if company_id else '未知公司')

        for raw_entry in entries_text.split(';'):
            raw_entry = raw_entry.strip()
            if not raw_entry:
                continue
            fields = raw_entry.split('|')
            if len(fields) < 4:
                continue

            home_win = _sf_optional(fields[0])
            draw = _sf_optional(fields[1])
            away_win = _sf_optional(fields[2])
            change_time = fields[3].strip()
            if not change_time or not all(v is not None and v > 0 for v in (home_win, draw, away_win)):
                continue

            # 原站偶尔会在 gameDetail 中重复输出完全相同的记录。
            # 在解析层去重，避免重复快照进入数据库。
            dedupe_key = (company_id, change_time, home_win, draw, away_win)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            source_year = _safe_int(fields[7]) if len(fields) >= 8 else None
            event_dt = _resolve_snapshot_datetime(change_time, source_year, match_dt)
            event_time = event_dt.strftime('%Y-%m-%d %H:%M:%S') if event_dt else ''
            minutes_to_kickoff = None
            is_pre_match = 1
            if event_dt and match_dt:
                minutes_to_kickoff = int((match_dt - event_dt).total_seconds() // 60)
                is_pre_match = 1 if event_dt <= match_dt else 0

            return_rate, home_prob, draw_prob, away_prob = _calc_probability_metrics(
                home_win, draw, away_win
            )
            snapshots.append(Odds1x2Snapshot(
                company_id=company_id,
                company_name=company_name,
                change_time=change_time,
                event_time=event_time,
                minutes_to_kickoff=minutes_to_kickoff,
                is_pre_match=is_pre_match,
                home_win=home_win,
                draw=draw,
                away_win=away_win,
                home_prob=home_prob,
                draw_prob=draw_prob,
                away_prob=away_prob,
                return_rate=return_rate,
                source_year=source_year,
                raw_data=raw_entry,
            ))
    return snapshots


# ── 辅助 ──

def _extract_js_var(js: str, var_name: str) -> str:
    m = re.search(rf'var\s+{re.escape(var_name)}\s*=\s*"([^"]*)"', js)
    return m.group(1) if m else ''


def _extract_array_body(js: str, var_name: str) -> Optional[str]:
    m = re.search(
        rf'(?:var\s+)?{re.escape(var_name)}\s*=\s*(?:new\s+)?Array\((.*?)\)\s*;',
        js,
        re.DOTALL | re.IGNORECASE,
    )
    return m.group(1) if m else None


def _extract_array_entries(body: str) -> List[str]:
    """提取 JS Array 中的双引号字符串，兼容常见反斜杠转义。"""
    entries = []
    for m in re.finditer(r'"((?:\\.|[^"\\])*)"', body, re.DOTALL):
        value = m.group(1)
        value = value.replace(r'\"', '"').replace(r'\\', '\\')
        entries.append(value)
    return entries


def _extract_match_datetime(js: str) -> Optional[datetime]:
    """
    解析 MatchTime。Titan007 该字段按来源时间保存，页面脚本通常加 8 小时转为北京时间。
    格式示例：2025,11-1,26,20,13,14。
    """
    m = re.search(r'\bMatchTime\s*=\s*"([^"]+)"', js)
    if not m:
        return None
    parts = [p.strip() for p in m.group(1).split(',')]
    if len(parts) < 5:
        return None
    try:
        year = int(parts[0])
        month = int(parts[1].split('-')[0])
        day = int(parts[2])
        hour = int(parts[3])
        minute = int(parts[4])
        second = int(parts[5]) if len(parts) > 5 else 0
        return datetime(year, month, day, hour, minute, second) + timedelta(hours=8)
    except (TypeError, ValueError):
        return None


def _resolve_snapshot_datetime(
    change_time: str,
    source_year: Optional[int],
    match_dt: Optional[datetime],
) -> Optional[datetime]:
    m = re.fullmatch(r'\s*(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{2})\s*', change_time)
    if not m:
        return None
    month, day, hour, minute = map(int, m.groups())
    year = source_year or (match_dt.year if match_dt else datetime.now().year)
    try:
        candidate = datetime(year, month, day, hour, minute)
    except ValueError:
        return None

    if source_year is None and match_dt:
        if candidate - match_dt > _CROSS_YEAR_THRESHOLD:
            try:
                candidate = candidate.replace(year=year - 1)
            except ValueError:
                return None
        elif match_dt - candidate > _CROSS_YEAR_THRESHOLD:
            try:
                candidate = candidate.replace(year=year + 1)
            except ValueError:
                return None
    return candidate


def _calc_probability_metrics(home: float, draw: float, away: float) -> tuple[float, float, float, float]:
    inverse_sum = (1.0 / home) + (1.0 / draw) + (1.0 / away)
    if inverse_sum <= 0:
        return 0.0, 0.0, 0.0, 0.0
    return_rate = 100.0 / inverse_sum
    home_prob = (1.0 / home) / inverse_sum * 100.0
    draw_prob = (1.0 / draw) / inverse_sum * 100.0
    away_prob = (1.0 / away) / inverse_sum * 100.0
    return return_rate, home_prob, draw_prob, away_prob


def _sf(val: str) -> float:
    try:
        return float(val) if val else 0.0
    except (ValueError, TypeError):
        return 0.0


def _sf_optional(val: str) -> Optional[float]:
    try:
        return float(val) if val not in ('', None) else None
    except (ValueError, TypeError):
        return None


def _safe_int(val: str) -> Optional[int]:
    try:
        return int(val)
    except (ValueError, TypeError):
        return None
