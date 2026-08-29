"""
足球分析工具 - 亚盘(让球) + 大小球赔率解析器
数据源:
  亚盘:  https://vip.titan007.com/AsianOdds_n.aspx?id={match_id}&l=0
  大小球: https://vip.titan007.com/OverDown_n.aspx?id={match_id}&l=0

同一页面同时解析变化时间表 (oddsDetail) 和主赔率表 (odds)。
"""
import re
import html as html_lib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional
from .fetcher import fetch, FetchError

ASIAN_ODDS_URL = 'https://vip.titan007.com/AsianOdds_n.aspx?id={match_id}&l=0'
OVERDOWN_URL = 'https://vip.titan007.com/OverDown_n.aspx?id={match_id}&l=0'

# oddsDetail 固定列的完整公司顺序。解析时会优先读取页面表头，
# 该列表仅作为页面不带表头时的兼容回退。
CHANGE_TABLE_COMPANIES = [
    '澳*', 'Crow*', '36*', '易胜*', '伟*', '明*',
    '10*', '12*', '利*', '盈*', '18*',
]

# ── 亚盘中文字盘口 → 数值 ──
_HANDICAP_MAP = {
    '平手': 0, '平手/半球': 0.25, '平/半': 0.25,
    '半球': 0.5, '半/一': 0.75, '半球/一球': 0.75,
    '一球': 1.0, '一/球半': 1.25, '一球/球半': 1.25,
    '球半': 1.5, '球半/两': 1.75, '球半/两球': 1.75,
    '两球': 2.0, '两/两球半': 2.25, '两球/两球半': 2.25,
    '两球半': 2.5, '两球半/三': 2.75, '两球半/三球': 2.75,
    '三球': 3.0, '三/三球半': 3.25, '三球/三球半': 3.25,
    '三球半': 3.5, '三球半/四': 3.75, '三球半/四球': 3.75,
    '四球': 4.0, '四/四球半': 4.25, '四球/四球半': 4.25,
    '四球半': 4.5, '四球半/五': 4.75, '四球半/五球': 4.75,
    '五球': 5.0, '五/五球半': 5.25, '五球/五球半': 5.25,
    '五球半': 5.5, '五球半/六': 5.75, '五球半/六球': 5.75,
    '六球': 6.0, '六/六球半': 6.25, '六球/六球半': 6.25,
    '六球半': 6.5, '六球半/七': 6.75, '六球半/七球': 6.75,
    '七球': 7.0,
}



def _canonical_quarter_value(value: object, max_abs: float) -> Optional[float]:
    """Return a canonical quarter-line value or None for invalid eighth lines."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not (-max_abs <= number <= max_abs):
        return None
    quarter = round(number * 4.0) / 4.0
    if abs(number - quarter) > 1e-7:
        return None
    return 0.0 if abs(quarter) < 1e-7 else float(quarter)

# ── 大小球盘口文字 → 数值 ──
_OVERDOWN_LINE_MAP = {
    '0/0.5': 0.25, '0.5/1': 0.75, '1/1.5': 1.25, '1.5/2': 1.75,
    '2/2.5': 2.25, '2.5/3': 2.75, '3/3.5': 3.25, '3.5/4': 3.75,
    '4/4.5': 4.25, '4.5/5': 4.75,
}

# 跨年阈值（天）：变化时间比开赛晚超过此阈值则视为前一年
_CROSS_YEAR_THRESHOLD = timedelta(days=60)
# 仅当比赛月日比当前日期早约 6.5 个月以上时，才推断为下一年。
_FUTURE_MATCH_ROLLOVER_THRESHOLD = timedelta(days=200)

# ── 抓取结果状态常量 ──
SUCCESS = "success"
PARTIAL = "partial"
FAILED = "failed"
NO_DATA = "no_data"
INVALID_RESPONSE = "invalid_response"


def parse_asian_handicap(value: str) -> Optional[float]:
    """
    将亚盘盘口文字转为数值。
    正数 = 让球方，负数 = 受让方。
    解析失败返回 None。

    示例：
        平手 → 0
        平手/半球 → 0.25
        受让平手/半球 → -0.25
        半球 → 0.5
    """
    if not value or not isinstance(value, str):
        return None
    clean_value = value.strip().replace('／', '/').replace(' ', '')
    is_receiving = clean_value.startswith('受让')
    clean = clean_value[2:] if is_receiving else clean_value
    if clean in _HANDICAP_MAP:
        value_num = _HANDICAP_MAP[clean]
        return -value_num if is_receiving else value_num
    # 数字盘口也必须落在 0.25 的合法刻度上。
    numeric = _canonical_quarter_value(clean, 7.0)
    if numeric is None:
        return None
    return -abs(numeric) if is_receiving else numeric


def parse_overdown_line(value: str) -> Optional[float]:
    """
    将大小球盘口文字转为数值。
    解析失败返回 None。

    示例：
        2 → 2.0
        2/2.5 → 2.25
        2.5 → 2.5
        2.5/3 → 2.75
    """
    if not value or not isinstance(value, str):
        return None
    clean = value.strip().replace(' ', '')
    if clean in _OVERDOWN_LINE_MAP:
        return _OVERDOWN_LINE_MAP[clean]
    # 网站的高大小球盘口也使用相邻半球的斜线形式，例如 5/5.5、5.5/6。
    # 不再维护易遗漏的有限映射，统一按两端均值解析，并验证两端相差 0.5。
    if '/' in clean:
        parts = clean.split('/')
        if len(parts) != 2:
            return None
        try:
            left, right = map(float, parts)
        except ValueError:
            return None
        if abs(abs(right - left) - 0.5) > 1e-7:
            return None
        parsed = _canonical_quarter_value((left + right) / 2.0, 10.0)
        return parsed if parsed is not None and parsed >= 0 else None
    parsed = _canonical_quarter_value(clean, 10.0)
    return parsed if parsed is not None and parsed >= 0 else None


def _parse_date_segment(raw: str) -> Optional[tuple]:
    """解析 'MM-DD' 或 'M-D' 为 (month, day) 元组，失败返回 None。"""
    parts = raw.strip().split('-')
    if len(parts) != 2:
        return None
    try:
        return (int(parts[0]), int(parts[1]))
    except (ValueError, TypeError):
        return None


def resolve_change_datetime(
    raw_change_time: str,
    kickoff_datetime: datetime,
) -> Optional[datetime]:
    """
    将原始变化时间 'MM-DD HH:MM' 结合比赛开赛时间推断完整 datetime。

    逻辑：
    1. 先以比赛年份构造候选时间；
    2. 若候选时间比开赛晚超过跨年阈值(60天)，则使用前一年；
    3. 若候选时间比开赛早超过阈值，则使用下一年；
    4. 非法日期或格式返回 None。

    示例：
        比赛 2027-01-01 01:00, 变化 12-31 23:00 → 2026-12-31 23:00, 赛前120分钟
        比赛 2026-03-01 01:00, 变化 02-28 23:00 → 2026-02-28 23:00, 赛前120分钟
    """
    if not raw_change_time or not kickoff_datetime:
        return None
    parts = raw_change_time.split()
    if len(parts) != 2:
        return None
    md = _parse_date_segment(parts[0])
    hm = _parse_date_segment(parts[1].replace(':', '-'))
    if not md or not hm:
        return None
    month, day = md
    hour, minute = hm
    if not (1 <= month <= 12 and 1 <= day <= 31 and 0 <= hour <= 23 and 0 <= minute <= 59):
        return None

    year = kickoff_datetime.year
    try:
        candidate = datetime(year, month, day, hour, minute)
    except ValueError:
        return None

    # 如果候选时间晚于开赛超过阈值，使用前一年
    if candidate - kickoff_datetime > _CROSS_YEAR_THRESHOLD:
        try:
            candidate = datetime(year - 1, month, day, hour, minute)
        except ValueError:
            return None
    # 如果开赛时间晚于候选时间超过阈值，使用下一年
    elif kickoff_datetime - candidate > _CROSS_YEAR_THRESHOLD:
        try:
            candidate = datetime(year + 1, month, day, hour, minute)
        except ValueError:
            return None

    return candidate


def build_event_time(
    change_time_raw: str,
    match_date: str,
    match_year: Optional[int] = None,
) -> Optional[str]:
    """
    将原始变化时间 'MM-DD HH:MM' 结合比赛日期转为完整时间 'YYYY-MM-DD HH:MM:SS'。
    比赛日期格式为 'MM-DD'，结合比赛时间推断年份。
    返回 None 当无法解析时。
    """
    if not change_time_raw or not match_date:
        return None
    # 从 match_date 构建一个候选开赛时间，仅用于年份推断
    md = _parse_date_segment(match_date)
    if not md:
        return None
    # 使用当前年份作为基准
    now = datetime.now()
    base_year = match_year or now.year
    # 如果比赛日期已过且当前月 >= 7，通常属于下一年
    try:
        kickoff_candidate = datetime(base_year, md[0], md[1], 12, 0)
    except ValueError:
        return None
    # 如果比赛日期已过且是在下半年，可能是明年
    if match_year is None and kickoff_candidate < now - _FUTURE_MATCH_ROLLOVER_THRESHOLD:
        try:
            kickoff_candidate = datetime(base_year + 1, md[0], md[1], 12, 0)
        except ValueError:
            return None

    dt = resolve_change_datetime(change_time_raw, kickoff_candidate)
    if dt is None:
        return None
    return dt.strftime('%Y-%m-%d %H:%M:%S')


def calc_minutes_to_kickoff(
    change_time_raw: str,
    kickoff_time: str,
    match_year: Optional[int] = None,
) -> Optional[int]:
    """
    计算变化时间距开赛的分钟数。
    正数 = 赛前，负数 = 赛后（变化时间晚于开赛）。

    使用真实 datetime 计算，不依赖人工月天数假设。
    """
    if not change_time_raw or not kickoff_time:
        return None

    # 解析开赛时间: 格式为 'MM-DD HH:MM'
    kt_parts = kickoff_time.split()
    if len(kt_parts) != 2:
        return None
    kt_md = _parse_date_segment(kt_parts[0])
    kt_hm = _parse_date_segment(kt_parts[1].replace(':', '-'))
    if not kt_md or not kt_hm:
        return None

    # 使用当前年份作为基准推断开赛 datetime
    now = datetime.now()
    try:
        kickoff_dt = datetime(match_year or now.year, kt_md[0], kt_md[1], kt_hm[0], kt_hm[1])
    except ValueError:
        return None
    # 如果开赛时间已过且在下半年，可能是明年
    if match_year is None and kickoff_dt < now - _FUTURE_MATCH_ROLLOVER_THRESHOLD:
        try:
            kickoff_dt = datetime(now.year + 1, kt_md[0], kt_md[1], kt_hm[0], kt_hm[1])
        except ValueError:
            return None

    change_dt = resolve_change_datetime(change_time_raw, kickoff_dt)
    if change_dt is None:
        return None

    delta = kickoff_dt - change_dt
    return int(delta.total_seconds() // 60)


# ═══════════════════════════════════════════════════════════════
# 变化时间表解析
# ═══════════════════════════════════════════════════════════════

@dataclass
class ChangeSnapshot:
    """单次快照：变化时间 + 页面提供的全部公司赔率数据"""
    change_time: str = ''
    score: str = ''
    companies: dict = field(default_factory=dict)  # {公司名: {line, blue, green}}


@dataclass
class ChangeData:
    match_id: str = ''
    snapshots: List[ChangeSnapshot] = field(default_factory=list)
    source_valid: bool = False  # 页面是否有效
    source_url: str = ''
    source_raw: str = ''


@dataclass
class FetchResult:
    """结构化抓取结果"""
    status: str = FAILED
    data: object | None = None
    errors: list[str] = field(default_factory=list)
    parsed_count: int = 0
    expected_count: int | None = None
    source_valid: bool = False


def _is_valid_response(html: str) -> bool:
    """检查响应是否为有效页面（非验证码/维护页）"""
    if not html or len(html) < 200:
        return False
    # 检查关键标记
    if 'oddsDetail' not in html and 'odds' not in html.lower():
        return False
    # 检查验证码/维护页特征
    invalid_markers = ['请输入验证码', '验证码', 'captcha',
                       '系统维护', '网站维护', '正在维护',
                       '403 Forbidden', 'Access Denied', 'too many requests']
    html_lower = html.lower()
    for marker in invalid_markers:
        if marker.lower() in html_lower:
            return False
    return True


def _strip_html_text(value: str) -> str:
    """去标签并清理常见 HTML 空白。"""
    return html_lib.unescape(re.sub(r'<[^>]+>', '', value or '')).replace('\xa0', ' ').strip()


def normalize_company_name(value: str) -> tuple[str, str, int]:
    """返回 (规范名, 原始名, 是否封盘)。保留原文，避免“封”成为公司身份的一部分。"""
    raw = _strip_html_text(value)
    is_closed = 1 if re.search(r'封\s*$', raw) else 0
    name = re.sub(r'封\s*$', '', raw).strip()
    return name, raw, is_closed


def _extract_change_company_headers(table_html: str) -> List[str]:
    """尝试从 oddsDetail 表头读取公司名；失败时由固定完整顺序回退。"""
    for row in re.findall(r'<tr[^>]*>(.*?)</tr>', table_html, re.DOTALL | re.IGNORECASE):
        cells = re.findall(r'<(?:th|td)[^>]*>(.*?)</(?:th|td)>', row, re.DOTALL | re.IGNORECASE)
        labels = [_strip_html_text(c) for c in cells]
        if len(labels) >= 3 and labels[-2] in ('比分', '比数') and labels[-1] in ('时间', '变盘时间'):
            return labels[:-2]
    return []


def _parse_change_table(match_id: str, html: str, source_url: str = '') -> ChangeData:
    result = ChangeData(match_id=match_id, source_url=source_url, source_raw=html or '')
    if not _is_valid_response(html):
        return result

    result.source_valid = True
    table = re.search(r'id=["\']oddsDetail["\'][^>]*>(.*?)</table>', html, re.DOTALL | re.IGNORECASE)
    if not table:
        return result
    table_html = table.group(1)
    company_headers = _extract_change_company_headers(table_html)
    rows = re.findall(r'<tr[^>]*>(.*?)</tr>', table_html, re.DOTALL | re.IGNORECASE)

    for row in rows:
        tds = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
        if len(tds) < 3:
            continue
        score = _strip_html_text(tds[-2])
        change_time = _strip_html_text(tds[-1])
        if not re.fullmatch(r'\d{1,2}-\d{1,2}\s+\d{1,2}:\d{2}', change_time):
            continue

        company_cells = tds[:-2]
        if len(company_headers) == len(company_cells):
            company_names = company_headers
        else:
            company_names = [
                CHANGE_TABLE_COMPANIES[i] if i < len(CHANGE_TABLE_COMPANIES) else f'公司列{i + 1}'
                for i in range(len(company_cells))
            ]

        companies = {}
        for comp_name, td_html in zip(company_names, company_cells):
            td_html = td_html.strip()
            # 盘口文字位于水位 span 之外。原实现从第一个“<”截断，在文字被标签包裹时会丢盘口。
            line_html = re.sub(
                r'<span\b[^>]*(?:blue|green)[^>]*>.*?</span>',
                '', td_html, flags=re.DOTALL | re.IGNORECASE,
            )
            line_text = _strip_html_text(line_html)
            blue_m = re.search(r'class=["\'][^"\']*blue[^"\']*["\'][^>]*>\s*([-+]?\d+(?:\.\d+)?)', td_html, re.IGNORECASE)
            green_m = re.search(r'class=["\'][^"\']*green[^"\']*["\'][^>]*>\s*([-+]?\d+(?:\.\d+)?)', td_html, re.IGNORECASE)
            blue = float(blue_m.group(1)) if blue_m else None
            green = float(green_m.group(1)) if green_m else None
            if not line_text and blue is None and green is None:
                continue
            normalized_name, _, _ = normalize_company_name(comp_name or f'公司列{len(companies) + 1}')
            companies[normalized_name] = {
                'line': line_text,
                'blue': blue,
                'green': green,
            }

        if companies:
            result.snapshots.append(ChangeSnapshot(
                change_time=change_time,
                score=score,
                companies=companies,
            ))
    return result


def _change_time_sort_key(snapshot: ChangeSnapshot) -> int:
    """为快照生成排序键（基于月日时分的整数，仅用于排序）"""
    ct = snapshot.change_time
    parts = ct.split()
    if len(parts) != 2:
        return 0
    md = parts[0].split('-')
    hm = parts[1].split(':')
    if len(md) != 2 or len(hm) != 2:
        return 0
    try:
        return int(md[0]) * 1000000 + int(md[1]) * 10000 + int(hm[0]) * 100 + int(hm[1])
    except (ValueError, TypeError):
        return 0


def _parse_kickoff_datetime(kickoff_time: str) -> Optional[datetime]:
    """将 'MM-DD HH:MM' 格式开赛时间转为 datetime，自动推断年份"""
    if not kickoff_time:
        return None
    parts = kickoff_time.split()
    if len(parts) != 2:
        return None
    md = _parse_date_segment(parts[0])
    hm = _parse_date_segment(parts[1].replace(':', '-'))
    if not md or not hm:
        return None
    now = datetime.now()
    try:
        dt = datetime(now.year, md[0], md[1], hm[0], hm[1])
    except ValueError:
        return None
    # 若比当前时间早半年以上，推断为下一年
    if dt < now - _FUTURE_MATCH_ROLLOVER_THRESHOLD:
        try:
            dt = datetime(now.year + 1, md[0], md[1], hm[0], hm[1])
        except ValueError:
            return None
    return dt


def filter_snapshots(
    snapshots: List[ChangeSnapshot],
    kickoff_time: str,
    *,
    pre_match_only: bool = False,
    sample: bool = False,
) -> List[ChangeSnapshot]:
    """
    规范化、排序并去重快照。默认保留原站提供的全部时间点。
    
    使用真实 datetime 计算分钟差，确保跨小时/跨天/跨月准确。
    例如 13:50 → 14:10 真实相差 20 分钟。
    """
    if not snapshots:
        return []

    kickoff_dt = _parse_kickoff_datetime(kickoff_time)
    if kickoff_dt is None:
        # 无法解析开赛时间，不做筛选全部返回
        return snapshots

    # 先去重；原站偶尔会重复返回完全相同的一行。
    unique = []
    seen = set()
    for s in snapshots:
        companies_key = tuple(sorted(
            (name, c.get('line'), c.get('blue'), c.get('green'))
            for name, c in s.companies.items()
        ))
        key = (s.change_time, s.score or '', companies_key)
        if key in seen:
            continue
        seen.add(key)
        unique.append(s)

    sorted_snaps = sorted(unique, key=_change_time_sort_key)
    selected = [
        s for s in sorted_snaps
        if not pre_match_only or not re.search(r'\d+\s*-\s*\d+', (s.score or '').strip())
    ]
    if not selected or not sample:
        return selected

    # 将快照转为 (snapshot, minutes_to_kickoff) 元组
    snap_with_minutes: list[tuple[ChangeSnapshot, int]] = []
    for s in selected:
        dt = resolve_change_datetime(s.change_time, kickoff_dt)
        if dt is None:
            continue
        mins = int((kickoff_dt - dt).total_seconds() // 60)
        snap_with_minutes.append((s, mins))

    if not snap_with_minutes:
        return []

    # 采样策略
    result = [snap_with_minutes[0][0]]  # 初盘必保留
    last_mins = snap_with_minutes[0][1]

    for s, mins in snap_with_minutes[1:]:
        if mins <= 360:
            # 6 小时（360 分钟）内全保留
            result.append(s)
        elif last_mins - mins >= 55:
            # 6 小时外至少间隔 55 分钟才保留（约每小时一条）
            result.append(s)
            last_mins = mins

    return result


# ═══════════════════════════════════════════════════════════════
# 公开接口 — 返回 FetchResult
# ═══════════════════════════════════════════════════════════════

def fetch_asian_change(match_id: str, kickoff_time: str = '') -> FetchResult:
    url = ASIAN_ODDS_URL.format(match_id=match_id)
    try:
        html = fetch(url, referer='https://live.titan007.com/')
    except FetchError as e:
        return FetchResult(
            status=FAILED, data=None,
            errors=[str(e)], source_valid=False
        )

    data = _parse_change_table(match_id, html, url)
    if not data.source_valid:
        return FetchResult(
            status=INVALID_RESPONSE, data=None,
            errors=['页面无效（可能验证码/维护页）'],
            source_valid=False
        )

    if kickoff_time:
        data.snapshots = filter_snapshots(data.snapshots, kickoff_time)

    if not data.snapshots:
        return FetchResult(
            status=NO_DATA, data=data,
            parsed_count=0, source_valid=True
        )

    return FetchResult(
        status=SUCCESS, data=data,
        parsed_count=len(data.snapshots),
        source_valid=True
    )


def fetch_overdown_change(match_id: str, kickoff_time: str = '') -> FetchResult:
    url = OVERDOWN_URL.format(match_id=match_id)
    try:
        html = fetch(url, referer='https://live.titan007.com/')
    except FetchError as e:
        return FetchResult(
            status=FAILED, data=None,
            errors=[str(e)], source_valid=False
        )

    data = _parse_change_table(match_id, html, url)
    if not data.source_valid:
        return FetchResult(
            status=INVALID_RESPONSE, data=None,
            errors=['页面无效（可能验证码/维护页）'],
            source_valid=False
        )

    if kickoff_time:
        data.snapshots = filter_snapshots(data.snapshots, kickoff_time)

    if not data.snapshots:
        return FetchResult(
            status=NO_DATA, data=data,
            parsed_count=0, source_valid=True
        )

    return FetchResult(
        status=SUCCESS, data=data,
        parsed_count=len(data.snapshots),
        source_valid=True
    )


# ═══════════════════════════════════════════════════════════════
# 即时盘口（初盘 + 即时盘）— 解析 id="odds" 表格
# 亚盘:   主队水 / 盘口 / 客队水
# 大小球: 大球 / 进球数 / 小球
# ═══════════════════════════════════════════════════════════════

@dataclass
class CompanyCurrentOdds:
    """单家公司的初盘 + 即时盘"""
    company_name: str = ''
    company_name_raw: str = ''
    company_id: str = ''
    is_closed: int = 0
    # 初盘
    init_home_water: Optional[float] = None       # 亚盘=主队水 / 大小球=大球水
    init_handicap_text: str = ''                   # 亚盘=盘口文字 / 大小球=进球数文字
    init_handicap_value: Optional[float] = None    # 数值
    init_away_water: Optional[float] = None        # 亚盘=客队水 / 大小球=小球水
    init_change_time: str = ''                     # 初盘变化时间 YYYY-MM-DD HH:MM
    # 即时盘
    live_home_water: Optional[float] = None
    live_handicap_text: str = ''
    live_handicap_value: Optional[float] = None
    live_away_water: Optional[float] = None


@dataclass
class CurrentOddsData:
    """一场比赛的即时盘口数据"""
    match_id: str = ''
    companies: List[CompanyCurrentOdds] = field(default_factory=list)
    source_valid: bool = False
    source_url: str = ''
    source_raw: str = ''


@dataclass
class CurrentFetchResult:
    """即时盘口抓取结果"""
    status: str = FAILED
    data: Optional[CurrentOddsData] = None
    errors: list[str] = field(default_factory=list)
    parsed_count: int = 0
    source_valid: bool = False


def _is_valid_current_odds_response(html: str) -> bool:
    """检查响应是否为有效页面（非验证码/维护页）"""
    if not html or len(html) < 200:
        return False
    if not re.search(r'\bid\s*=\s*(["\'])odds\1', html, re.IGNORECASE):
        return False
    invalid_markers = ['请输入验证码', '验证码', 'captcha',
                       '系统维护', '网站维护', '正在维护',
                       '403 Forbidden', 'Access Denied', 'too many requests']
    html_lower = html.lower()
    for marker in invalid_markers:
        if marker.lower() in html_lower:
            return False
    return True


def _strip_tags(html_str: str) -> str:
    """移除 HTML 标签并修剪空白"""
    text = re.sub(r'<[^>]+>', '', html_str or '')
    return html_lib.unescape(text).replace('\xa0', ' ').strip()


def _extract_attr(td_html: str, attr: str) -> Optional[str]:
    """从 td HTML 中提取指定属性值"""
    m = re.search(rf'\b{re.escape(attr)}\s*=\s*(["\'])(.*?)\1', td_html or '', re.IGNORECASE | re.DOTALL)
    return m.group(2) if m else None


def _extract_company_id(row_html: str) -> str:
    """尽量从主行属性/checkbox 中提取公司 ID；无明确数字 ID 时返回空。"""
    patterns = [
        r'\b(?:data-)?companyid\s*=\s*(["\']?)(\d+)\1',
        r'\bcompanyId\s*[:=]\s*(["\']?)(\d+)\1',
        r'\bcompany(?:id)?\s*[,)]\s*(["\']?)(\d+)\1',
    ]
    for pattern in patterns:
        m = re.search(pattern, row_html or '', re.IGNORECASE)
        if m:
            return m.group(2)
    input_m = re.search(r'<input\b[^>]*\bname\s*=\s*(["\'])oddsShow\1[^>]*>', row_html or '', re.IGNORECASE)
    if input_m:
        value = _extract_attr(input_m.group(0), 'value')
        if value and value.isdigit():
            return value
    return ''


def _parse_goals_attr(td_html: str) -> Optional[float]:
    """提取 td 的 goals 属性并转 float"""
    val = _extract_attr(td_html, 'goals')
    if val is None or val == '':
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _parse_float(text: str) -> Optional[float]:
    """安全解析 float，空/非数字返回 None"""
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except (ValueError, TypeError):
        return None


def _parse_float_safe(val) -> Optional[float]:
    """将属性值（可能为 None/str）转为 float"""
    if val is None or val == '':
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _parse_current_odds_table(html: str, match_id: str, source_url: str = '') -> CurrentOddsData:
    """
    解析 id="odds" 表格，提取页面中全部公司的初盘和即时盘。

    主行结构（含 checkbox name="oddsShow"）：
      <td>checkbox</td><td>公司名</td><td>多盘标记</td>
      <td title="时间">主队水</td>
      <td title="时间" goals="0.5">盘口</td>
      <td title="时间">客队水</td>
      <td oddstype="wholeLastOdds">即时主队水</td>
      <td goals="0.5" oddstype="wholeLastOdds">即时盘口</td>
      <td oddstype="wholeLastOdds">即时客队水</td>
      <td oddstype="wholeOdds" style="display:none">...</td>  (隐藏备份，跳过)
      ...

    多盘行（盘2/盘3/盘4）无 checkbox，跳过。
    """
    result = CurrentOddsData(match_id=match_id, source_url=source_url, source_raw=html or '')
    if not _is_valid_current_odds_response(html):
        return result
    result.source_valid = True

    # 提取 id="odds" 表格内容
    table_m = re.search(r'<table[^>]*id\s*=\s*(["\'])odds\1[^>]*>(.*?)</table>', html, re.DOTALL | re.IGNORECASE)
    if not table_m:
        return result
    table_html = table_m.group(2)

    # 按行分割（含 checkbox name="oddsShow" 的行即为主行）
    rows = re.findall(r'<tr[^>]*>.*?</tr>', table_html, re.DOTALL | re.IGNORECASE)

    by_company: dict[str, CompanyCurrentOdds] = {}
    company_order: list[str] = []

    for row in rows:
        # 只处理含 oddsShow checkbox 的主行（跳过多盘行）
        if not re.search(r'\bname\s*=\s*(["\'])oddsShow\1', row, re.IGNORECASE):
            continue

        # 匹配整个 td 元素：捕获组 1=属性字符串，捕获组 2=内容
        td_matches = re.findall(r'<td([^>]*)>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
        if len(td_matches) < 9:
            continue

        # td_matches[i] = (attrs_str, content)
        # [0]=checkbox, [1]=公司名, [2]=多盘标记,
        # [3..5]=初盘主队水/盘口/客队水,
        # [6..8]=即时主队水/盘口/客队水（oddstype="wholeLastOdds"）
        # [9..11]=即时盘隐藏备份（oddstype="wholeOdds"），跳过
        company_name, company_name_raw, is_closed = normalize_company_name(td_matches[1][1])
        if not company_name:
            continue

        odds = CompanyCurrentOdds(
            company_name=company_name,
            company_name_raw=company_name_raw,
            company_id=_extract_company_id(row),
            is_closed=is_closed,
        )

        # 初盘
        odds.init_change_time = _extract_attr(td_matches[3][0], 'title') or ''
        odds.init_home_water = _parse_float(_strip_tags(td_matches[3][1]))
        odds.init_handicap_text = _strip_tags(td_matches[4][1])
        odds.init_handicap_value = _extract_attr(td_matches[4][0], 'goals')
        odds.init_handicap_value = _parse_float_safe(odds.init_handicap_value)
        odds.init_away_water = _parse_float(_strip_tags(td_matches[5][1]))

        # 即时盘（oddstype="wholeLastOdds"）
        odds.live_home_water = _parse_float(_strip_tags(td_matches[6][1]))
        odds.live_handicap_text = _strip_tags(td_matches[7][1])
        live_goals = _extract_attr(td_matches[7][0], 'goals')
        odds.live_handicap_value = _parse_float_safe(live_goals)
        odds.live_away_water = _parse_float(_strip_tags(td_matches[8][1]))

        if company_name not in by_company:
            company_order.append(company_name)
        by_company[company_name] = odds

    result.companies = [by_company[name] for name in company_order]
    return result


def fetch_asian_current(match_id: str) -> CurrentFetchResult:
    """抓取亚盘即时盘口（初盘 + 即时盘）"""
    url = ASIAN_ODDS_URL.format(match_id=match_id)
    try:
        html = fetch(url, referer='https://live.titan007.com/')
    except FetchError as e:
        return CurrentFetchResult(
            status=FAILED, data=None,
            errors=[str(e)], source_valid=False
        )

    data = _parse_current_odds_table(html, match_id, url)
    if not data.source_valid:
        return CurrentFetchResult(
            status=INVALID_RESPONSE, data=None,
            errors=['页面无效（可能验证码/维护页）'],
            source_valid=False
        )

    if not data.companies:
        return CurrentFetchResult(
            status=NO_DATA, data=data,
            parsed_count=0, source_valid=True
        )

    return CurrentFetchResult(
        status=SUCCESS, data=data,
        parsed_count=len(data.companies),
        source_valid=True
    )


def fetch_overdown_current(match_id: str) -> CurrentFetchResult:
    """抓取大小球即时盘口（初盘 + 即时盘）"""
    url = OVERDOWN_URL.format(match_id=match_id)
    try:
        html = fetch(url, referer='https://live.titan007.com/')
    except FetchError as e:
        return CurrentFetchResult(
            status=FAILED, data=None,
            errors=[str(e)], source_valid=False
        )

    data = _parse_current_odds_table(html, match_id, url)
    if not data.source_valid:
        return CurrentFetchResult(
            status=INVALID_RESPONSE, data=None,
            errors=['页面无效（可能验证码/维护页）'],
            source_valid=False
        )

    if not data.companies:
        return CurrentFetchResult(
            status=NO_DATA, data=data,
            parsed_count=0, source_valid=True
        )

    return CurrentFetchResult(
        status=SUCCESS, data=data,
        parsed_count=len(data.companies),
        source_valid=True
    )


# ═══════════════════════════════════════════════════════════════
# 合并抓取 — 一次 fetch 同时解析变化快照 + 即时盘口
# AsianOdds_n.aspx / OverDown_n.aspx 单页面包含两张表：
#   - id="oddsDetail" → 变化快照（多时间点）
#   - id="odds"       → 即时盘口（初盘 + 即时盘）
# ═══════════════════════════════════════════════════════════════

@dataclass
class CombinedFetchResult:
    """一次抓取同时返回变化快照和即时盘口"""
    status: str = FAILED
    change_data: Optional[ChangeData] = None       # 变化快照（id="oddsDetail"）
    current_data: Optional[CurrentOddsData] = None  # 即时盘口（id="odds"）
    errors: list[str] = field(default_factory=list)
    parsed_count: int = 0                          # 变化快照数（用于日志）
    current_count: int = 0                         # 即时盘口公司数
    source_valid: bool = False


def fetch_asian_combined(match_id: str, kickoff_time: str = '') -> CombinedFetchResult:
    """
    抓取亚盘页面一次，同时解析变化快照 + 即时盘口。
    节省一半的 HTTP 请求和延迟时间。
    """
    url = ASIAN_ODDS_URL.format(match_id=match_id)
    try:
        html = fetch(url, referer='https://live.titan007.com/')
    except FetchError as e:
        return CombinedFetchResult(
            status=FAILED, errors=[str(e)], source_valid=False
        )

    # 解析变化快照（id="oddsDetail"）
    change_data = _parse_change_table(match_id, html, url)
    if not change_data.source_valid:
        return CombinedFetchResult(
            status=INVALID_RESPONSE, errors=['页面无效（可能验证码/维护页）'],
            source_valid=False
        )

    if kickoff_time:
        change_data.snapshots = filter_snapshots(change_data.snapshots, kickoff_time)

    # 解析即时盘口（id="odds"）— 同一 HTML
    current_data = _parse_current_odds_table(html, match_id, url)

    # 状态判定：变化快照为空且即时盘口也为空时算 NO_DATA
    has_change = bool(change_data.snapshots)
    has_current = bool(current_data.companies)
    if not has_change and not has_current:
        return CombinedFetchResult(
            status=NO_DATA,
            change_data=change_data, current_data=current_data,
            source_valid=True
        )

    return CombinedFetchResult(
        status=SUCCESS,
        change_data=change_data, current_data=current_data,
        parsed_count=len(change_data.snapshots),
        current_count=len(current_data.companies),
        source_valid=True
    )


def fetch_overdown_combined(match_id: str, kickoff_time: str = '') -> CombinedFetchResult:
    """
    抓取大小球页面一次，同时解析变化快照 + 即时盘口。
    节省一半的 HTTP 请求和延迟时间。
    """
    url = OVERDOWN_URL.format(match_id=match_id)
    try:
        html = fetch(url, referer='https://live.titan007.com/')
    except FetchError as e:
        return CombinedFetchResult(
            status=FAILED, errors=[str(e)], source_valid=False
        )

    # 解析变化快照（id="oddsDetail"）
    change_data = _parse_change_table(match_id, html, url)
    if not change_data.source_valid:
        return CombinedFetchResult(
            status=INVALID_RESPONSE, errors=['页面无效（可能验证码/维护页）'],
            source_valid=False
        )

    if kickoff_time:
        change_data.snapshots = filter_snapshots(change_data.snapshots, kickoff_time)

    # 解析即时盘口（id="odds"）— 同一 HTML
    current_data = _parse_current_odds_table(html, match_id, url)

    has_change = bool(change_data.snapshots)
    has_current = bool(current_data.companies)
    if not has_change and not has_current:
        return CombinedFetchResult(
            status=NO_DATA,
            change_data=change_data, current_data=current_data,
            source_valid=True
        )

    return CombinedFetchResult(
        status=SUCCESS,
        change_data=change_data, current_data=current_data,
        parsed_count=len(change_data.snapshots),
        current_count=len(current_data.companies),
        source_valid=True
    )
