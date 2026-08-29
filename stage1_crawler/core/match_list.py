"""
足球分析工具 - 比赛列表解析器
从 bfdata_ut.js 中解析比赛列表数据
"""

import os
import re
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import List, Optional
from .fetcher import fetch, FetchError

# 比赛状态常量
STATE_FINISHED = -1
STATE_NOT_STARTED = 0
STATE_FIRST_HALF = 1
STATE_HALF_TIME = 2
STATE_SECOND_HALF = 3
STATE_EXTRA_TIME = 4
STATE_PENALTY = 5
STATE_ESTIMATED_RUNNING = 6

STATE_NAMES = {
    -14: '推迟',
    -13: '中断', 
    -12: '腰斩',
    -11: '待定',
    -10: '取消',
    -1: '完场',
    0: '未开始',
    1: '上半场',
    2: '中场',
    3: '下半场',
    4: '加时',
    5: '点球',
    6: '进行中(推算)',
}

BFDATA_URL = 'https://live.titan007.com/vbsxml/bfdata_ut.js'
BFDATA_FALLBACK_URL = 'https://live.titan007.com/vbsxml/bfdata.js'
BFDATA_UTF8_URL = 'https://live.titan007.com/vbsxml/bfdata_utf8.js'
MATCH_LIST_PAGE = 'https://live.titan007.com/oldIndexall.aspx'

# 真正独立于 live.titan007.com/vbsxml 集群的静态赛程页。动态比分脚本被
# 网络运营商、出口 IP 或站点风控重置时，静态页通常仍可访问。
STATIC_SCHEDULE_ROOT = 'https://bf.titan007.com/football'

# 这些主机有时指向不同接入层。它们不是数据语义上的新来源，但可绕开某个
# 边缘节点的连接重置。自定义来源可通过 FOOTBALL_MATCH_LIST_URLS 覆盖/追加。
_BUILTIN_SCRIPT_SOURCES = (
    BFDATA_URL,
    BFDATA_UTF8_URL,
    BFDATA_FALLBACK_URL,
    'https://livestatic.titan007.com/vbsxml/bfdata_ut.js',
    'https://livestatic.titan007.com/vbsxml/bfdata_utf8.js',
    'https://bf-dx.nowodds.com/vbsxml/bfdata_ut.js',
    'https://zqbf.cn.nowodds.com/vbsxml/bfdata_ut.js',
)

_SCRIPT_HEADERS = {
    'Accept': '*/*',
    'Cache-Control': 'no-cache',
    'Pragma': 'no-cache',
    'Sec-Fetch-Dest': 'script',
    'Sec-Fetch-Mode': 'no-cors',
    'Sec-Fetch-Site': 'same-origin',
    # 该 Cookie 只控制比分页显示偏好，不含账户信息；旧版和新版页面均可接受。
    'Cookie': 'win007BfCookie=0^0^1^1^1^1^1^0^0^0^0^0^1^2^1^1^0^1^1',
}


@dataclass
class MatchInfo:
    """比赛基本信息（精简版 — 只保留有价值的字段）"""
    match_id: str = ''          # [0] 比赛ID
    league_name: str = ''       # [2] 联赛名
    home_team: str = ''         # [5] 主队名（已清洗）
    away_team: str = ''         # [8] 客队名（已清洗）
    match_time_str: str = ''    # [11] 比赛时间字符串 "HH:MM"
    match_date: str = ''        # [36] 比赛日期 "MM-DD"
    match_year: Optional[int] = None  # [12] 来源时间中的年份
    match_state: int = 0        # [13] 比赛状态(-1完场/0未开始/1上半场/2中场/3下半场/4加时)
    home_score: int = 0         # [14] 主队得分
    away_score: int = 0         # [15] 客队得分
    ht_home_score: int = 0      # [16] 半场主队得分
    ht_away_score: int = 0      # [17] 半场客队得分
    home_red: int = 0           # [18] 主队红牌
    away_red: int = 0           # [19] 客队红牌
    sclass_id: str = ''         # [45] 联赛类别ID
    lottery_id: str = ''        # [57] 足彩编号
    is_neutral: int = 0         # 中立场（在线赛程源无此标记 → 默认 0；供本地/未来数据源）
    raw_fields: List[str] = field(default_factory=list)
    source_kind: str = 'dynamic'  # dynamic / next / over / local
    
    @property
    def state_name(self) -> str:
        return STATE_NAMES.get(self.match_state, f'未知({self.match_state})')
    
    @property
    def is_finished(self) -> bool:
        return self.match_state == STATE_FINISHED
    
    @property
    def is_running(self) -> bool:
        return self.match_state in (
            STATE_FIRST_HALF, STATE_HALF_TIME, STATE_SECOND_HALF,
            STATE_EXTRA_TIME, STATE_PENALTY, STATE_ESTIMATED_RUNNING,
        )
    
    @property
    def is_upcoming(self) -> bool:
        return self.match_state == STATE_NOT_STARTED

    @property
    def is_active(self) -> bool:
        return self.is_upcoming or self.is_running
    
    @property
    def score_display(self) -> str:
        if self.is_finished or self.is_running:
            return f"{self.home_score}-{self.away_score}"
        return "vs"
    
    @property
    def ht_score_display(self) -> str:
        if self.ht_home_score > 0 or self.ht_away_score > 0 or self.is_finished:
            return f"{self.ht_home_score}-{self.ht_away_score}"
        return ""


def parse_match_list(js_content: str) -> List[MatchInfo]:
    """解析 bfdata_ut.js 中的比赛数据"""
    matches = []
    pattern = r"A\[(\d+)\]=\"(.*?)\"\.split\('\^'\)"
    for m in re.finditer(pattern, js_content):
        fields = m.group(2).split('^')
        match = _parse_match_fields(fields)
        if match and match.match_id:
            matches.append(match)
    return matches


def load_match_list_file(path_or_paths) -> List[MatchInfo]:
    """从一个或多个用户保存的 bfdata JS / 静态赛程 HTML 文件载入比赛。"""
    paths = (
        list(path_or_paths)
        if isinstance(path_or_paths, (list, tuple, set))
        else [path_or_paths]
    )
    matches_by_id = {}
    errors = []
    for path in paths:
        file_path = Path(path).expanduser().resolve()
        if not file_path.is_file():
            errors.append(f'文件不存在: {file_path}')
            continue

        raw = file_path.read_bytes()
        text = None
        for encoding in ('utf-8-sig', 'utf-8', 'gb18030', 'gbk'):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = raw.decode('utf-8', errors='replace')

        parsed = parse_match_list(text)
        if not parsed:
            page_date = _date_from_filename(file_path.name) or date.today()
            lower_name = file_path.name.lower()
            page_kind = 'over' if 'over_' in lower_name else ('next' if 'next_' in lower_name else None)
            parsed = parse_static_schedule_html(text, page_date, page_kind=page_kind)
        if not parsed:
            errors.append(f'未识别到比赛: {file_path}')
            continue
        for match in parsed:
            old = matches_by_id.get(match.match_id)
            if old is None or _match_completeness(match) >= _match_completeness(old):
                matches_by_id[match.match_id] = match

    if matches_by_id:
        return sorted(
            matches_by_id.values(),
            key=lambda m: (m.match_year or 0, m.match_date, m.match_time_str, m.match_id),
        )
    raise FetchError('本地比赛列表导入失败: ' + ' | '.join(errors))


class _ScheduleHTMLParser(HTMLParser):
    """提取静态赛程页中的表格行、单元格文本及链接属性。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self._in_row = False
        self._cell_depth = 0
        self._cells = []
        self._cell_parts = []
        self._attrs = []

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == 'tr':
            self._in_row = True
            self._cell_depth = 0
            self._cells = []
            self._cell_parts = []
            self._attrs = []
        if not self._in_row:
            return

        for name, value in attrs:
            if value:
                self._attrs.append(f'{name}={value}')

        if tag in ('td', 'th'):
            self._cell_depth += 1
            if self._cell_depth == 1:
                self._cell_parts = []
        elif tag == 'br' and self._cell_depth:
            self._cell_parts.append(' ')

    def handle_data(self, data):
        if self._in_row and self._cell_depth:
            self._cell_parts.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ('td', 'th') and self._in_row and self._cell_depth:
            if self._cell_depth == 1:
                self._cells.append(_normalize_space(''.join(self._cell_parts)))
                self._cell_parts = []
            self._cell_depth -= 1
        elif tag == 'tr' and self._in_row:
            if self._cells:
                self.rows.append((self._cells, ' '.join(self._attrs)))
            self._in_row = False
            self._cell_depth = 0


def parse_static_schedule_html(
    html: str,
    page_date: date,
    page_kind: Optional[str] = None,
) -> List[MatchInfo]:
    """
    解析 ``bf.titan007.com/football/Next_*.htm`` 和 ``Over_*.htm``。

    静态页面的表头长期保持“联赛 / 赛事时间 / 状态 / 主场球队 / 比分 /
    客场球队 / 半场 / ...”。比赛 ID 从同一行的分析、亚盘、欧赔链接或 tr id
    中提取；找不到强匹配 ID 的行会被跳过，避免误把球队 ID 当比赛 ID。
    """
    parser = _ScheduleHTMLParser()
    parser.feed(html)

    header_map = None
    matches = []
    seen = set()
    for cells, attrs_text in parser.rows:
        normalized = [_normalize_space(c) for c in cells]
        possible_header = _build_schedule_header_map(normalized)
        if possible_header:
            header_map = possible_header
            continue
        if not header_map:
            continue

        match_id = _extract_match_id(attrs_text)
        if not match_id or match_id in seen:
            continue

        try:
            league = normalized[header_map['league']]
            time_text = normalized[header_map['time']]
            home = normalized[header_map['home']]
            score_text = normalized[header_map['score']]
            away = normalized[header_map['away']]
        except (IndexError, KeyError):
            continue

        parsed_dt = _parse_schedule_datetime(time_text, page_date)
        if not parsed_dt or not league or not home or not away:
            continue

        status_text = ''
        status_idx = header_map.get('status')
        if status_idx is not None and status_idx < len(normalized):
            status_text = normalized[status_idx]

        half_text = ''
        half_idx = header_map.get('half')
        if half_idx is not None and half_idx < len(normalized):
            half_text = normalized[half_idx]

        home_score, away_score = _parse_score(score_text)
        ht_home_score, ht_away_score = _parse_score(half_text)
        default_state = -1 if page_kind == 'over' else 0
        state = _schedule_state(status_text, score_text, attrs_text, default_state)

        match = MatchInfo(
            match_id=match_id,
            league_name=_strip_rank(league),
            home_team=_strip_rank(home),
            away_team=_strip_rank(away),
            match_time_str=parsed_dt.strftime('%H:%M'),
            match_date=parsed_dt.strftime('%m-%d'),
            match_year=parsed_dt.year,
            match_state=state,
            home_score=home_score,
            away_score=away_score,
            ht_home_score=ht_home_score,
            ht_away_score=ht_away_score,
            raw_fields=normalized,
            source_kind=page_kind or 'local',
        )
        matches.append(match)
        seen.add(match_id)
    return matches



SITE_TIMEZONE = ZoneInfo('Asia/Shanghai')
DEFAULT_STATIC_RUNNING_WINDOW_MINUTES = 210

ACTIVE_STATE_NAMES = (
    '未开始', '上半场', '中场', '下半场', '加时', '点球', '进行中(推算)',
)


def _match_kickoff_datetime(match: MatchInfo) -> Optional[datetime]:
    """把网站的 MM-DD + HH:MM 解释为北京时间。"""
    if not match.match_date or not match.match_time_str:
        return None
    try:
        month_s, day_s = match.match_date.split('-', 1)
        hour_s, minute_s = match.match_time_str.split(':', 1)
        year = match.match_year or datetime.now(SITE_TIMEZONE).year
        return datetime(
            int(year), int(month_s), int(day_s), int(hour_s), int(minute_s),
            tzinfo=SITE_TIMEZONE,
        )
    except (ValueError, TypeError):
        return None


def select_active_matches(
    matches: List[MatchInfo],
    now: Optional[datetime] = None,
    static_running_window_minutes: Optional[int] = None,
) -> List[MatchInfo]:
    """
    只保留“未开始 + 正在进行”的比赛。

    动态 bfdata 状态可信，直接按状态码筛选。静态 Next 页面只给全天赛程，
    没有实时状态；对已过开赛时间但不超过窗口的比赛标记为“进行中(推算)”，
    超过窗口则视为大概率已结束并排除。Over 页面默认完场，仅在页面明确给出
    进行中状态时才保留。
    """
    if static_running_window_minutes is None:
        try:
            static_running_window_minutes = int(
                os.getenv('FOOTBALL_STATIC_RUNNING_WINDOW_MINUTES',
                          str(DEFAULT_STATIC_RUNNING_WINDOW_MINUTES))
            )
        except ValueError:
            static_running_window_minutes = DEFAULT_STATIC_RUNNING_WINDOW_MINUTES
        static_running_window_minutes = max(60, min(static_running_window_minutes, 360))

    current = now or datetime.now(SITE_TIMEZONE)
    if current.tzinfo is None:
        current = current.replace(tzinfo=SITE_TIMEZONE)
    else:
        current = current.astimezone(SITE_TIMEZONE)

    selected: List[MatchInfo] = []
    seen = set()
    for match in matches:
        if not match.match_id or match.match_id in seen:
            continue

        # 动态来源或静态页明确给出的实时状态。
        if match.match_state in (
            STATE_FIRST_HALF, STATE_HALF_TIME, STATE_SECOND_HALF,
            STATE_EXTRA_TIME, STATE_PENALTY, STATE_ESTIMATED_RUNNING,
        ):
            selected.append(match)
            seen.add(match.match_id)
            continue

        if match.match_state != STATE_NOT_STARTED:
            continue

        # 动态比分脚本中的 0 是可靠“未开始”。
        if match.source_kind not in ('next', 'local-next'):
            selected.append(match)
            seen.add(match.match_id)
            continue

        kickoff = _match_kickoff_datetime(match)
        if kickoff is None or kickoff > current:
            selected.append(match)
            seen.add(match.match_id)
            continue

        elapsed_minutes = int((current - kickoff).total_seconds() // 60)
        if 0 <= elapsed_minutes <= static_running_window_minutes:
            match.match_state = STATE_ESTIMATED_RUNNING
            selected.append(match)
            seen.add(match.match_id)

    return selected

def _normalize_space(text: str) -> str:
    return re.sub(r'\s+', ' ', text or '').strip()


def _build_schedule_header_map(cells: List[str]) -> Optional[dict]:
    compact = [re.sub(r'\s+', '', c) for c in cells]

    def locate(*tokens):
        for i, cell in enumerate(compact):
            if any(token in cell for token in tokens):
                return i
        return None

    result = {
        'league': locate('联赛', '聯賽'),
        'time': locate('赛事时间', '賽事時間', '比赛时间', '比賽時間'),
        'status': locate('状态', '狀態'),
        'home': locate('主场球队', '主場球隊', '主队', '主隊'),
        'score': locate('比分'),
        'away': locate('客场球队', '客場球隊', '客队', '客隊'),
        'half': locate('半场', '半場'),
    }
    required = ('league', 'time', 'home', 'score', 'away')
    if any(result[k] is None for k in required):
        return None

    # 某些 Next 页面状态表头是空白列：它位于时间和主队之间。
    if result['status'] is None and result['home'] > result['time'] + 1:
        result['status'] = result['time'] + 1
    return result


_STRONG_MATCH_ID_PATTERNS = (
    r'(?:analysis|analyse|asianodds|europeodds|overdown|oddslist|score|detail|match)[^0-9]{0,120}(\d{6,10})',
    r'(?:matchid|scheduleid|fid)\s*[=:]\s*["\']?(\d{6,10})',
    r'(?:tr\d*|match|game)[_-](\d{6,10})(?:\D|$)',
    r'/(?:analysis|analy|panlu|odds|detail|match)/?(\d{6,10})(?:cn)?\.(?:htm|html|aspx)',
)


def _extract_match_id(attrs_text: str) -> Optional[str]:
    lowered = (attrs_text or '').lower()
    for pattern in _STRONG_MATCH_ID_PATTERNS:
        match = re.search(pattern, lowered, re.I)
        if match:
            return match.group(1)
    return None


def _parse_schedule_datetime(text: str, page_date: date) -> Optional[datetime]:
    text = _normalize_space(text)
    # 8-2 13:00 / 8月2日 13:00 / 2日13:00 / 13:00
    match = re.search(
        r'(?:(?:(\d{1,2})\s*[-/.月]\s*)?(\d{1,2})\s*日?\s*)?(\d{1,2}):(\d{2})',
        text,
    )
    if not match:
        return None
    month_s, day_s, hour_s, minute_s = match.groups()
    day = int(day_s) if day_s else page_date.day
    year = page_date.year
    # 深度审查（2026-08-08）：无月文本（"1日 02:00"）在 12-31 页面曾被
    # 解析为当月 12-01（错一个月）——无月时 day 回绕（day < 页面日）
    # 属于下月，跨月/跨年正确进位。
    if month_s:
        month = int(month_s)
        if page_date.month == 12 and month == 1:
            year += 1
        elif page_date.month == 1 and month == 12:
            year -= 1
    else:
        if day < page_date.day:
            month = page_date.month + 1
            if month > 12:
                month = 1
                year += 1
        else:
            month = page_date.month
    try:
        return datetime(year, month, day, int(hour_s), int(minute_s))
    except ValueError:
        return None


def _parse_score(text: str) -> tuple[int, int]:
    match = re.search(r'(?<!\d)(\d{1,2})\s*[-:]\s*(\d{1,2})(?!\d)', text or '')
    if not match:
        return 0, 0
    return int(match.group(1)), int(match.group(2))


def _schedule_state(
    status_text: str,
    score_text: str,
    attrs_text: str = '',
    default_state: int = 0,
) -> int:
    text = _normalize_space(f'{status_text} {attrs_text}').lower()
    mapping = (
        (('取消', 'cancel'), -10),
        (('待定',), -11),
        (('腰斩', '腰斬', 'abandon'), -12),
        (('中断', '中斷', 'interrupt'), -13),
        (('推迟', '推遲', '延期', 'postpone'), -14),
        (('点球', '點球', 'pen'), 5),
        (('加时', '加時', 'extra'), 4),
        (('下半',), 3),
        (('中场', '中場', '半场', '半場'), 2),
        (('上半',), 1),
        (('完场', '完場', '已完', '完'), -1),
        (('未开始', '未開始', '未开', '未開'), 0),
    )
    for tokens, value in mapping:
        if any(token in text for token in tokens):
            return value
    # Over 页面经常没有显式“完”列；Next 页面则不能仅凭比分文本推断完场。
    return default_state


def _strip_rank(text: str) -> str:
    text = _normalize_space(text)
    text = re.sub(r'^\[[^\]]{1,12}\]\s*', '', text)
    text = re.sub(r'\s*\[[^\]]{1,12}\]$', '', text)
    return text.strip()


def _date_from_filename(name: str) -> Optional[date]:
    match = re.search(r'(20\d{2})(\d{2})(\d{2})', name)
    if not match:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _is_valid_match_list_payload(js_content: str) -> bool:
    """识别真实比分脚本，拒绝验证码页、错误 HTML 和空壳响应。"""
    if not js_content or len(js_content) < 100:
        return False
    lowered = js_content[:2000].lower()
    if '<html' in lowered or '<!doctype' in lowered:
        return False
    if any(token in lowered for token in ('captcha', '验证码', 'access denied', 'forbidden')):
        return False
    return bool(re.search(r'A\[\d+\]=".*?"\.split\(\'\^\'\)', js_content, re.S))


def _parse_match_fields(fields: List[str]) -> Optional[MatchInfo]:
    """将字段数组解析为 MatchInfo 对象"""
    if len(fields) < 16:
        return None
    
    def get(i, default=''):
        return fields[i] if i < len(fields) else default
    
    match = MatchInfo()
    match.raw_fields = fields
    match.match_id = get(0)
    match.league_name = _clean_html(get(2))
    
    # 队伍名：[5]=主队 [8]=客队；fallback: [4]/[7]
    home_simp = _clean_html(get(4))
    match.home_team = home_simp if home_simp else _clean_html(get(5))
    away_simp = _clean_html(get(7))
    match.away_team = away_simp if away_simp else _clean_html(get(8))
    
    match.match_time_str = get(11)
    # field 43 是比赛所属年份；旧格式缺失时再回退到 field 12 的来源时间年份。
    explicit_year = get(43).strip()
    if re.fullmatch(r'20\d{2}', explicit_year):
        match.match_year = int(explicit_year)
    else:
        year_match = re.match(r'\s*(\d{4})\s*,', get(12))
        match.match_year = int(year_match.group(1)) if year_match else None
    match.match_state = int(get(13)) if get(13).lstrip('-').isdigit() else 0
    match.home_score = _safe_int(get(14))
    match.away_score = _safe_int(get(15))
    match.ht_home_score = _safe_int(get(16)) if get(16) != '' else 0
    match.ht_away_score = _safe_int(get(17)) if get(17) != '' else 0
    match.home_red = _safe_int(get(18))
    match.away_red = _safe_int(get(19))
    match.match_date = get(36)
    match.sclass_id = get(45)
    match.lottery_id = _clean_html(get(57))
    
    return match


def _clean_html(text: str) -> str:
    text = re.sub(r'<[^>]+>', '', text)
    return text.strip()


def _safe_int(val: str) -> int:
    try:
        return int(val) if val else 0
    except (ValueError, TypeError):
        return 0


def _script_source_candidates() -> List[tuple[str, Optional[str]]]:
    """返回去重后的脚本来源；环境变量中的来源优先。"""
    custom = os.getenv('FOOTBALL_MATCH_LIST_URLS', '')
    custom_urls = [u.strip() for u in re.split(r'[;,\r\n]+', custom) if u.strip()]
    urls = custom_urls + list(_BUILTIN_SCRIPT_SOURCES)
    result = []
    seen = set()
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        lower = url.lower()
        encoding = 'gbk' if lower.endswith('/bfdata.js') else None
        result.append((url, encoding))
    return result


def _fetch_static_schedule_window(
    base_date: Optional[date] = None,
) -> tuple[List[MatchInfo], List[str]]:
    """从独立静态赛程站点抓取比赛列表窗口，返回 (比赛, 错误摘要)。

    与 https://live.titan007.com/oldIndexall.aspx 的列表窗口一致：静态
    Next 页面本身就跨天（Next_YYYYMMDD.htm 含当日 10:00 之后 + 次日凌晨
    00:00-10:00 的赛程，与动态脚本的窗口相同），因此只抓当日 Next 页面
    即可覆盖整个列表；次日凌晨比赛属于该列表，不能按日历日过滤。Over
    页面只对已结束日期存在，当日的 Over_YYYYMMDD.htm 是 404 错误页，抓取
    失败仅记入错误摘要。
    """
    today = base_date or datetime.now(SITE_TIMEZONE).date()

    pages = [
        (f'{STATIC_SCHEDULE_ROOT}/Over_{today:%Y%m%d}.htm', today),
        (f'{STATIC_SCHEDULE_ROOT}/Next_{today:%Y%m%d}.htm', today),
    ]

    matches_by_id = {}
    errors = []
    for url, page_date in pages:
        try:
            html = fetch(
                url,
                referer='https://bf.titan007.com/',
                retries=2,
                headers={
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                    'Sec-Fetch-Dest': 'document',
                    'Sec-Fetch-Mode': 'navigate',
                    'Sec-Fetch-Site': 'same-origin',
                },
            )
        except FetchError as exc:
            errors.append(f'{url.rsplit("/", 1)[-1]}: {exc}')
            continue

        kind = 'over' if '/Over_' in url else 'next'
        parsed = parse_static_schedule_html(html, page_date, page_kind=kind)
        if not parsed:
            errors.append(f'{url.rsplit("/", 1)[-1]}: 页面可访问但未识别到带比赛ID的赛程行')
            continue
        for match in parsed:
            old = matches_by_id.get(match.match_id)
            # 同一比赛在 Next 与 Over 都出现时，优先保留状态更新、更完整的一条。
            if old is None or _match_completeness(match) >= _match_completeness(old):
                matches_by_id[match.match_id] = match

    matches = sorted(
        matches_by_id.values(),
        key=lambda m: (m.match_year or 0, m.match_date, m.match_time_str, m.match_id),
    )
    return matches, errors


def _match_completeness(match: MatchInfo) -> tuple[int, int, int]:
    return (
        1 if match.match_state != 0 else 0,
        1 if match.home_score or match.away_score or match.match_state == -1 else 0,
        len(match.raw_fields),
    )


def fetch_match_list(local_file=None) -> List[MatchInfo]:
    """
    从网络获取并解析比赛列表。

    结果与 https://live.titan007.com/oldIndexall.aspx 的列表一致：动态
    bfdata 脚本就是该页面的数据源，窗口覆盖“当日全天 + 次日凌晨 00:00-10:00”
    的比赛（含完场、未开始、进行中等全部状态）；动态全部失败时，静态回退
    也只抓当日 Next 页面（页面本身跨天，窗口与之一致），不再抓未来多天。

    titan007 偶尔会在未建立页面会话时直接断开脚本请求。这里先访问比分页
    获取 Cookie，再依次尝试 UTF-8、传统 GBK 脚本；HTTP 层还会在 Python
    TLS 被 WAF 断开时自动降级到系统 curl/curl.exe。
    """
    if local_file:
        return load_match_list_file(local_file)

    # 页面预热失败不应阻止后续脚本尝试；部分网络只允许直接访问静态脚本。
    try:
        fetch(
            MATCH_LIST_PAGE,
            referer='https://live.titan007.com/',
            retries=1,
            headers={
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Sec-Fetch-Dest': 'document',
                'Sec-Fetch-Mode': 'navigate',
                'Sec-Fetch-Site': 'same-origin',
            },
        )
    except FetchError:
        pass

    stamp = int(time.time() * 1000)
    candidates = _script_source_candidates()
    errors = []
    for base_url, encoding in candidates:
        separator = '&' if '?' in base_url else '?'
        # WAF 只放行带 r=007 标记的比分脚本请求：纯时间戳或空查询会被直接
        # 连接重置（实测 live.titan007.com/vbsxml/*.js 行为），因此缓存破坏
        # 参数必须带 r=007 前缀。
        url = f'{base_url}{separator}r=007{stamp}'
        try:
            js_content = fetch(
                url,
                referer=MATCH_LIST_PAGE,
                encoding=encoding,
                retries=2,
                headers=_SCRIPT_HEADERS,
            )
        except FetchError as exc:
            errors.append(f'{base_url.rsplit("/", 1)[-1]}: {exc}')
            continue

        if not _is_valid_match_list_payload(js_content):
            errors.append(f'{base_url.rsplit("/", 1)[-1]}: invalid/empty payload')
            continue

        matches = parse_match_list(js_content)
        if matches:
            return matches
        errors.append(f'{base_url.rsplit("/", 1)[-1]}: payload parsed to 0 matches')

    # 动态脚本的多个文件名常常实际落在同一后端集群；连接层全部 reset 后，
    # 改走 bf.titan007.com 的服务器端静态赛程页，而不是继续重试同一集群。
    static_matches, static_errors = _fetch_static_schedule_window()
    if static_matches:
        return static_matches
    errors.extend(static_errors)

    detail = ' | '.join(errors[-8:]) if errors else 'no candidate attempted'
    raise FetchError(f'比赛列表所有来源均失败: {detail}')


def fetch_match_list_with_meta(js_content: str) -> dict:
    """同时提取元数据"""
    meta = {}
    m = re.search(r'var matchcount=(\d+);', js_content)
    if m: meta['match_count'] = int(m.group(1))
    m = re.search(r'var sclasscount=(\d+);', js_content)
    if m: meta['sclass_count'] = int(m.group(1))
    m = re.search(r'var matchdate="([^"]*)";', js_content)
    if m: meta['match_date'] = m.group(1)
    m = re.search(r'var topLeagueIds="([^"]*)";', js_content)
    if m: meta['top_league_ids'] = m.group(1)
    meta['matches'] = parse_match_list(js_content)
    return meta
