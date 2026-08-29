"""
足球分析工具 - 比赛分析页解析器 (v2)
从 zq.titan007.com/analysis/{id}cn.htm 抓取数据
可提取：场地/天气/温度/媒体预测/积分排名/未来赛程/赛季统计
不可提取（JS动态加载）：交锋往绩/近期战绩/阵容伤病
"""
import re
import json
import logging
import html as html_lib
from dataclasses import dataclass, field
from typing import List, Optional
from .fetcher import fetch, FetchError

logger = logging.getLogger(__name__)

ANALYSIS_URL = 'https://zq.titan007.com/analysis/{match_id}cn.htm'
ANALYSIS_SB_URL = 'https://zq.titan007.com/analysis/{match_id}sb.htm'

# ── 抓取结果状态常量 ──
SUCCESS = "success"
PARTIAL = "partial"
FAILED = "failed"
NO_DATA = "no_data"
INVALID_RESPONSE = "invalid_response"


@dataclass
class LeagueStanding:
    team_name: str = ''
    total_played: int = 0
    total_win: int = 0
    total_draw: int = 0
    total_lose: int = 0
    total_goals_for: int = 0
    total_goals_against: int = 0
    total_goal_diff: int = 0
    total_points: int = 0
    total_rank: str = ''
    total_win_rate: str = ''


@dataclass
class FutureFixture:
    date: str = ''
    league: str = ''
    matchup: str = ''
    days_away: str = ''


@dataclass
class AnalysisData:
    match_id: str = ''
    home_team: str = ''
    away_team: str = ''
    league_name: str = ''
    match_time: str = ''
    venue: str = ''
    weather: str = ''
    temperature: str = ''
    media_prediction: str = ''
    home_standing: Optional[LeagueStanding] = None
    away_standing: Optional[LeagueStanding] = None
    home_future: List[FutureFixture] = field(default_factory=list)
    away_future: List[FutureFixture] = field(default_factory=list)
    home_season_stats: str = ''
    away_season_stats: str = ''
    home_comparison: str = ''       # 数据对比 - 主队近期战绩 JSON (~48条)
    away_comparison: str = ''       # 数据对比 - 客队近期战绩 JSON (~48条)
    h2h_data: str = ''              # 交锋往绩 JSON (v_data, ~10条)
    home_recent2: str = ''          # 主队近2赛季数据 JSON (h2_data, ~30条)
    away_recent2: str = ''          # 客队近2赛季数据 JSON (a2_data, ~30条)
    home_team_id: str = ''          # sb.htm 中的主队ID
    away_team_id: str = ''          # sb.htm 中的客队ID
    source_url: str = ''
    source_raw: str = ''
    sb_source_url: str = ''
    sb_source_raw: str = ''
    # 用于跟踪哪些字段是从 sb.htm 获取的，以便字段级合并
    _sb_fields_ok: bool = False


@dataclass
class FetchResult:
    """结构化抓取结果"""
    status: str = FAILED
    data: Optional[AnalysisData] = None
    errors: list[str] = field(default_factory=list)
    parsed_count: int = 0
    expected_count: int | None = None
    source_valid: bool = False


def _is_valid_analysis_response(html: str) -> bool:
    """检查分析页面是否为有效响应"""
    if not html or len(html) < 200:
        return False
    invalid_markers = ['请输入验证码', '验证码', 'captcha',
                       '系统维护', '网站维护', '正在维护',
                       '403 Forbidden', 'Access Denied', 'too many requests']
    for marker in invalid_markers:
        if marker.lower() in html.lower():
            return False
    # 检查是否包含分析页面关键标记
    if '分析' not in html and '数据分析' not in html:
        return False
    return True


def fetch_analysis(match_id: str) -> FetchResult:
    """抓取分析数据（含 sb.htm 子页面），返回结构化结果"""
    url = ANALYSIS_URL.format(match_id=match_id)
    try:
        html = fetch(url, referer='https://live.titan007.com/')
    except FetchError as e:
        return FetchResult(status=FAILED, errors=[str(e)], source_valid=False)

    if not _is_valid_analysis_response(html):
        return FetchResult(status=INVALID_RESPONSE, errors=['分析页面无效（验证码/维护页）'], source_valid=False)

    try:
        data = parse_analysis(match_id, html)
        data.source_url = url
        data.source_raw = html
    except Exception as e:
        logger.exception("分析页面解析失败 [%s]", match_id)
        return FetchResult(status=FAILED, errors=[f'解析失败: {e}'], source_valid=True)

    return FetchResult(
        status=SUCCESS,
        data=data,
        parsed_count=1,
        source_valid=True,
    )


def fetch_sb_data(match_id: str) -> Optional[AnalysisData]:
    """
    单独抓取 sb.htm 数据，返回只含 sb 字段的 AnalysisData。
    若失败返回 None，不会抛出异常。
    """
    url = ANALYSIS_SB_URL.format(match_id=match_id)
    try:
        sb_html = fetch(url, referer='https://zq.titan007.com/', timeout=10)
    except FetchError:
        return None
    except Exception as e:
        logger.warning("sb.htm 抓取异常 [%s]: %s", match_id, e)
        return None

    # 验证响应
    if not _is_valid_analysis_response(sb_html):
        logger.warning("sb.htm 响应无效 [%s]", match_id)
        return None

    try:
        data = AnalysisData(
            match_id=match_id,
            sb_source_url=url,
            sb_source_raw=sb_html,
        )
        _extract_sb_data(data, sb_html)
        data._sb_fields_ok = True
        return data
    except Exception as e:
        logger.exception("sb.htm 解析异常 [%s]", match_id)
        return None


def parse_analysis(match_id: str, html: str) -> AnalysisData:
    data = AnalysisData(match_id=match_id)

    # ── 标题：队伍名 ──
    m = re.search(r'<title>([^<]+)', html)
    if m:
        title = m.group(1)
        # 格式: "莫斯科斯巴达 VS 克拉斯诺达尔(2024-2025赛季俄超)-数据分析-球探体育"
        parts = title.split('VS')
        if len(parts) == 2:
            data.home_team = parts[0].strip()
            data.away_team = parts[1].split('(')[0].strip()
        # 联赛名
        m2 = re.search(r'\(([^)]+赛季[^)]*)\)', title)
        if m2:
            data.league_name = m2.group(1)

    # ── 比赛时间 ──
    m = re.search(r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})', html)
    if m:
        data.match_time = m.group(1)

    # ── 场地 ──
    m = re.search(r'场地[：:]\s*([^<]+)', html)
    if m:
        data.venue = m.group(1).strip()

    # ── 天气 & 温度 ──
    m = re.search(r'天气[：:]\s*([^<&]+)', html)
    if m:
        data.weather = m.group(1).strip().rstrip(';').rstrip()
    m = re.search(r'温度[：:]\s*([^<&]+)', html)
    if m:
        data.temperature = m.group(1).strip()

    # ── 媒体预测 ──
    # 格式: "信心指数 - 和局 对赛成绩 - 莫斯科斯巴达 6胜 4负 两队实力接近..."
    m = re.search(r'信心指数\s*[-–—]\s*([^<]+)', html)
    if m:
        prediction = m.group(1).strip()
        # 也尝试提取后面的完整文本
        m2 = re.search(r'信心指数[^<]*?</font>\s*([^<]+)', html)
        if m2:
            prediction = prediction + ' ' + m2.group(1).strip()
        data.media_prediction = prediction

    # ── 联赛积分排名 ──
    standings = _extract_standings(html)
    if len(standings) >= 1:
        data.home_standing = standings[0]
    if len(standings) >= 2:
        data.away_standing = standings[1]

    # ── 未来赛程 ──
    future_blocks = _extract_future_fixtures(html)
    if len(future_blocks) >= 1:
        data.home_future = future_blocks[0]
    if len(future_blocks) >= 2:
        data.away_future = future_blocks[1]

    # ── 赛季数据统计 ──
    # 用文本标记切分左右列
    idx = html.find('赛季数据统计比较')
    if idx >= 0:
        chunk = html[idx:idx+12000]

        # 主队：从 "主队战绩统计" 到 "客队战绩统计"
        home_start = chunk.find('主队战绩统计')
        away_marker = chunk.find('客队战绩统计')
        if home_start >= 0:
            home_end = away_marker if away_marker > home_start else len(chunk)
            raw_home = chunk[home_start:home_end]
            raw_home = re.sub(r'<[^>]+>', ' ', raw_home)
            raw_home = re.sub(r'&nbsp;', ' ', raw_home)
            raw_home = re.sub(r'\s+', ' ', raw_home).strip()
            data.home_season_stats = raw_home[:2000]

        # 客队：从 "客队战绩统计" 到页尾标记
        if away_marker >= 0:
            raw_away = chunk[away_marker:]
            raw_away = re.sub(r'<[^>]+>', ' ', raw_away)
            raw_away = re.sub(r'&nbsp;', ' ', raw_away)
            raw_away = re.sub(r'\s+', ' ', raw_away).strip()
            # 截断在页尾标记之前（遍历所有已知标记取最早位置）
            cut_pos = len(raw_away)
            for cutoff in ['以上资料仅供', 'All Rights', '声明：本网', 'Copyright (c)']:
                idx = raw_away.find(cutoff)
                if idx > 0 and idx < cut_pos:
                    cut_pos = idx
            if cut_pos < len(raw_away):
                raw_away = raw_away[:cut_pos].strip()
            data.away_season_stats = raw_away[:2000]

    # ── sb.htm 数据（数据对比 + 交锋往绩 + 近2赛季近况）──
    sb_data = fetch_sb_data(match_id)
    if sb_data:
        data.home_comparison = sb_data.home_comparison
        data.away_comparison = sb_data.away_comparison
        data.h2h_data = sb_data.h2h_data
        data.home_recent2 = sb_data.home_recent2
        data.away_recent2 = sb_data.away_recent2
        data.home_team_id = sb_data.home_team_id
        data.away_team_id = sb_data.away_team_id
        data.sb_source_url = sb_data.sb_source_url
        data.sb_source_raw = sb_data.sb_source_raw
        data._sb_fields_ok = sb_data._sb_fields_ok

    return data


def _extract_js_var_array(text: str, var_name: str) -> Optional[str]:
    """通过括号匹配提取 JS 数组变量 var xxx = [...]; 的完整数组内容"""
    pattern = rf'var\s+{var_name}\s*=\s*'
    m = re.search(pattern, text)
    if not m:
        return None
    start = m.end()
    depth = 0
    i = start
    while i < len(text):
        if text[i] == '[':
            depth += 1
        elif text[i] == ']':
            depth -= 1
            if depth == 0:
                return text[start:i+1]
        i += 1
    return None


def _extract_sb_data(data: AnalysisData, sb_html: str):
    """从 sb.htm 提取所有可用 JS 数组数据"""
    scripts = re.findall(r'<script[^>]*>(.*?)</script>', sb_html, re.DOTALL)
    for s in scripts:
        # h2h 队伍 ID
        ht_m = re.search(r'var h2h_home\s*=\s*(\d+)', s)
        gt_m = re.search(r'var h2h_away\s*=\s*(\d+)', s)
        if ht_m:
            data.home_team_id = ht_m.group(1)
        if gt_m:
            data.away_team_id = gt_m.group(1)

        # 数据对比（全部近况）
        for var_name, attr in [('h_data', 'home_comparison'),
                                ('a_data', 'away_comparison'),
                                ('v_data', 'h2h_data'),
                                ('h2_data', 'home_recent2'),
                                ('a2_data', 'away_recent2')]:
            raw = _extract_js_var_array(s, var_name)
            if raw:
                records = _parse_js_array(raw)
                if records:
                    setattr(data, attr, json.dumps(records, ensure_ascii=False))

        if any(_extract_js_var_array(s, v) for v in ['h_data', 'a_data']):
            break


def _analysis_cell_text(value: str) -> str:
    text = re.sub(r'<script\b[^>]*>.*?</script>', ' ', value or '', flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<style\b[^>]*>.*?</style>', ' ', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<[^>]+>', ' ', text)
    return re.sub(r'\s+', ' ', html_lib.unescape(text).replace('\xa0', ' ')).strip()


def _extract_standings(html: str) -> List[LeagueStanding]:
    """提取主客队积分排名。

    原实现的正则少捕获了“排名”列，却访问了第 10 个分组；即使匹配成功也会
    IndexError。这里改为逐行、逐单元格解析，兼容单元格中的链接和样式标签。
    """
    marker_positions = [p for marker in ('联赛积分排名', '积分排名') if (p := html.find(marker)) >= 0]
    region = html[min(marker_positions):min(marker_positions) + 30000] if marker_positions else html
    standings: List[LeagueStanding] = []

    for row_html in re.findall(r'<tr\b[^>]*>(.*?)</tr>', region, re.DOTALL | re.IGNORECASE):
        cells = [
            _analysis_cell_text(cell)
            for cell in re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]>', row_html, re.DOTALL | re.IGNORECASE)
        ]
        try:
            total_idx = next(i for i, value in enumerate(cells) if value in ('总', '總'))
        except StopIteration:
            continue
        tail = cells[total_idx + 1:]
        if len(tail) < 9:
            continue

        numeric: list[int] = []
        numeric_end = 0
        for i, value in enumerate(tail):
            normalized = value.replace('+', '').strip()
            if re.fullmatch(r'-?\d+', normalized):
                numeric.append(int(normalized))
                numeric_end = i + 1
                if len(numeric) == 8:
                    break
            elif numeric:
                break
        if len(numeric) < 8:
            continue

        remainder = tail[numeric_end:]
        rate_idx = next((i for i, value in enumerate(remainder) if re.fullmatch(r'[\d.]+%', value)), None)
        win_rate = remainder[rate_idx] if rate_idx is not None else ''
        rank = remainder[rate_idx - 1] if rate_idx is not None and rate_idx > 0 else ''

        st = LeagueStanding(
            total_played=numeric[0], total_win=numeric[1], total_draw=numeric[2],
            total_lose=numeric[3], total_goals_for=numeric[4],
            total_goals_against=numeric[5], total_goal_diff=numeric[6],
            total_points=numeric[7], total_rank=rank, total_win_rate=win_rate,
        )
        standings.append(st)
        if len(standings) == 2:
            break
    return standings


def _split_top_level(s: str) -> List[str]:
    """在顶层（不在引号/括号内）按逗号分割字符串"""
    parts = []
    depth = 0
    in_quote = False
    current = []
    for ch in s:
        if ch == "'" and (not current or current[-1] != '\\'):
            in_quote = not in_quote
            current.append(ch)
        elif not in_quote and ch in '[]':
            depth += 1 if ch == '[' else -1
            current.append(ch)
        elif not in_quote and ch == ',' and depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)
    rest = ''.join(current).strip()
    if rest:
        parts.append(rest)
    return parts


def _parse_js_array(js_str: str) -> List[dict]:
    """
    将 JS 数组字符串解析为 dict 列表。
    使用括号匹配 + 逗号分割，比纯正则更健壮。
    """
    records = []
    inner = js_str.strip()
    if inner.startswith('[') and inner.endswith(']'):
        inner = inner[1:-1]

    # 顶层分割出各个记录
    record_strs = _split_top_level(inner)

    for entry_str in record_strs:
        entry_str = entry_str.strip()
        if entry_str.startswith('[') and entry_str.endswith(']'):
            entry_str = entry_str[1:-1]
        else:
            continue

        fields = _split_top_level(entry_str)
        n = len(fields)

        if n < 11:
            continue

        def clean_name(raw: str) -> str:
            name = raw.strip().strip("'")
            name = re.sub(r'<[^>]+>', '', name)
            name = re.sub(r'^\d+|\d+$', '', name)
            name = re.sub(r'(?<=[\u4e00-\u9fff])\d+|\d+(?=[\u4e00-\u9fff])', '', name)
            return name.strip()

        def strip_quote(v: str) -> str:
            v = v.strip()
            if v.startswith("'") and v.endswith("'"):
                return v[1:-1]
            return v

        def safe_int(v, default=0):
            v = strip_quote(v)
            try:
                return int(v) if v else default
            except (ValueError, TypeError):
                return default

        record = {
            'date': strip_quote(fields[0]) if n > 0 else '',
            'league_id': strip_quote(fields[1]) if n > 1 else '',
            'league': strip_quote(fields[2]) if n > 2 else '',
            'home_team_id': strip_quote(fields[4]) if n > 4 else '',
            'team': clean_name(fields[5]) if n > 5 else '',
            'away_team_id': strip_quote(fields[6]) if n > 6 else '',
            'opponent': clean_name(fields[7]) if n > 7 else '',
            'home_goals': safe_int(fields[8]) if n > 8 else 0,
            'away_goals': safe_int(fields[9]) if n > 9 else 0,
            'ht_score': strip_quote(fields[10]) if n > 10 else '',
            'handicap': strip_quote(fields[11]) if n > 11 else '',
            'match_id': strip_quote(fields[15]) if n > 15 else '',
            'home_corners': safe_int(fields[16]) if n > 16 else 0,
            'away_corners': safe_int(fields[17]) if n > 17 else 0,
            'home_yellow': safe_int(fields[20]) if n > 20 else 0,
            'away_yellow': safe_int(fields[21]) if n > 21 else 0,
        }
        records.append(record)

    return records


def _extract_future_fixtures(html: str) -> List[List[FutureFixture]]:
    """提取两队未来赛程，兼容链接/图片/嵌套标签。

    每个包含日期和“相隔 N 天”的表格被视为一支队伍的赛程；若页面没有清晰的
    table 边界，则回退为按出现顺序每 5 场分组。
    """
    marker_positions = [p for marker in ('未来五场', '未来赛程') if (p := html.find(marker)) >= 0]
    if not marker_positions:
        return []
    chunk = html[min(marker_positions):min(marker_positions) + 35000]

    def parse_rows(fragment: str) -> List[FutureFixture]:
        fixtures: List[FutureFixture] = []
        for row_html in re.findall(r'<tr\b[^>]*>(.*?)</tr>', fragment, re.DOTALL | re.IGNORECASE):
            cells = [
                _analysis_cell_text(cell)
                for cell in re.findall(r'<td\b[^>]*>(.*?)</td>', row_html, re.DOTALL | re.IGNORECASE)
            ]
            date_idx = next((i for i, value in enumerate(cells)
                             if re.fullmatch(r'(?:\d{4}[-/])?\d{1,2}[-/]\d{1,2}', value)), None)
            if date_idx is None:
                continue
            days_idx = next((i for i in range(len(cells) - 1, date_idx, -1)
                             if re.search(r'\d+\s*天', cells[i])), None)
            if date_idx + 2 >= len(cells):
                continue
            league = cells[date_idx + 1]
            candidate_end = days_idx if days_idx is not None else len(cells)
            matchup = next((value for value in cells[date_idx + 2:candidate_end] if value), '')
            if not matchup:
                continue
            fixtures.append(FutureFixture(
                date=cells[date_idx], league=league, matchup=matchup,
                days_away=cells[days_idx] if days_idx is not None else '',
            ))
        return fixtures

    groups: List[List[FutureFixture]] = []
    for table_html in re.findall(r'<table\b[^>]*>.*?</table>', chunk, re.DOTALL | re.IGNORECASE):
        fixtures = parse_rows(table_html)
        if fixtures:
            groups.append(fixtures[:5])
            if len(groups) == 2:
                return groups

    all_fixtures = parse_rows(chunk)
    if all_fixtures:
        groups = [all_fixtures[:5]]
        if len(all_fixtures) > 5:
            groups.append(all_fixtures[5:10])
    return groups
