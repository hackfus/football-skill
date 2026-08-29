"""
质量判断 — 各项检查实现

每个检查项输入 match 信息 + 数据库连接，输出 CheckResult：
    check_id / name / status(ok|warn|fail) / severity(critical|normal|info) / value / detail

检查项覆盖（对应架构.md 步骤二）：
    赔率是否存在、赔率是否过期、赔率是否足够、bookmaker 数量、
    历史比赛数量、赛事历史覆盖，另加基础信息与亚盘/大小球完整性。

所有阈值来自配置（config.json / 环境变量），不写死在源码中。
"""
import logging
import re
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

# 时间口径统一：北京时间 naive（Asia/Shanghai 本地时间去 tzinfo），
# 与爬虫 odds_1x2_change.event_time（naive +8h）一致，避免 tz-aware 比较报错。
_SHANGHAI = ZoneInfo("Asia/Shanghai")

_TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")  # HH:MM 且范围合法
_DATE_RE = re.compile(r"^\d{1,2}-\d{1,2}$")
_EVENT_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def now_beijing() -> datetime:
    """当前北京时间（naive，口径与 event_time 一致）。"""
    return datetime.now(_SHANGHAI).replace(tzinfo=None)


@dataclass
class CheckResult:
    check_id: str
    name: str
    status: str          # ok | warn | fail
    severity: str        # critical | normal | info（来自配置）
    value: Any = None    # 数值/结构化信息
    detail: str = ""     # 中文说明

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _ok(check_id: str, name: str, severity: str, value=None, detail: str = "") -> CheckResult:
    return CheckResult(check_id, name, "ok", severity, value, detail)


def _warn(check_id: str, name: str, severity: str, value=None, detail: str = "") -> CheckResult:
    return CheckResult(check_id, name, "warn", severity, value, detail)


def _fail(check_id: str, name: str, severity: str, value=None, detail: str = "") -> CheckResult:
    return CheckResult(check_id, name, "fail", severity, value, detail)


def _severity(cfg: dict, check_id: str) -> str:
    return cfg.get("severity", {}).get(check_id, "normal")


# ═══════════════════════════════════════════════════════════════
# 检查项 1：基础信息
# ═══════════════════════════════════════════════════════════════

def parse_kickoff(match: dict) -> Optional[datetime]:
    """由 match_year + match_date(M-D) + match_time_str(HH:MM) 计算开赛时刻（北京时间 naive）。"""
    md = match.get("match_date")
    ts = match.get("match_time_str")
    year = match.get("match_year")
    if not (md and ts and year):
        return None
    if not (_DATE_RE.match(str(md)) and _TIME_RE.match(str(ts))):
        return None
    month, day = (int(x) for x in str(md).split("-"))
    hh, mm = (int(x) for x in str(ts).split(":"))
    try:
        return datetime(int(year), month, day, hh, mm)
    except ValueError:
        return None


def check_kickoff_status(match: dict, cfg: dict, now: Optional[datetime] = None) -> CheckResult:
    """
    开赛时间检查：已过开赛时刻的比赛不进入分析。
    （matches.match_state 是抓取时点快照，凌晨运行时会残留"未开始"的昨日比赛，不可信）
    """
    cid = "kickoff_status"
    name = "开赛时间"
    sev = _severity(cfg, cid)
    now = now or now_beijing()

    kickoff = parse_kickoff(match)
    value = {"kickoff": kickoff.strftime("%Y-%m-%d %H:%M") if kickoff else None,
             "now": now.strftime("%Y-%m-%d %H:%M")}
    if kickoff is None:
        return _fail(cid, name, sev, value, "开赛时间无法解析，无法确认比赛未开赛")
    if now > kickoff:
        return _fail(cid, name, sev, value,
                     f"比赛已开赛（开赛 {value['kickoff']}，当前 {value['now']}），不进入分析")
    return _ok(cid, name, sev, value, f"开赛 {value['kickoff']}")


def check_basic_info(match: dict, cfg: dict) -> CheckResult:
    """主客队齐全、开赛时间可解析（match_date 按 M-D 不补零、时间 HH:MM）。"""
    name = "基础信息"
    cid = "basic_info"
    sev = _severity(cfg, cid)

    problems: list[str] = []
    if not match.get("home_team"):
        problems.append("主队缺失")
    if not match.get("away_team"):
        problems.append("客队缺失")
    if not (match.get("match_date") and _DATE_RE.match(str(match.get("match_date", "")))):
        problems.append(f"比赛日期无法解析: {match.get('match_date')!r}")
    if not (match.get("match_time_str") and _TIME_RE.match(str(match.get("match_time_str", "")))):
        problems.append(f"开赛时间无法解析: {match.get('match_time_str')!r}")

    value = {
        "home_team": match.get("home_team"),
        "away_team": match.get("away_team"),
        "match_date": match.get("match_date"),
        "match_time_str": match.get("match_time_str"),
        "league_name": match.get("league_name"),
        "sclass_id": match.get("sclass_id"),
    }
    if not problems:
        return _ok(cid, name, sev, value, "基础信息完整")
    # 主客队缺失视为数据异常（normal fail）；时间格式问题仅 warn
    if "主队缺失" in problems or "客队缺失" in problems:
        return _fail(cid, name, sev, value, "；".join(problems))
    return _warn(cid, name, sev, value, "；".join(problems))


# ═══════════════════════════════════════════════════════════════
# 检查项 2：欧赔存在性
# ═══════════════════════════════════════════════════════════════

def check_odds_1x2_exists(conn: sqlite3.Connection, match_id: str, cfg: dict) -> CheckResult:
    """odds_1x2 有记录、三向即时赔率非空、返还率合理。"""
    cid = "odds_1x2_exists"
    name = "欧赔存在性"
    sev = _severity(cfg, cid)

    rows = conn.execute(
        """SELECT company_id, company_name, init_home_win, init_draw, init_away_win,
                  live_home_win, live_draw, live_away_win, return_rate
           FROM odds_1x2 WHERE match_id = ?""",
        (match_id,),
    ).fetchall()

    if not rows:
        return _fail(cid, name, sev, {"rows": 0}, "无欧赔记录（odds_1x2 为空）")

    complete = 0
    init_complete = 0
    return_rates: list[float] = []
    for r in rows:
        if r["live_home_win"] and r["live_draw"] and r["live_away_win"]:
            complete += 1
        if r["init_home_win"] and r["init_draw"] and r["init_away_win"]:
            init_complete += 1
        if r["return_rate"]:
            return_rates.append(float(r["return_rate"]))

    total = len(rows)
    value = {
        "rows": total,
        "complete_companies": complete,
        "init_complete_companies": init_complete,
        "init_missing_ratio": round(1 - init_complete / total, 4),
        "avg_return_rate": round(sum(return_rates) / len(return_rates), 4) if return_rates else None,
    }

    if complete == 0:
        return _fail(cid, name, sev, value, "有欧赔记录但三向即时赔率全部为空")

    # 返还率：odds_1x2 存的是百分比口径（如 90.4 = 90.4%），外围 85-92%、体彩 65-70%
    problems: list[str] = []
    if value["init_missing_ratio"] > 0.5:
        problems.append(f"初盘缺失比例过高({value['init_missing_ratio']:.0%})")
    if value["avg_return_rate"] is not None:
        if value["avg_return_rate"] < 60.0:
            problems.append(f"平均返还率异常偏低({value['avg_return_rate']}%)")
        elif value["avg_return_rate"] > 110.0:
            problems.append(f"平均返还率异常偏高({value['avg_return_rate']}%)")
    if problems:
        return _warn(cid, name, sev, value, "；".join(problems))
    return _ok(cid, name, sev, value, f"{total} 家公司，{complete} 家三向完整")


# ═══════════════════════════════════════════════════════════════
# 检查项 3：欧赔 bookmaker 数量（critical）
# ═══════════════════════════════════════════════════════════════

def _distinct_company(conn: sqlite3.Connection, match_id: str, table: str) -> int:
    """对欧赔表按 company_id 优先、company_name 兜底去重（公司名脱敏无 ID 风险）。"""
    if table == "odds_1x2":
        row = conn.execute(
            """SELECT COUNT(DISTINCT COALESCE(NULLIF(company_id, ''), company_name))
               FROM odds_1x2 WHERE match_id = ?""",
            (match_id,),
        ).fetchone()
    else:
        row = conn.execute(
            f"SELECT COUNT(DISTINCT company_name) FROM {table} WHERE match_id = ?",
            (match_id,),
        ).fetchone()
    return int(row[0]) if row and row[0] else 0


def check_bookmaker_1x2_count(conn: sqlite3.Connection, match_id: str, cfg: dict) -> CheckResult:
    """欧赔独立 bookmaker 数量。"""
    cid = "bookmaker_1x2_count"
    name = "欧赔公司数量"
    sev = _severity(cfg, cid)
    n = _distinct_company(conn, match_id, "odds_1x2")
    minimum = int(cfg["min_bookmakers_1x2"])
    if n < minimum:
        return _fail(cid, name, sev, {"bookmakers": n, "min": minimum},
                     f"欧赔公司仅 {n} 家（要求 ≥ {minimum}）")
    return _ok(cid, name, sev, {"bookmakers": n, "min": minimum}, f"欧赔公司 {n} 家")


def check_bookmaker_asian_count(conn: sqlite3.Connection, match_id: str, cfg: dict) -> CheckResult:
    """亚盘/大小球当前盘独立公司数量。"""
    cid = "bookmaker_asian_count"
    name = "亚盘/大小球公司数量"
    sev = _severity(cfg, cid)
    asian = _distinct_company(conn, match_id, "odds_asian_current")
    overdown = _distinct_company(conn, match_id, "odds_overdown_current")
    min_asian = int(cfg["min_bookmakers_asian"])
    min_overdown = int(cfg["min_bookmakers_overdown"])
    value = {"asian": asian, "overdown": overdown, "min_asian": min_asian, "min_overdown": min_overdown}

    problems = []
    if asian < min_asian:
        problems.append(f"亚盘公司仅 {asian} 家（要求 ≥ {min_asian}）")
    if overdown < min_overdown:
        problems.append(f"大小球公司仅 {overdown} 家（要求 ≥ {min_overdown}）")
    if problems:
        return _fail(cid, name, sev, value, "；".join(problems))
    return _ok(cid, name, sev, value, f"亚盘 {asian} 家，大小球 {overdown} 家")


# ═══════════════════════════════════════════════════════════════
# 检查项 4：赔率新鲜度（是否过期）
# ═══════════════════════════════════════════════════════════════

def _parse_event_time(text: str) -> Optional[datetime]:
    if not text or not _EVENT_TIME_RE.match(text):
        return None
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def check_odds_freshness(conn: sqlite3.Connection, match_id: str, cfg: dict,
                         now: Optional[datetime] = None) -> CheckResult:
    """
    最新欧赔快照距当前时间的分钟数；同时比对 odds_1x2 当前值与快照末行
    （数据字典风险 6：当前值 ≠ 最新快照，跨市场比较应以当前值为准）。
    """
    cid = "odds_freshness"
    name = "赔率新鲜度"
    sev = _severity(cfg, cid)
    now = now or now_beijing()

    row = conn.execute(
        "SELECT MAX(event_time) FROM odds_1x2_change WHERE match_id = ?", (match_id,)
    ).fetchone()
    latest_raw = row[0] if row else None
    latest = _parse_event_time(latest_raw)

    if latest is None:
        return _fail(cid, name, sev, {"minutes_since_update": None},
                     "无赔率变化快照（odds_1x2_change 为空），无法确认新鲜度")

    minutes = int((now - latest).total_seconds() // 60)
    expiry = int(cfg["odds_expiry_minutes"])
    stale_warn = int(cfg["odds_stale_warn_minutes"])
    value = {"latest_event_time": latest.strftime("%Y-%m-%d %H:%M:%S"),
             "minutes_since_update": minutes,
             "expiry_minutes": expiry}

    # 当前值 vs 快照末行：主胜概率偏差 > 5pp 提示。
    # 口径：odds_1x2 与 odds_1x2_change 的 home_prob 均为百分比（48.8 = 48.8%）。
    snap_row = conn.execute(
        """SELECT AVG(home_prob) AS p FROM (
               SELECT home_prob FROM odds_1x2_change
               WHERE match_id = ? AND home_prob IS NOT NULL
               ORDER BY event_time DESC LIMIT 30)""",
        (match_id,),
    ).fetchone()
    cur_row = conn.execute(
        "SELECT AVG(home_prob) AS p FROM odds_1x2 WHERE match_id = ? AND home_prob IS NOT NULL",
        (match_id,),
    ).fetchone()
    snap_p, cur_p = (snap_row["p"] if snap_row else None), (cur_row["p"] if cur_row else None)
    drift = None
    if snap_p is not None and cur_p is not None:
        drift = round(abs(float(cur_p) - float(snap_p)), 2)  # 同为百分比口径
        value["current_vs_snapshot_home_prob_drift_pp"] = drift

    problems: list[str] = []
    if minutes > expiry:
        problems.append(f"距最新快照 {minutes} 分钟，超过过期阈值 {expiry} 分钟")
    elif minutes > stale_warn:
        problems.append(f"距最新快照 {minutes} 分钟，超过预警阈值 {stale_warn} 分钟")
    if drift is not None and drift > 5.0:
        problems.append(f"当前值 vs 快照末行主胜概率偏差 {drift:.1f}pp")

    if minutes > expiry:
        return _fail(cid, name, sev, value, problems[0])
    if problems:
        return _warn(cid, name, sev, value, "；".join(problems))
    return _ok(cid, name, sev, value, f"{minutes} 分钟前更新")


# ═══════════════════════════════════════════════════════════════
# 检查项 5：赔率充足度（快照数量）
# ═══════════════════════════════════════════════════════════════

def check_odds_sufficiency(conn: sqlite3.Connection, match_id: str, cfg: dict) -> CheckResult:
    """欧赔/亚盘/大小球变化快照行数是否足够支撑轨迹分析。"""
    cid = "odds_sufficiency"
    name = "赔率充足度"
    sev = _severity(cfg, cid)

    counts = {}
    for table, key in (("odds_1x2_change", "snapshots_1x2"),
                       ("odds_asian_change", "snapshots_asian"),
                       ("odds_overdown_change", "snapshots_overdown")):
        row = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE match_id = ?", (match_id,)).fetchone()
        counts[key] = int(row[0]) if row else 0

    mins = {
        "snapshots_1x2": int(cfg["min_1x2_snapshots"]),
        "snapshots_asian": int(cfg["min_asian_snapshots"]),
        "snapshots_overdown": int(cfg["min_overdown_snapshots"]),
    }
    value = {**counts, **mins}

    problems = []
    for key in ("snapshots_1x2", "snapshots_asian", "snapshots_overdown"):
        if counts[key] < mins[key]:
            problems.append(f"{key}: {counts[key]} 条（要求 ≥ {mins[key]}）")
    if problems:
        return _fail(cid, name, sev, value, "快照不足：" + "；".join(problems))
    return _ok(cid, name, sev, value, f"1x2 {counts['snapshots_1x2']} 条，亚盘 {counts['snapshots_asian']} 条，大小球 {counts['snapshots_overdown']} 条")


# ═══════════════════════════════════════════════════════════════
# 检查项 6：亚盘/大小球当前盘完整性
# ═══════════════════════════════════════════════════════════════

def check_asian_overdown_current(conn: sqlite3.Connection, match_id: str, cfg: dict) -> CheckResult:
    """亚盘/大小球当前盘存在、未全部封盘、盘口数值可解析。"""
    cid = "asian_overdown_current"
    name = "亚盘/大小球当前盘"
    sev = _severity(cfg, cid)

    def _summary(table: str, line_col: str) -> dict:
        rows = conn.execute(
            f"""SELECT COUNT(*) AS n, COALESCE(SUM(is_closed), 0) AS closed,
                       COALESCE(SUM(CASE WHEN {line_col} IS NULL THEN 1 ELSE 0 END), 0) AS null_line
                FROM {table} WHERE match_id = ?""",
            (match_id,),
        ).fetchone()
        n, closed, null_line = int(rows["n"]), int(rows["closed"]), int(rows["null_line"])
        return {"count": n, "closed": closed, "null_line": null_line}

    asian = _summary("odds_asian_current", "live_handicap_value")
    overdown = _summary("odds_overdown_current", "live_total_line_value")
    value = {"asian": asian, "overdown": overdown}

    if asian["count"] == 0 and overdown["count"] == 0:
        return _fail(cid, name, sev, value, "亚盘与大小球当前盘均无数据")

    problems = []
    if asian["count"] > 0 and asian["closed"] == asian["count"]:
        problems.append("亚盘全部封盘")
    if overdown["count"] > 0 and overdown["closed"] == overdown["count"]:
        problems.append("大小球全部封盘")
    if asian["count"] > 0 and asian["null_line"] / asian["count"] > 0.5:
        problems.append("亚盘盘口数值大面积缺失")
    if overdown["count"] > 0 and overdown["null_line"] / overdown["count"] > 0.5:
        problems.append("大小球盘口数值大面积缺失")
    if problems:
        return _warn(cid, name, sev, value, "；".join(problems))
    return _ok(cid, name, sev, value, f"亚盘 {asian['count']} 家，大小球 {overdown['count']} 家")


# ═══════════════════════════════════════════════════════════════
# 检查项 7/8：历史比赛数量 / 赛事历史覆盖（info 级，仅提示）
# ═══════════════════════════════════════════════════════════════

def check_history_matches(match: dict, history: Optional[dict], cfg: dict) -> CheckResult:
    """该联赛在历史数据库中的完赛场次合计。"""
    cid = "history_matches"
    name = "历史比赛数量"
    sev = _severity(cfg, cid)
    minimum = int(cfg["min_history_matches"])

    if history is None:
        return _warn(cid, name, sev, {"finished_total": 0, "min": minimum},
                     f"历史数据库未收录该联赛（sclass_id={match.get('sclass_id')}），无历史场次参考")
    finished = history["finished_total"]
    value = {"finished_total": finished, "match_total": history["match_total"], "min": minimum}
    if finished < minimum:
        return _warn(cid, name, sev, value, f"历史完赛场次仅 {finished} 场（建议 ≥ {minimum}），历史样本偏少")
    return _ok(cid, name, sev, value, f"历史完赛场次 {finished} 场")


def check_history_coverage(match: dict, history: Optional[dict], cfg: dict) -> CheckResult:
    """赛事历史覆盖：赛季数、最新赛季赛果覆盖率、trainable 标记。"""
    cid = "history_coverage"
    name = "赛事历史覆盖"
    sev = _severity(cfg, cid)

    if history is None:
        return _warn(cid, name, sev, {"season_count": 0},
                     "无历史数据：该联赛未被历史数据库收录，模型训练样本缺失")
    min_seasons = int(cfg["min_history_seasons"])
    min_coverage = float(cfg["min_score_coverage"])
    value = {
        "season_count": history["season_count"],
        "latest_season": history["latest_season"],
        "score_coverage_ratio": history["latest_score_coverage_ratio"],
        "trainable": history["latest_trainable"],
        "min_seasons": min_seasons,
        "min_score_coverage": min_coverage,
    }

    problems = []
    if history["season_count"] < min_seasons:
        problems.append(f"历史赛季仅 {history['season_count']} 个（建议 ≥ {min_seasons}）")
    ratio = history["latest_score_coverage_ratio"]
    if ratio is not None and ratio < min_coverage:
        problems.append(f"最新赛季赛果覆盖率 {ratio:.0%}（建议 ≥ {min_coverage:.0%}）")
    if not history["latest_trainable"]:
        problems.append("最新赛季标注为不可用于训练")
    if problems:
        return _warn(cid, name, sev, value, "；".join(problems))
    return _ok(cid, name, sev, value,
               f"{history['season_count']} 个赛季，最新覆盖率 {ratio:.0%}" if ratio is not None
               else f"{history['season_count']} 个赛季")


# ═══════════════════════════════════════════════════════════════
# 统一入口
# ═══════════════════════════════════════════════════════════════

def run_all_checks(conn: sqlite3.Connection, match: dict, cfg: dict,
                   history: Optional[dict], now: Optional[datetime] = None) -> list[CheckResult]:
    """对一场比赛执行全部检查，返回 CheckResult 列表（顺序稳定）。"""
    match_id = str(match["match_id"])
    return [
        check_kickoff_status(match, cfg, now=now),
        check_basic_info(match, cfg),
        check_odds_1x2_exists(conn, match_id, cfg),
        check_bookmaker_1x2_count(conn, match_id, cfg),
        check_bookmaker_asian_count(conn, match_id, cfg),
        check_odds_freshness(conn, match_id, cfg, now=now),
        check_odds_sufficiency(conn, match_id, cfg),
        check_asian_overdown_current(conn, match_id, cfg),
        check_history_matches(match, history, cfg),
        check_history_coverage(match, history, cfg),
    ]
