"""
Market Engine — 市场特征（只读 football.db 赔率，永不修改 P_model）

六组 feature（架构.md）：
  1. 当前市场：P_market（去水共识）、overround、consensus、dispersion
  2. 1X2 Movement：home/draw/away_probability_delta（初盘→即时）
  3. Asian Handicap：open_line、current_line、line_delta、home_price_delta、away_price_delta
  4. O/U：open_total、current_total、total_delta、over_price_delta、under_price_delta
  5. Movement Structure：velocity、acceleration、reversal、volatility（赔率轨迹）
  6. Cross-market：1X2↔AH、1X2↔OU、AH↔OU alignment、bookmaker divergence

口径统一：odds_1x2 与 odds_1x2_change 的概率均为百分比（48.8=48.8%），
引擎去水自算、轨迹统一转小数（÷100）后计算。
缺数据组 → {"unavailable": true, "reason": ...}，不抛错。
"""
import functools
import logging
import sqlite3
import statistics
from collections import Counter
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

_EVENT_TIME_FMT = "%Y-%m-%d %H:%M:%S"


@functools.lru_cache(maxsize=1 << 16)
def _parse_ts(text: Optional[str]) -> Optional[datetime]:
    """时间戳解析（缓存，2026-08-16 性能优化）。

    profile：全量 612 场 pipeline 中 strptime 被调用 37 万+ 次
    （_trajectory_stats 逐报价轨迹解析），占 Stage 4 耗时约 35%。
    同一数据源的时间戳是重复字符串 → lru_cache 命中后几乎免费。
    """
    if not text:
        return None
    try:
        return datetime.strptime(text, _EVENT_TIME_FMT)
    except ValueError:
        return None


def _devig_prob(odds: tuple) -> Optional[tuple]:
    """三向赔率 → 去水概率（小数）；任一赔率无效返回 None。"""
    if not odds or any(not o or o <= 1 for o in odds):
        return None
    inv = [1.0 / o for o in odds]
    s = sum(inv)
    return tuple(round(x / s, 6) for x in inv)


def _overround(odds: tuple) -> Optional[float]:
    if not odds or any(not o or o <= 1 for o in odds):
        return None
    return round(sum(1.0 / o for o in odds), 4)


def _mean(xs: list[float]) -> Optional[float]:
    return round(statistics.mean(xs), 6) if xs else None


def _stdev(xs: list[float]) -> Optional[float]:
    return round(statistics.stdev(xs), 6) if len(xs) >= 2 else None


def _mode(xs: list[float]) -> Optional[float]:
    if not xs:
        return None
    return Counter(xs).most_common(1)[0][0]


class MarketEngine:
    def __init__(self, conn: sqlite3.Connection, cfg: dict):
        self.conn = conn
        self.cfg = cfg
        self.min_companies = int(cfg["market"]["min_companies"])
        self.velocity_window = int(cfg["market"]["movement_velocity_window"])

    # ═══════════════════════════════════════════════════════════
    # 数据加载
    # ═══════════════════════════════════════════════════════════

    def _load_1x2(self, match_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT company_id, company_name, init_home_win, init_draw, init_away_win,
                      live_home_win, live_draw, live_away_win, home_prob
               FROM odds_1x2 WHERE match_id = ?""",
            (match_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def _load_asian_current(self, match_id: str) -> list[dict]:
        # 只取未封盘公司（is_closed=0）：封盘报价陈旧，不参与共识/对齐
        rows = self.conn.execute(
            """SELECT company_name, is_closed,
                      init_handicap_value, init_home_water, init_away_water,
                      live_handicap_value, live_home_water, live_away_water
               FROM odds_asian_current WHERE match_id = ? AND is_closed = 0""",
            (match_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def _load_overdown_current(self, match_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT company_name, is_closed,
                      init_total_line_value, init_over_water, init_under_water,
                      live_total_line_value, live_over_water, live_under_water
               FROM odds_overdown_current WHERE match_id = ? AND is_closed = 0""",
            (match_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def _load_1x2_trajectory(self, match_id: str) -> list[dict]:
        # 只取赛前快照（is_pre_match=1），避免在赛比赛的走地盘快照污染轨迹特征；
        # 快照表含全部公司混合序列 → 按时间点聚合取均值（共识轨迹），
        # 避免公司间差异污染 reversal/volatility
        rows = self.conn.execute(
            """SELECT event_time, AVG(home_prob) AS home_prob
               FROM odds_1x2_change
               WHERE match_id = ? AND home_prob IS NOT NULL AND is_pre_match = 1
               GROUP BY event_time ORDER BY event_time""",
            (match_id,),
        ).fetchall()
        # 快照 home_prob 为百分比口径（48.8 = 48.8%），统一转小数
        return [{"ts": r["event_time"], "value": r["home_prob"] / 100.0} for r in rows]

    def _load_asian_trajectory(self, match_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT event_time, AVG(handicap_value) AS handicap_value,
                      AVG(home_water) AS home_water
               FROM odds_asian_change
               WHERE match_id = ? AND handicap_value IS NOT NULL AND is_pre_match = 1
               GROUP BY event_time ORDER BY event_time""",
            (match_id,),
        ).fetchall()
        return [{"ts": r["event_time"], "value": r["handicap_value"],
                 "water": r["home_water"]} for r in rows]

    def _load_overdown_trajectory(self, match_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT event_time, AVG(total_line_value) AS total_line_value,
                      AVG(over_water) AS over_water
               FROM odds_overdown_change
               WHERE match_id = ? AND total_line_value IS NOT NULL AND is_pre_match = 1
               GROUP BY event_time ORDER BY event_time""",
            (match_id,),
        ).fetchall()
        return [{"ts": r["event_time"], "value": r["total_line_value"],
                 "water": r["over_water"]} for r in rows]

    # ═══════════════════════════════════════════════════════════
    # 特征组
    # ═══════════════════════════════════════════════════════════

    def current_market(self, rows_1x2: list[dict]) -> dict:
        """P_market（去水共识）、overround、consensus、dispersion。"""
        if len(rows_1x2) < self.min_companies:
            return {"unavailable": True, "reason": f"欧赔公司仅 {len(rows_1x2)} 家（要求 ≥ {self.min_companies}）"}
        live_probs, overrounds = [], []
        for r in rows_1x2:
            p = _devig_prob((r["live_home_win"], r["live_draw"], r["live_away_win"]))
            if p is not None:
                live_probs.append(p)
                overrounds.append(_overround((r["live_home_win"], r["live_draw"], r["live_away_win"])))
        if len(live_probs) < self.min_companies:
            return {"unavailable": True, "reason": f"有效即时赔率公司仅 {len(live_probs)} 家"}
        avg_p = [sum(p[k] for p in live_probs) / len(live_probs) for k in range(3)]
        home_d = [p[0] for p in live_probs]
        return {
            "p_market": [round(x, 6) for x in avg_p],
            "overround": _mean(overrounds),
            "consensus": [round(x, 6) for x in avg_p],
            "dispersion": _stdev(home_d),
            "n_companies": len(live_probs),
        }

    def movement_1x2(self, rows_1x2: list[dict]) -> dict:
        """初盘→即时 概率变化（pp）。"""
        init_p, live_p = [], []
        for r in rows_1x2:
            pi = _devig_prob((r["init_home_win"], r["init_draw"], r["init_away_win"]))
            pl = _devig_prob((r["live_home_win"], r["live_draw"], r["live_away_win"]))
            if pi and pl:
                init_p.append(pi)
                live_p.append(pl)
        if not init_p:
            return {"unavailable": True, "reason": "无初盘/即时赔率对"}
        avg_i = [sum(p[k] for p in init_p) / len(init_p) for k in range(3)]
        avg_l = [sum(p[k] for p in live_p) / len(live_p) for k in range(3)]
        return {
            "home_probability_delta_pp": round((avg_l[0] - avg_i[0]) * 100, 2),
            "draw_probability_delta_pp": round((avg_l[1] - avg_i[1]) * 100, 2),
            "away_probability_delta_pp": round((avg_l[2] - avg_i[2]) * 100, 2),
            "n_companies": len(init_p),
        }

    def asian_handicap(self, rows: list[dict]) -> dict:
        """open/current line（众数）+ 水位变化（均值）。"""
        if not rows:
            return {"unavailable": True, "reason": "无亚盘数据"}
        open_lines = [r["init_handicap_value"] for r in rows if r["init_handicap_value"] is not None]
        cur_lines = [r["live_handicap_value"] for r in rows if r["live_handicap_value"] is not None]
        if not open_lines or not cur_lines:
            return {"unavailable": True, "reason": "亚盘盘口值缺失"}
        open_line, cur_line = _mode(open_lines), _mode(cur_lines)
        open_hw = [r["init_home_water"] for r in rows if r["init_home_water"] is not None]
        cur_hw = [r["live_home_water"] for r in rows if r["live_home_water"] is not None]
        open_aw = [r["init_away_water"] for r in rows if r["init_away_water"] is not None]
        cur_aw = [r["live_away_water"] for r in rows if r["live_away_water"] is not None]
        return {
            "open_line": open_line,
            "current_line": cur_line,
            "line_delta": round(cur_line - open_line, 2),
            "home_price_delta": round((_mean(cur_hw) or 0) - (_mean(open_hw) or 0), 4),
            "away_price_delta": round((_mean(cur_aw) or 0) - (_mean(open_aw) or 0), 4),
            "n_companies": len(rows),
        }

    def overdown(self, rows: list[dict]) -> dict:
        """O/U：open/current total（众数）+ 水位变化。"""
        if not rows:
            return {"unavailable": True, "reason": "无大小球数据"}
        open_lines = [r["init_total_line_value"] for r in rows if r["init_total_line_value"] is not None]
        cur_lines = [r["live_total_line_value"] for r in rows if r["live_total_line_value"] is not None]
        if not open_lines or not cur_lines:
            return {"unavailable": True, "reason": "大小球盘口值缺失"}
        open_line, cur_line = _mode(open_lines), _mode(cur_lines)
        open_ow = [r["init_over_water"] for r in rows if r["init_over_water"] is not None]
        cur_ow = [r["live_over_water"] for r in rows if r["live_over_water"] is not None]
        open_uw = [r["init_under_water"] for r in rows if r["init_under_water"] is not None]
        cur_uw = [r["live_under_water"] for r in rows if r["live_under_water"] is not None]
        return {
            "open_total": open_line,
            "current_total": cur_line,
            "total_delta": round(cur_line - open_line, 2),
            "over_price_delta": round((_mean(cur_ow) or 0) - (_mean(open_ow) or 0), 4),
            "under_price_delta": round((_mean(cur_uw) or 0) - (_mean(open_uw) or 0), 4),
            "n_companies": len(rows),
        }

    # ── Movement Structure（轨迹） ─────────────────────────

    def _trajectory_stats(self, points: list[dict], scale: float = 100.0,
                          use_window: bool = True) -> dict:
        """
        velocity（每小时变化 × scale）/ acceleration / reversal / volatility。
        points: [{ts, value}]（已按时间排序）。
        scale：概率类（小数）传 100 → velocity_pph；盘口/水位原值传 1 → velocity_per_hour。
        """
        ts_vals = [(p["ts"], p["value"]) for p in points if p["ts"] and p["value"] is not None]
        if len(ts_vals) < 2:
            return {"unavailable": True, "reason": "轨迹点不足 2 个"}

        def _dt(t):
            return _parse_ts(t)

        parsed = [(_dt(t), v) for t, v in ts_vals]
        parsed = [(t, v) for t, v in parsed if t is not None]
        if len(parsed) < 2:
            return {"unavailable": True, "reason": "轨迹时间无法解析"}

        if use_window and self.velocity_window > 0:
            last_ts = parsed[-1][0]
            window_cut = last_ts.timestamp() - self.velocity_window * 60
            in_window = [(t, v) for t, v in parsed if t.timestamp() >= window_cut]
            if len(in_window) >= 2:
                parsed = in_window

        values = [v for _, v in parsed]
        first_t, last_t = parsed[0][0], parsed[-1][0]
        hours = max((last_t - first_t).total_seconds() / 3600.0, 1e-6)
        velocity = (values[-1] - values[0]) / hours * scale  # scale=100 → pp/小时

        # acceleration：前后两半各自速度之差
        mid = len(parsed) // 2
        if mid >= 2 and len(parsed) - mid >= 2:
            h1 = max((parsed[mid - 1][0] - parsed[0][0]).total_seconds() / 3600.0, 1e-6)
            h2 = max((parsed[-1][0] - parsed[mid][0]).total_seconds() / 3600.0, 1e-6)
            v1 = (parsed[mid - 1][1] - values[0]) / h1 * scale
            v2 = (values[-1] - parsed[mid][1]) / h2 * scale
            acceleration = v2 - v1
        else:
            acceleration = None

        # reversal：方向翻转次数
        reversals = 0
        prev_sign = None
        for i in range(1, len(values)):
            diff = values[i] - values[i - 1]
            if abs(diff) < 1e-12:
                continue
            sign = 1 if diff > 0 else -1
            if prev_sign is not None and sign != prev_sign:
                reversals += 1
            prev_sign = sign

        return {
            "velocity_pph": round(velocity, 4),
            "acceleration_pph2": round(acceleration, 4) if acceleration is not None else None,
            "reversal_count": reversals,
            "volatility": round(statistics.stdev(values), 6) if len(values) >= 2 else None,
            "n_points": len(parsed),
        }

    def movement_structure(self, match_id: str) -> dict:
        """1X2 / 亚盘 / 大小球的轨迹特征。"""
        traj_1x2 = self._load_1x2_trajectory(match_id)
        traj_ah = self._load_asian_trajectory(match_id)
        traj_ou = self._load_overdown_trajectory(match_id)

        result = {}
        result["1x2"] = self._trajectory_stats(traj_1x2, scale=100.0)
        ah_points = [{"ts": p["ts"], "value": p["value"]} for p in traj_ah if p["value"] is not None]
        ah_water = [{"ts": p["ts"], "value": p["water"]} for p in traj_ah if p["water"] is not None]
        ou_points = [{"ts": p["ts"], "value": p["value"]} for p in traj_ou if p["value"] is not None]
        ou_water = [{"ts": p["ts"], "value": p["water"]} for p in traj_ou if p["water"] is not None]
        result["asian_line"] = self._trajectory_stats(ah_points, scale=1.0)
        result["asian_water"] = self._trajectory_stats(ah_water, scale=1.0)
        result["overdown_line"] = self._trajectory_stats(ou_points, scale=1.0)
        result["overdown_water"] = self._trajectory_stats(ou_water, scale=1.0)
        return result

    # ── Cross-market ───────────────────────────────────────

    def cross_market(self, p_market: Optional[list[float]],
                     asian: Optional[dict], overdown: Optional[dict]) -> dict:
        """
        市场内对齐（与模型无关）：
        - alignment_1x2_ah：P_market_home − AH cover 概率（pp）
        - alignment_1x2_ou：P_home − OU over 隐含概率（pp）
        - alignment_ah_ou：AH cover − OU over（pp）
        - bookmaker_divergence：1X2/AH/OU 公司间分歧
        """
        result: dict = {}
        p_home = p_market[0] if p_market else None

        # AH cover 概率：主队 cover 的 no-vig 概率 = q_h / (q_h + q_a)
        # （q = 1/(1+water)；主队水低 → q_h 高 → cover 概率高）
        p_ah_cover = None
        if asian and not asian.get("unavailable"):
            p_ah_cover = self._ah_cover_probability()
        p_ou_over = None
        if overdown and not overdown.get("unavailable"):
            p_ou_over = self._ou_over_probability()

        if p_home is not None and p_ah_cover is not None:
            result["alignment_1x2_ah_pp"] = round((p_home - p_ah_cover) * 100, 2)
        if p_home is not None and p_ou_over is not None:
            result["alignment_1x2_ou_pp"] = round((p_home - p_ou_over) * 100, 2)
        if p_ah_cover is not None and p_ou_over is not None:
            result["alignment_ah_ou_pp"] = round((p_ah_cover - p_ou_over) * 100, 2)
        if not result:
            return {"unavailable": True, "reason": "缺少 1X2/亚盘/大小球市场数据"}

        result["bookmaker_divergence"] = self._bookmaker_divergence()
        return result

    # 供 cross_market 使用的当前场次数据（由 run 注入）
    _current_match_id: Optional[str] = None
    _last_asian_rows: list[dict] = []
    _last_overdown_rows: list[dict] = []
    _last_1x2_rows: list[dict] = []

    def _ah_cover_probability(self) -> Optional[float]:
        """
        水位隐含的主队 cover 概率（均值）。
        港赔水位（0.90 = 下注 1 赢 0.90）→ 先转 decimal implied q = 1/(1+water)，
        再 no-vig 归一化；不能直接用 water 比例。
        """
        probs = []
        for r in self._last_asian_rows:
            hw, aw = r["live_home_water"], r["live_away_water"]
            if hw and aw:
                q_h = 1.0 / (1.0 + hw)
                q_a = 1.0 / (1.0 + aw)
                probs.append(q_h / (q_h + q_a))
        return _mean(probs)

    def _ou_over_probability(self) -> Optional[float]:
        """水位隐含的大球概率（港赔 → decimal → no-vig）。"""
        probs = []
        for r in self._last_overdown_rows:
            ow, uw = r["live_over_water"], r["live_under_water"]
            if ow and uw:
                q_o = 1.0 / (1.0 + ow)
                q_u = 1.0 / (1.0 + uw)
                probs.append(q_o / (q_o + q_u))
        return _mean(probs)

    def _bookmaker_divergence(self) -> dict:
        div: dict = {}
        home_d = []
        for r in self._last_1x2_rows:
            p = _devig_prob((r["live_home_win"], r["live_draw"], r["live_away_win"]))
            if p:
                home_d.append(p[0])
        if len(home_d) >= 2:
            div["1x2_home_prob"] = round(statistics.stdev(home_d), 6)
        lines = [r["live_handicap_value"] for r in self._last_asian_rows
                 if r["live_handicap_value"] is not None]
        if len(lines) >= 2:
            div["asian_line"] = round(statistics.stdev(lines), 4)
        totals = [r["live_total_line_value"] for r in self._last_overdown_rows
                  if r["live_total_line_value"] is not None]
        if len(totals) >= 2:
            div["overdown_total"] = round(statistics.stdev(totals), 4)
        return div if div else {"unavailable": True, "reason": "公司数不足"}

    # ═══════════════════════════════════════════════════════════
    # 统一入口
    # ═══════════════════════════════════════════════════════════

    def run(self, match_id: str) -> dict:
        rows_1x2 = self._load_1x2(match_id)
        asian_rows = self._load_asian_current(match_id)
        overdown_rows = self._load_overdown_current(match_id)
        self._last_1x2_rows = rows_1x2
        self._last_asian_rows = asian_rows
        self._last_overdown_rows = overdown_rows

        current = self.current_market(rows_1x2)
        movement = self.movement_1x2(rows_1x2)
        asian = self.asian_handicap(asian_rows)
        ou = self.overdown(overdown_rows)
        structure = self.movement_structure(match_id)
        cross = self.cross_market(current.get("p_market"), asian, ou)

        return {
            "current_market": current,
            "movement_1x2": movement,
            "asian_handicap": asian,
            "overdown": ou,
            "movement_structure": structure,
            "cross_market": cross,
        }
