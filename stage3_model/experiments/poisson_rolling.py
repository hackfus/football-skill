"""
实验版 Poisson — rolling / time-decayed league baseline（2026-08-16）

动机：production PoissonModel 的 league baseline 使用整个 competition 的
全历史累计均值，而球队状态只用最近 W 场——足球进球环境时间非平稳时，
"最近 10 场状态 ÷ 多年历史 baseline" 存在 scale mismatch。

本类只替换 baseline 来源，其余全部与 production PoissonModel 一致：
  - 球队状态（最近 W 场 GF/GA）、shrink_k、lambda_floor、score_matrix
    （动态 support、quarter line 拆半、push）完全继承父类
  - neutral 语义完全一致：中立比赛只进 overall 桶，预测用 overall baseline

baseline_mode（实验参数，默认 "full" = production 行为，可作对照）：
  "full"            → 全历史累计（与 production 逐位一致）
  "rolling_seasons" → 方案 A：最近 K 个赛季（含当前赛季，标签时间序）
  "time_decay"      → 方案 B：按赛季末时间指数衰减（tau_days）

小样本保护（第三步）：窗口 baseline 向全历史 prior shrink——
    baseline = (n_w × rate_w + prior_games × rate_prior) / (n_w + prior_games)
新赛季前几轮 n_w 很小时 baseline ≈ prior，绝不因几场比赛产生极端 league avg。

无未来泄漏（第一步约束）：
  - fit 只把已完赛（time < 预测时点）比赛写入赛季桶；
  - 预测函数必须显式传 ts（比赛时间）与 season（当前赛季标签），
    窗口/衰减以 ts 为参照；不传则回退"最新桶"参照（生产兼容默认）。
"""
import json
import logging
import math
from datetime import datetime
from typing import Optional

from ..poisson import PoissonModel

logger = logging.getLogger(__name__)

_TIME_FMTS = ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S")

BASELINE_FULL = "full"
BASELINE_ROLLING_SEASONS = "rolling_seasons"
BASELINE_TIME_DECAY = "time_decay"


def _parse_time(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    for fmt in _TIME_FMTS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


class _SeasonAgg:
    """单赛季聚合（venue 三分与 CompState 同语义：中立只进 all）。"""
    __slots__ = ("sum_home", "n_home", "sum_away", "n_away",
                 "sum_all", "n_all", "last_time")

    def __init__(self):
        self.sum_home = 0.0
        self.n_home = 0
        self.sum_away = 0.0
        self.n_away = 0
        self.sum_all = 0.0
        self.n_all = 0
        self.last_time: Optional[str] = None

    def __eq__(self, other) -> bool:
        if not isinstance(other, _SeasonAgg):
            return NotImplemented
        return all(getattr(self, s) == getattr(other, s) for s in self.__slots__)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (f"_SeasonAgg(home={self.sum_home}/{self.n_home}, "
                f"away={self.sum_away}/{self.n_away}, all={self.sum_all}/{self.n_all})")


class RollingPoissonModel(PoissonModel):
    def __init__(self, window_size: int = 10, lambda_floor: float = 0.2,
                 max_goals: int = 6, shrink_k: float = 3.0,
                 baseline_mode: str = BASELINE_FULL,
                 baseline_window_seasons: int = 2,
                 baseline_decay_tau_days: float = 365.0,
                 baseline_prior_games: float = 25.0):
        super().__init__(window_size, lambda_floor, max_goals, shrink_k)
        self.baseline_mode = baseline_mode
        self.baseline_window_seasons = max(1, int(baseline_window_seasons))
        self.baseline_decay_tau_days = float(baseline_decay_tau_days)
        self.baseline_prior_games = float(baseline_prior_games)
        # competition_id → {season_label: _SeasonAgg}
        self._season_buckets: dict[str, dict[str, _SeasonAgg]] = {}

    # ── 训练（与父类完全相同的游标语义，并行维护赛季桶） ──────

    def fit(self, matches: list[dict], from_cursor: Optional[tuple] = None,
            from_ts: Optional[str] = None) -> int:
        n = super().fit(matches, from_cursor=from_cursor, from_ts=from_ts)
        for m in matches:
            # 与父类逐字相同的增量游标过滤（增量==全量 replay 由此保证，
            # 见 experiments/tests/test_poisson_rolling.py）
            if from_cursor is not None:
                c = (m["time"], m.get("match_key") or "")
                if c <= from_cursor:
                    continue
            elif from_ts and m["time"] <= from_ts:
                continue
            comp_id = str(m["competition_id"])
            label = str(m.get("season") or "")
            agg = self._season_buckets.setdefault(comp_id, {}) \
                .setdefault(label, _SeasonAgg())
            hs, as_ = m["home_score"], m["away_score"]
            agg.sum_all += hs + as_
            agg.n_all += 2
            if not bool(m.get("is_neutral")):
                agg.sum_home += hs
                agg.n_home += 1
                agg.sum_away += as_
                agg.n_away += 1
            if agg.last_time is None or m["time"] > agg.last_time:
                agg.last_time = m["time"]
        return n

    # ── 预测（ts / season 可选参数；不传则生产兼容默认） ──────

    def lambdas(self, comp_id: str, home_id: str, away_id: str,
                is_neutral: bool = False,
                ts: Optional[str] = None,
                season: Optional[str] = None) -> tuple[Optional[float], Optional[float]]:
        """(λ_home, λ_away)；无数据/旧 schema → (None, None)。
        与 production 同语义，仅 baseline 来源按 baseline_mode 替换。"""
        comp = self.comps.get(comp_id)
        if comp is None or not comp.n_all:
            return None, None
        if self.requires_full_retrain:
            logger.warning("Poisson 模型为旧 schema（venue baseline 污染），"
                           "重训前禁止预测")
            return None, None
        atk_h, def_h, _ = self.team_strength(comp_id, home_id)
        atk_a, def_a, _ = self.team_strength(comp_id, away_id)
        base_h, base_a, base_all = self._baselines(comp, comp_id, ts, season)
        if is_neutral:
            if base_all is None:
                return None, None
            lam_h = base_all * atk_h * def_a
            lam_a = base_all * atk_a * def_h
        else:
            if base_h is None or base_a is None:
                return None, None
            lam_h = base_h * atk_h * def_a
            lam_a = base_a * atk_a * def_h
        return max(lam_h, self.lambda_floor), max(lam_a, self.lambda_floor)

    def probs(self, comp_id: str, home_id: str, away_id: str,
              is_neutral: bool = False,
              ts: Optional[str] = None,
              season: Optional[str] = None) -> Optional[dict]:
        """与 production probs 同体，仅把 ts/season 转发给 self.lambdas。"""
        lam_h, lam_a = self.lambdas(comp_id, home_id, away_id, is_neutral,
                                    ts=ts, season=season)
        if lam_h is None:
            return None
        matrix = self.score_matrix(lam_h, lam_a)
        m = len(matrix) - 1
        p_home = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1)
                     if i > j)
        p_draw = sum(matrix[i][i] for i in range(m + 1))
        p_away = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1)
                     if i < j)
        total = p_home + p_draw + p_away
        p_over = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1)
                     if i + j >= 3)
        p_btts = sum(matrix[i][j] for i in range(1, m + 1)
                     for j in range(1, m + 1))
        return {
            "lam_home": lam_h, "lam_away": lam_a,
            "p_1x2": (p_home / total, p_draw / total, p_away / total),
            "p_over25": p_over,
            "p_btts": p_btts,
        }

    # ── baseline（实验核心） ────────────────────────────────

    def _baselines(self, comp, comp_id: str, ts: Optional[str],
                   season: Optional[str]) -> tuple[Optional[float], Optional[float],
                                                   Optional[float]]:
        """(base_home, base_away, base_overall)。

        "full" → 全历史累计（与 production 逐位一致）。
        其余 → 窗口/衰减率向全历史 prior shrink（小样本保护）。
        venue 缺失回退 overall（与 production 同一回退链）。
        """
        if self.baseline_mode == BASELINE_FULL:
            # 与 production lambdas 逐字一致：venue 缺失判据是 is None
            # （0.0 是合法 baseline——联赛客场尚未进球时 league_avg_away=0.0）
            bh = comp.league_avg_home
            ba = comp.league_avg_away
            if bh is None:
                bh = comp.league_avg_overall
            if ba is None:
                ba = comp.league_avg_overall
            return bh, ba, comp.league_avg_overall

        buckets = self._season_buckets.get(comp_id) or {}
        weights = self._bucket_weights(buckets, ts, season)
        s_h = n_h = s_a = n_a = s_all = n_all = 0.0
        for label, w in weights.items():
            b = buckets.get(label)
            if b is None or w <= 0:
                continue
            s_h += w * b.sum_home
            n_h += w * b.n_home
            s_a += w * b.sum_away
            n_a += w * b.n_away
            s_all += w * b.sum_all
            n_all += w * b.n_all

        def _rate(s: float, n: float) -> Optional[float]:
            return s / n if n > 0 else None

        w_h, w_a, w_all = _rate(s_h, n_h), _rate(s_a, n_a), _rate(s_all, n_all)
        p_h = comp.league_avg_home
        p_a = comp.league_avg_away
        p_all = comp.league_avg_overall
        pg = self.baseline_prior_games

        def _shrink(n_eff: float, rate_w: Optional[float],
                    prior: Optional[float]) -> Optional[float]:
            """窗口率向 prior shrink；窗口无数据 → 直接用 prior。"""
            if rate_w is None:
                return prior
            if prior is None:
                return rate_w
            return (n_eff * rate_w + pg * prior) / (n_eff + pg)

        # venue 缺失回退链与 production 一致：home → overall（判据 is None）
        if w_h is not None:
            r_h, n_h_eff = w_h, n_h
        elif w_all is not None:
            r_h, n_h_eff = w_all, n_all
        else:
            r_h, n_h_eff = None, 0.0
        if w_a is not None:
            r_a, n_a_eff = w_a, n_a
        elif w_all is not None:
            r_a, n_a_eff = w_all, n_all
        else:
            r_a, n_a_eff = None, 0.0
        base_h = _shrink(n_h_eff, r_h, p_h if p_h is not None else p_all)
        base_a = _shrink(n_a_eff, r_a, p_a if p_a is not None else p_all)
        base_all = _shrink(n_all, w_all, p_all)
        return base_h, base_a, base_all

    def _bucket_weights(self, buckets: dict[str, _SeasonAgg],
                        ts: Optional[str], season: Optional[str]
                        ) -> dict[str, float]:
        """每赛季权重：rolling_seasons → 窗口内 1；time_decay → exp(-age/tau)。"""
        labels = sorted(buckets)
        if not labels:
            return {}
        if self.baseline_mode == BASELINE_ROLLING_SEASONS:
            if season and season in buckets:
                idx = labels.index(season) + 1
            elif season:
                # 新赛季尚无场次：窗口取标签序中小于它的最近 K 个
                idx = len([l for l in labels if l < season])
            else:
                idx = len(labels)
            win = set(labels[max(0, idx - self.baseline_window_seasons):idx])
            return {l: 1.0 for l in labels if l in win}
        # time_decay：以 ts 为参照；ts 缺失/不可解析 → 最新桶时间为 now
        now = _parse_time(ts)
        if now is None:
            times = [_parse_time(b.last_time) for b in buckets.values()]
            valid = [t for t in times if t is not None]
            if not valid:
                # 全部时间不可解析 → 无衰减参照，退化为 prior（窗口空）
                return {}
            now = max(valid)
        out: dict[str, float] = {}
        for label, b in buckets.items():
            t = _parse_time(b.last_time)
            if t is None:
                out[label] = 0.0
                continue
            age_days = max(0.0, (now - t).total_seconds() / 86400.0)
            out[label] = math.exp(-age_days / self.baseline_decay_tau_days)
        return out

    # ── 持久化（实验产物，不覆盖 production schema） ────────

    def save_params(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "model": "rolling_poisson_experiment",
                "window_size": self.window,
                "lambda_floor": self.lambda_floor,
                "max_goals": self.max_goals,
                "shrink_k": self.shrink_k,
                "baseline_mode": self.baseline_mode,
                "baseline_window_seasons": self.baseline_window_seasons,
                "baseline_decay_tau_days": self.baseline_decay_tau_days,
                "baseline_prior_games": self.baseline_prior_games,
            }, f, ensure_ascii=False, indent=2)
