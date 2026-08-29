"""
实验版 Poisson — exponentially weighted team form（2026-08-16，6C）

动机：production 的 team form 用硬切最近 N 场全部等权——第 10 场完整
计入、第 11 场突然完全删除，产生离散状态跳变。本实验改为按"比赛序号
距离"指数衰减的 form estimator。

数学定义（在实验模块内明确实现，不触碰 production）：
  每队按时间序保存历史进球序列 [(gf_1, ga_1), ..., (gf_L, ga_L)]
  第 i 场权重（i 从 1 计，最近一场为 L）：
      w_i = 0.5 ** ((L − i) / half_life)
  有效样本量：
      n_eff = Σ w_i
  加权均值：
      mean_gf = Σ w_i·gf_i / n_eff ，mean_ga 同理
  attack/defense 与 shrink 语义保持与 production 相同结构：
      raw_attack = mean_gf / league_avg_overall
      raw_defense = max(mean_ga, 0.5) / league_avg_overall
      attack = (n_eff·raw_attack + shrink_k·1.0) / (n_eff + shrink_k)
      defense 同理
  即 shrink_k 语义不变，只是"样本量 n"换成"有效样本量 n_eff"。

约束：
  - league baseline = production full-history（继承父类 lambdas，不修改）
  - 权重只依赖预测时点之前已 fit 的比赛（walk-forward 流中预测先于
    update；权重由列表位置决定，天然无未来泄漏）
  - 不硬截断（衰减自然逼近 0），增量 fit 追加即与全量 replay 一致
"""
import json
import logging
from datetime import datetime
from typing import Optional

from ..poisson import CompState, PoissonModel

logger = logging.getLogger(__name__)


class ExpFormPoissonModel(PoissonModel):
    def __init__(self, window_size: int = 10, lambda_floor: float = 0.2,
                 max_goals: int = 6, shrink_k: float = 3.0,
                 form_half_life: float = 8.0,
                 shrink_fixed_mass: Optional[float] = None,
                 form_max_history: Optional[int] = None):
        super().__init__(window_size, lambda_floor, max_goals, shrink_k)
        self.form_half_life = float(form_half_life)
        # 7A-2 归因变体：shrink 阶段固定使用 n = min(fixed_mass, 历史场次)，
        # 隔离"加权形状"与"effective mass"两个维度。None = 用 n_eff（HL12 冻结行为）。
        self.shrink_fixed_mass = (float(shrink_fixed_mass)
                                  if shrink_fixed_mass is not None else None)
        # 8A-1 归因变体：加权均值最多使用最近 form_max_history 场（再早的
        # 历史完全不参与）——与 production 的 historical support 完全一致，
        # 只保留最近 10 场内部的指数权重（weighting-shape 纯隔离）。
        # None = 使用全部历史（HL12 冻结行为）。
        self.form_max_history = (int(form_max_history)
                                 if form_max_history is not None else None)
        # competition_id → team_id → [(gf, ga), ...]（时间序，含全部历史）
        self._form: dict[str, dict[str, list[tuple[float, float]]]] = {}

    # ── 训练（与父类逐字一致的游标语义；_push 换成指数形式存储） ──

    def fit(self, matches: list[dict], from_cursor: Optional[tuple] = None,
            from_ts: Optional[str] = None) -> int:
        n = 0
        for m in matches:
            if from_cursor is not None:
                c = (m["time"], m.get("match_key") or "")
                if c <= from_cursor:
                    continue
            elif from_ts and m["time"] <= from_ts:
                continue
            comp = self.comps.setdefault(m["competition_id"], CompState())
            hs, as_, res = m["home_score"], m["away_score"], m["result"]
            is_neutral = bool(m.get("is_neutral"))
            comp.sum_all += hs + as_
            comp.n_all += 2
            if not is_neutral:
                comp.sum_home += hs
                comp.n_home += 1
                comp.sum_away += as_
                comp.n_away += 1
            # 指数形式存储：不硬截断，权重由位置衰减
            comp_form = self._form.setdefault(str(m["competition_id"]), {})
            comp_form.setdefault(str(m["home_team_id"]), []).append((float(hs), float(as_)))
            comp_form.setdefault(str(m["away_team_id"]), []).append((float(as_), float(hs)))
            self.trained_until = m["time"]
            self.trained_last_key = m.get("match_key")
            n += 1
        self.trained_at = datetime.now().astimezone().isoformat(timespec="seconds")
        return n

    # ── 强度（指数加权；n_eff 或 fixed mass 代入 shrink 公式） ──

    def form_stats(self, comp_id: str, team_id: str
                   ) -> tuple[float, float, int]:
        """(sum_weights, ESS_Kish, 历史场次)——7A-4 诊断用，不参与预测。

        ESS_Kish = (Σw)² / Σw²。尊重 form_max_history（截断后统计）。
        """
        form = (self._form.get(str(comp_id)) or {}).get(str(team_id))
        if not form:
            return 0.0, 0.0, 0
        if self.form_max_history is not None and len(form) > self.form_max_history:
            form = form[-self.form_max_history:]
        L = len(form)
        hl = self.form_half_life
        weights = [0.5 ** ((L - 1 - i) / hl) for i in range(L)]
        sum_w = sum(weights)
        sum_w2 = sum(w * w for w in weights)
        ess = (sum_w * sum_w) / sum_w2 if sum_w2 > 0 else 0.0
        return sum_w, ess, L

    def team_strength(self, comp_id: str, team_id: str) -> tuple[float, float, float]:
        """(attack, defense, shrink_mass)；无数据返回 (1.0, 1.0, 0)。

        shrink 公式与 production 同构：(mass·raw + k·1)/(mass + k)，
        其中 mass 由 shrink_fixed_mass 决定：
          None（HL12_CURRENT）→ mass = n_eff = Σw
          数值 M（HL12_FIXED_MASS10）→ mass = min(M, 历史场次)
        weighted mean 在两个变体间完全一致（只改 shrink mass）。
        """
        comp = self.comps.get(comp_id)
        if comp is None:
            return 1.0, 1.0, 0.0
        form = (self._form.get(str(comp_id)) or {}).get(str(team_id))
        league_avg = comp.league_avg_overall
        if not form or not league_avg:
            return 1.0, 1.0, 0.0
        if self.form_max_history is not None and len(form) > self.form_max_history:
            # 8A-1：只使用最近 form_max_history 场（第 11 场及以前完全不参与）
            form = form[-self.form_max_history:]
        L = len(form)
        hl = self.form_half_life
        # w_i = 0.5^((L−1−i)/hl)，i=0 为最旧场次
        weights = [0.5 ** ((L - 1 - i) / hl) for i in range(L)]
        n_eff = sum(weights)
        mean_gf = sum(w * g for w, (g, _) in zip(weights, form)) / n_eff
        mean_ga = sum(w * a for w, (_, a) in zip(weights, form)) / n_eff
        if self.shrink_fixed_mass is not None:
            mass = min(self.shrink_fixed_mass, float(L))
        else:
            mass = n_eff
        raw_attack = mean_gf / league_avg
        raw_defense = max(mean_ga, 0.5) / league_avg
        k = self.shrink_k
        attack = (mass * raw_attack + k * 1.0) / (mass + k)
        defense = (mass * raw_defense + k * 1.0) / (mass + k)
        return attack, defense, mass

    # ── 参数持久化（实验产物） ──────────────────────────────

    def save_params(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "model": "exp_form_poisson_experiment",
                "window_size": self.window,
                "lambda_floor": self.lambda_floor,
                "max_goals": self.max_goals,
                "shrink_k": self.shrink_k,
                "form_half_life": self.form_half_life,
                "shrink_fixed_mass": self.shrink_fixed_mass,
                "form_max_history": self.form_max_history,
                "effective_sample_size": "n_eff = Σ 0.5^((L-1-i)/half_life)",
                "shrink": "attack = (mass·raw + shrink_k·1)/(mass + shrink_k)，"
                          "mass = n_eff 或 min(fixed_mass, L)",
            }, f, ensure_ascii=False, indent=2)
