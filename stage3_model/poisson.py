"""
Poisson 模型 — 按 competition 建模（联赛差异化）

- 每队强度（滚动窗口近 W 场，默认 10）：
      attack_i  = mean_gf_i / league_avg_overall      （近 W 场场均进球 / 联赛场均）
      defense_i = max(mean_ga_i, 0.5) / league_avg_overall   （近 W 场场均失球 / 联赛场均，下限 0.5 防退化）
- λ_home = league_avg_home × attack_home × defense_away
- λ_away = league_avg_away × attack_away × defense_home
- λ 下限 lambda_floor（0.2）；无数据新队 attack=defense=1.0
- 独立双变量 Poisson 比分矩阵（0..max_goals 截断，max+ 归并）→ 1X2 / O/U / BTTS
- 增量 fit：保留每队窗口与联赛累计，只处理 trained_until 之后的比赛

输入只含赛果（无赔率）。模型文件 models/poisson_models.json。
"""
import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam) * lam ** k / math.factorial(k)


# 持久化 schema 版本：
#   v1 = 无 is_neutral 分流，venue home/away 累计被中立场污染
#   v2 = 三套 baseline（非中立 home / 非中立 away / 全部 overall）
#   v3 = form_estimator 能力（2026-08-16）：新增 exp_long_tail 指数长尾
#        team form（递归充分统计量），legacy_window 保持 v2 语义
# venue 污染线（v1）无法逆推（不知道历史场次哪些是中立）→
# requires_full_retrain，禁止继续使用；v2+ 均可直接加载
SCHEMA_VERSION = 3
VENUE_SCHEMA_VERSION = 2

# team form estimator 模式
FORM_LEGACY_WINDOW = "legacy_window"   # 最近 W 场等权（production 默认）
FORM_EXP_LONG_TAIL = "exp_long_tail"   # 完整历史指数衰减（HL12_FIXED_MASS10）


class TeamState:
    __slots__ = ("gf", "ga")   # 近 W 场进球 / 失球（窗口内）

    def __init__(self):
        self.gf: list[float] = []
        self.ga: list[float] = []


class ExpFormState:
    """exp_long_tail 的递归充分统计量（方案 B，数学等价于完整历史）：

      decay_ratio r = 0.5 ** (1 / form_half_life)   （以比赛为单位的半衰期）
      新比赛进入：
        sum_gf = gf + r * sum_gf
        sum_ga = ga + r * sum_ga
        sum_w  = 1 + r * sum_w
      → weighted_GF = sum_gf / sum_w，weighted_GA = sum_ga / sum_w
      count 仅用于 shrink mass = min(10, count)，cap 10 即可
      （其他逻辑不依赖真实 count——只有 shrink 用，见 _team_strength_exp）。
    """
    __slots__ = ("sum_gf", "sum_ga", "sum_w", "count")

    def __init__(self):
        self.sum_gf = 0.0
        self.sum_ga = 0.0
        self.sum_w = 0.0
        self.count = 0

    def update(self, gf: float, ga: float, r: float) -> None:
        self.sum_gf = gf + r * self.sum_gf
        self.sum_ga = ga + r * self.sum_ga
        self.sum_w = 1.0 + r * self.sum_w
        self.count = min(10, self.count + 1)

    def __eq__(self, other) -> bool:
        if not isinstance(other, ExpFormState):
            return NotImplemented
        return (self.sum_gf == other.sum_gf and self.sum_ga == other.sum_ga
                and self.sum_w == other.sum_w and self.count == other.count)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (f"ExpFormState(gf={self.sum_gf:.4f}, ga={self.sum_ga:.4f}, "
                f"w={self.sum_w:.4f}, n={self.count})")


class CompState:
    """Competition 级累计（2026-08-14 起拆三套，防中立场污染）：

      venue（home/away）：只统计非中立场——中立场的"主/客"只是数据标签，
        没有真实主场优势，混入会污染主客场 baseline（如杯赛大量中立场）。
      overall：全部比赛（含中立场）——中立场预测双方使用同一 overall baseline。
    """
    __slots__ = ("sum_home", "n_home", "sum_away", "n_away",
                 "sum_all", "n_all", "teams")

    def __init__(self):
        self.sum_home = 0.0    # 非中立场：主队进球累计
        self.n_home = 0
        self.sum_away = 0.0    # 非中立场：客队进球累计
        self.n_away = 0
        self.sum_all = 0.0     # 全部比赛：总进球累计（含中立场）
        self.n_all = 0
        self.teams: dict[str, TeamState] = {}

    @property
    def league_avg_home(self) -> Optional[float]:
        return self.sum_home / self.n_home if self.n_home else None

    @property
    def league_avg_away(self) -> Optional[float]:
        return self.sum_away / self.n_away if self.n_away else None

    @property
    def league_avg_overall(self) -> Optional[float]:
        return self.sum_all / self.n_all if self.n_all else None

    def has_venue_data(self) -> bool:
        return bool(self.n_home) and bool(self.n_away)


class PoissonModel:
    def __init__(self, window_size: int = 10, lambda_floor: float = 0.2,
                 max_goals: int = 6, shrink_k: float = 3.0,
                 form_estimator: str = FORM_LEGACY_WINDOW,
                 form_half_life: float = 12.0,
                 shrink_fixed_mass: Optional[float] = 10.0):
        self.window = int(window_size)
        self.lambda_floor = float(lambda_floor)
        self.max_goals = int(max_goals)   # 最小 support
        self.shrink_k = float(shrink_k)   # 攻防强度小样本收缩强度
        # team form estimator（2026-08-16，Stage 9）：
        #   legacy_window → 最近 W 场等权（production 原行为，默认）
        #   exp_long_tail → 完整历史指数衰减（HL12_FIXED_MASS10 冻结定义）
        self.form_estimator = form_estimator
        self.form_half_life = float(form_half_life)   # 半衰期（单位：比赛场次）
        self.shrink_fixed_mass = (float(shrink_fixed_mass)
                                  if shrink_fixed_mass is not None else None)
        # exp_long_tail 状态：competition_id → team_id → ExpFormState
        self._exp_form: dict[str, dict[str, ExpFormState]] = {}
        self.comps: dict[str, CompState] = {}
        self.trained_until: Optional[str] = None
        self.trained_last_key: Optional[str] = None  # 增量游标（与 trained_until 组合）
        self.trained_at: Optional[str] = None
        self.trained_db_count: Optional[int] = None  # 训练时库内总场次（增量/全量判定用）
        self.dataset_version: Optional[str] = None   # 训练库数据指纹（历史修订检测）
        # 旧 schema（v1，venue baseline 含中立场污染）加载标记：
        # 污染不可逆推 → 必须先全量重训才能使用（训练侧据此强制 full refit）
        self.requires_full_retrain = False

    @property
    def _decay_ratio(self) -> float:
        """指数衰减比：r = 0.5 ** (1 / half_life)（比赛场次为单位的半衰期）。"""
        return 0.5 ** (1.0 / self.form_half_life)

    # ── 训练（增量，按时间序） ─────────────────────────────

    def fit(self, matches: list[dict], from_cursor: Optional[tuple] = None,
            from_ts: Optional[str] = None) -> int:
        """
        按时间序训练。matches 需按 (time, match_key) 排序；增量用 (time, match_key)
        二元组游标（同时间戳场次不漏训）；from_ts 为旧版兼容。
        """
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
            # 中立比赛只累计 overall：中立场"主/客"是数据标签，
            # 不携带主场优势，进 venue baseline 会污染主客场均值
            # （n_all 按队-场次计：每场 2 队，与 team_strength 归一化口径一致）
            is_neutral = bool(m.get("is_neutral"))
            comp.sum_all += hs + as_
            comp.n_all += 2
            if not is_neutral:
                comp.sum_home += hs
                comp.n_home += 1
                comp.sum_away += as_
                comp.n_away += 1
            if self.form_estimator == FORM_EXP_LONG_TAIL:
                # 指数长尾：递归充分统计量（保留第 11 场以前历史）
                r = self._decay_ratio
                exp_comp = self._exp_form.setdefault(m["competition_id"], {})
                exp_comp.setdefault(m["home_team_id"], ExpFormState()) \
                    .update(float(hs), float(as_), r)
                exp_comp.setdefault(m["away_team_id"], ExpFormState()) \
                    .update(float(as_), float(hs), r)
            else:
                self._push(comp, m["home_team_id"], hs, as_)
                self._push(comp, m["away_team_id"], as_, hs)
            self.trained_until = m["time"]
            self.trained_last_key = m.get("match_key")
            n += 1
        self.trained_at = datetime.now().astimezone().isoformat(timespec="seconds")
        return n

    def _push(self, comp: CompState, team_id: str, gf: float, ga: float) -> None:
        ts = comp.teams.setdefault(team_id, TeamState())
        ts.gf.append(float(gf))
        ts.ga.append(float(ga))
        if len(ts.gf) > self.window:
            ts.gf.pop(0)
            ts.ga.pop(0)

    # ── 强度与预测 ─────────────────────────────────────────

    def team_strength(self, comp_id: str, team_id: str
                      ) -> tuple[float, float, float]:
        """(attack, defense, 场次数/mass)；无数据返回 (1.0, 1.0, 0)。

        攻防强度做 empirical-Bayes 收缩：样本少时向联赛均值 1 收缩
        （shrink_k 控制收缩强度），避免 n=1 时出现极端 λ。
        """
        if self.form_estimator == FORM_EXP_LONG_TAIL:
            return self._team_strength_exp(comp_id, team_id)
        comp = self.comps.get(comp_id)
        if comp is None:
            return 1.0, 1.0, 0
        ts = comp.teams.get(team_id)
        league_avg = comp.league_avg_overall
        if ts is None or not ts.gf or not league_avg:
            return 1.0, 1.0, 0
        n = len(ts.gf)
        mean_gf = sum(ts.gf) / n
        mean_ga = sum(ts.ga) / n
        raw_attack = mean_gf / league_avg
        raw_defense = max(mean_ga, 0.5) / league_avg
        k = self.shrink_k
        attack = (n * raw_attack + k * 1.0) / (n + k)
        defense = (n * raw_defense + k * 1.0) / (n + k)
        return attack, defense, n

    def _team_strength_exp(self, comp_id: str, team_id: str
                           ) -> tuple[float, float, float]:
        """exp_long_tail（HL12_FIXED_MASS10 冻结定义）：

          weighted_GF = sum_gf / sum_w（递归充分统计量，数学等价完整历史）
          raw_attack  = weighted_GF / league_avg_overall
          raw_defense = max(weighted_GA, 0.5) / league_avg_overall
          shrink_mass = min(shrink_fixed_mass, available_history_count)
                        —— 固定 10（>=10 场后不再增长），绝不用 sum_weights
          shrunk = (mass·raw + shrink_k·1) / (mass + shrink_k)
        """
        comp = self.comps.get(comp_id)
        if comp is None:
            return 1.0, 1.0, 0.0
        st = (self._exp_form.get(comp_id) or {}).get(team_id)
        league_avg = comp.league_avg_overall
        if st is None or st.sum_w <= 0 or not league_avg:
            return 1.0, 1.0, 0.0
        mean_gf = st.sum_gf / st.sum_w
        mean_ga = st.sum_ga / st.sum_w
        # shrink_mass = min(shrink_fixed_mass, 历史场次)——count 已 cap 10
        # （min(10, count)），再与 shrink_fixed_mass 取小（默认 10 即冻结定义）
        fixed = self.shrink_fixed_mass if self.shrink_fixed_mass is not None else 10.0
        mass = min(fixed, float(st.count))
        raw_attack = mean_gf / league_avg
        raw_defense = max(mean_ga, 0.5) / league_avg
        k = self.shrink_k
        attack = (mass * raw_attack + k * 1.0) / (mass + k)
        defense = (mass * raw_defense + k * 1.0) / (mass + k)
        return attack, defense, mass

    def lambdas(self, comp_id: str, home_id: str, away_id: str,
                is_neutral: bool = False) -> tuple[Optional[float], Optional[float]]:
        """(λ_home, λ_away)；联赛无历史数据返回 (None, None)。

        中立场：双方使用同一个 overall scoring baseline（取消 venue 差异，
        不是交换主客场）；venue baseline 缺失（如全中立赛事）fallback overall，
        不人为制造主场优势。
        """
        comp = self.comps.get(comp_id)
        if comp is None or not comp.n_all:
            return None, None
        # 旧 schema 模型（venue 污染不可恢复）在重训前禁止预测
        if self.requires_full_retrain:
            logger.warning("Poisson 模型为旧 schema（venue baseline 污染），"
                           "重训前禁止预测")
            return None, None
        atk_h, def_h, _ = self.team_strength(comp_id, home_id)
        atk_a, def_a, _ = self.team_strength(comp_id, away_id)
        if is_neutral:
            base = comp.league_avg_overall
            if base is None:
                return None, None
            lam_h = base * atk_h * def_a
            lam_a = base * atk_a * def_h
        else:
            base_h = comp.league_avg_home
            base_a = comp.league_avg_away
            if base_h is None:
                base_h = comp.league_avg_overall  # 全中立/venue 缺失 fallback
            if base_a is None:
                base_a = comp.league_avg_overall
            if base_h is None or base_a is None:
                return None, None
            lam_h = base_h * atk_h * def_a
            lam_a = base_a * atk_a * def_h
        return max(lam_h, self.lambda_floor), max(lam_a, self.lambda_floor)

    def score_matrix(self, lam_home: float, lam_away: float) -> list[list[float]]:
        """比分矩阵 P(i,j)。

        support 动态扩展：max_goals 取满足尾概率 < 1e-8 的最小值（至少配置下限），
        绝不把 7+ 尾概率折叠进 6 球格子（折叠会扭曲 1X2/AH/OU，如 7:6 变 6:6
        使真实主胜被算成平局）。

        2026-08-16 全链路审计修复：原上限 20 在 λ≥6 时无法达到 <1e-8 目标
        （λ=8 需 k≈27，λ=15 需 k≈40+），且循环静默退出无告警——被丢弃的
        主队高分尾质量会被 model_engine 的 lose=1-win-push 全部灌进
        p_lose/p_under，系统性扭曲强队方向的 AH/OU EV。上限提到 40
        （覆盖 λ≤15 残尾 <1e-8），仍不足时显式告警，绝不静默丢弃。
        """
        m = self.max_goals
        for lam in (lam_home, lam_away):
            need = m
            while need <= 40:
                tail = 1.0 - sum(poisson_pmf(k, lam) for k in range(need + 1))
                if tail < 1e-8:
                    break
                need += 1
            else:
                logger.warning("Poisson support 达到上限 40，λ=%.2f 残尾可能 "
                               ">1e-8（极高进球场景，概率结果可能低估高分侧）",
                               lam)
            m = max(m, need)
        ph = [poisson_pmf(i, lam_home) for i in range(m + 1)]
        pa = [poisson_pmf(j, lam_away) for j in range(m + 1)]
        matrix = [[ph[i] * pa[j] for j in range(m + 1)] for i in range(m + 1)]
        return matrix

    def probs(self, comp_id: str, home_id: str, away_id: str,
              is_neutral: bool = False) -> Optional[dict]:
        """1X2 / O/U 2.5 / BTTS；联赛无历史返回 None。

        is_neutral=True：λ 双方用 overall baseline（中立场无主场优势）。
        """
        lam_h, lam_a = self.lambdas(comp_id, home_id, away_id, is_neutral)
        if lam_h is None:
            return None
        matrix = self.score_matrix(lam_h, lam_a)
        # 截断必须与动态 support 一致：矩阵可能扩展到 max_goals 之上，
        # 用 len(matrix)-1 而非 self.max_goals，否则 7+ 比分被丢弃使 1X2 失真
        m = len(matrix) - 1
        p_home = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1) if i > j)
        p_draw = sum(matrix[i][i] for i in range(m + 1))
        p_away = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1) if i < j)
        # 动态 support 下矩阵总和 = 1 − tail（<1e-8 每边），1X2 归一化保证和为 1
        total = p_home + p_draw + p_away
        p_over = sum(matrix[i][j] for i in range(m + 1) for j in range(m + 1) if i + j >= 3)
        p_btts = sum(matrix[i][j] for i in range(1, m + 1) for j in range(1, m + 1))
        return {
            "lam_home": lam_h, "lam_away": lam_a,
            "p_1x2": (p_home / total, p_draw / total, p_away / total),
            "p_over25": p_over,
            "p_btts": p_btts,
        }

    # ── 持久化 ─────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        comps = {}
        for cid, c in self.comps.items():
            comps[cid] = {
                "sum_home": c.sum_home, "n_home": c.n_home,
                "sum_away": c.sum_away, "n_away": c.n_away,
                "sum_all": c.sum_all, "n_all": c.n_all,
                "teams": {tid: {"gf": ts.gf, "ga": ts.ga}
                          for tid, ts in c.teams.items()},
            }
        params = {"window_size": self.window, "lambda_floor": self.lambda_floor,
                  "max_goals": self.max_goals, "shrink_k": self.shrink_k}
        if self.form_estimator == FORM_EXP_LONG_TAIL:
            params["form_half_life"] = self.form_half_life
            params["shrink_fixed_mass"] = self.shrink_fixed_mass
        data = {
            "model_type": "poisson",
            "schema_version": SCHEMA_VERSION,
            "form_estimator": self.form_estimator,
            "params": params,
            "trained_until": self.trained_until,
            "trained_last_key": self.trained_last_key,
            "trained_at": self.trained_at,
            "trained_db_count": self.trained_db_count,
            "dataset_version": self.dataset_version,
            "comps": comps,
        }
        if self.form_estimator == FORM_EXP_LONG_TAIL:
            data["exp_form"] = {
                str(cid): {str(tid): [st.sum_gf, st.sum_ga, st.sum_w, st.count]
                           for tid, st in team_states.items()}
                for cid, team_states in self._exp_form.items()}
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> Optional["PoissonModel"]:
        p = Path(path)
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        model = cls(window_size=data["params"]["window_size"],
                    lambda_floor=data["params"]["lambda_floor"],
                    max_goals=data["params"]["max_goals"],
                    shrink_k=data["params"].get("shrink_k", 3.0),
                    form_estimator=data.get("form_estimator", FORM_LEGACY_WINDOW),
                    form_half_life=float(data["params"].get("form_half_life", 12.0)),
                    shrink_fixed_mass=data["params"].get("shrink_fixed_mass", 10.0))
        # schema 检查：venue 污染线（v1，venue home/away 被中立场污染）无法
        # 逆推——历史场次哪些是中立已不可知，venue baseline 不可恢复。
        # 不重建 comps（污染数据不用），标记 requires_full_retrain，
        # 训练侧强制全量重训；重训前禁止预测。
        # v2+（含新格式 v3）均可直接加载；estimator 由 form_estimator 字段决定，
        # 缺字段 → legacy_window（绝不默认 HL12，防止无声模型漂移）。
        version = data.get("schema_version")
        if version is None or int(version) < VENUE_SCHEMA_VERSION:
            model.trained_until = data.get("trained_until")
            model.trained_last_key = data.get("trained_last_key")
            model.trained_at = data.get("trained_at")
            model.trained_db_count = data.get("trained_db_count")
            model.dataset_version = data.get("dataset_version")
            model.requires_full_retrain = True
            logger.warning(
                "Poisson 模型为旧 schema v%s（当前 v%d，venue baseline 含中立场"
                "污染）→ requires_full_retrain，训练前禁止使用",
                version or 1, SCHEMA_VERSION)
            return model
        if model.form_estimator == FORM_EXP_LONG_TAIL:
            exp_form = data.get("exp_form")
            if not exp_form:
                # exp 声明但状态缺失 → 数据损坏，fail-closed（绝不静默降级 legacy）
                model.trained_until = data.get("trained_until")
                model.trained_last_key = data.get("trained_last_key")
                model.trained_at = data.get("trained_at")
                model.trained_db_count = data.get("trained_db_count")
                model.dataset_version = data.get("dataset_version")
                model.requires_full_retrain = True
                logger.warning("Poisson 模型声明 exp_long_tail 但缺少 exp_form "
                               "状态 → requires_full_retrain")
                return model
            for cid, team_states in exp_form.items():
                for tid, (sum_gf, sum_ga, sum_w, count) in team_states.items():
                    st = ExpFormState()
                    st.sum_gf = float(sum_gf)
                    st.sum_ga = float(sum_ga)
                    st.sum_w = float(sum_w)
                    st.count = int(count)
                    model._exp_form.setdefault(str(cid), {})[str(tid)] = st
        for cid, c in data["comps"].items():
            comp = CompState()
            comp.sum_home = c["sum_home"]
            comp.n_home = c["n_home"]
            comp.sum_away = c["sum_away"]
            comp.n_away = c["n_away"]
            comp.sum_all = c["sum_all"]
            comp.n_all = c["n_all"]
            for tid, t in c["teams"].items():
                ts = TeamState()
                ts.gf = [float(x) for x in t["gf"]]
                ts.ga = [float(x) for x in t["ga"]]
                comp.teams[tid] = ts
            model.comps[cid] = comp
        model.trained_until = data.get("trained_until")
        model.trained_last_key = data.get("trained_last_key")
        model.trained_at = data.get("trained_at")
        model.trained_db_count = data.get("trained_db_count")
        model.dataset_version = data.get("dataset_version")
        return model


def load_or_new(path: str | Path, cfg: dict) -> PoissonModel:
    model = PoissonModel.load(path)
    if model is not None:
        # 配置/state 语义验证（2026-08-16）：持久化参数必须与当前 config 一致。
        # 某路径漏传/改参数（如 shrink_k 训练=7.25 但加载回退 default）会让线上
        # 悄悄用旧参数——与旧 schema（v1）污染同级的 fail-closed：
        # 参数不一致 → requires_full_retrain（预测被禁，下次训练强制全量 refit）。
        cfg_params = {
            "window_size": int(cfg["poisson"]["window_size"]),
            "lambda_floor": float(cfg["poisson"]["lambda_floor"]),
            "max_goals": int(cfg["poisson"]["max_goals"]),
            "shrink_k": float(cfg["poisson"].get("shrink_k", 3.0)),
        }
        model_params = {
            "window_size": model.window,
            "lambda_floor": model.lambda_floor,
            "max_goals": model.max_goals,
            "shrink_k": model.shrink_k,
        }
        if model_params != cfg_params:
            diff = {k: (model_params[k], cfg_params[k])
                    for k in cfg_params if model_params[k] != cfg_params[k]}
            logger.warning("Poisson 持久化参数与 config 不一致（%s）→ "
                           "requires_full_retrain，重训前禁止预测", diff)
            model.requires_full_retrain = True
        logger.info("加载 Poisson 模型: %d 个赛事, 已训练至 %s",
                    len(model.comps), model.trained_until)
        return model
    return PoissonModel(window_size=cfg["poisson"]["window_size"],
                        lambda_floor=cfg["poisson"]["lambda_floor"],
                        max_goals=cfg["poisson"]["max_goals"],
                        shrink_k=cfg["poisson"].get("shrink_k", 3.0),
                        form_estimator=cfg["poisson"].get(
                            "form_estimator", FORM_LEGACY_WINDOW))
