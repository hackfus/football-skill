"""
Elo 模型 — 全局单 ratings 空间，增量训练

- 初始 rating 1500；K=20；比较时主队 +home_advantage（中立场不加）
- 结果分：胜 1 / 平 0.5 / 负 0
- 1X2 概率：P_draw = draw_base × 2×min(E_home, E_away)（势均力敌平局多），
  剩余概率按 E_home/E_away 比例分配并归一化
- 平局率基准：draw_base 与"固定/学习"状态分离——
    draw_fixed=True  （配置指定）→ 永远用配置值
    draw_fixed=False （自动学习）→ 每场滚动更新 draw_count / total_games
  增量训练时新增平局持续进入累计（不再冻结在首次估计值）
- 增量：加载已有 ratings（含 trained_until），只训练其后的比赛
- schema v2：draw_count / draw_fixed 持久化；旧 schema（无此状态）→
  requires_full_retrain（训练状态不可靠，不静默迁移后继续增量）
- 模型本体存文件（models/elo_ratings.json），注册表库存元数据

输入只含赛果（无赔率），满足"模型输入禁止有赔率"的架构约束。
"""
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# 持久化 schema 版本（2026-08-14 Elo 修复）：
#   v1 = expected() 客队方向返回对象错误 / draw_base 状态缺失（冻结）/ 无 draw_count
#   v2 = expected() 恒返回第一个 rating 参数方概率；draw_count+draw_fixed 持久化
SCHEMA_VERSION = 2


class EloModel:
    def __init__(self, initial_rating: float = 1500, k_factor: float = 20,
                 home_advantage: float = 65, draw_base: Optional[float] = None):
        self.initial = float(initial_rating)
        self.k = float(k_factor)
        self.home_adv = float(home_advantage)
        self.draw_base = draw_base      # 当前平局率数值（学习模式随数据滚动）
        # 平局率状态分离：配置指定 → 固定；None → 从数据学习（持续更新）
        self.draw_fixed = draw_base is not None
        self.draw_count = 0             # 累计平局场次（持久化，增量继续累计）
        self.ratings: dict[str, float] = {}
        self.games: dict[str, int] = {}     # 各队累计场次
        self.last_ts: dict[str, str] = {}   # 各队最近比赛时间
        self.trained_until: Optional[str] = None
        self.trained_last_key: Optional[str] = None  # 增量游标（与 trained_until 组合成 (time, key)）
        self.total_games = 0
        self.trained_db_count: Optional[int] = None  # 训练时库内总场次（增量/全量判定用）
        self.dataset_version: Optional[str] = None   # 训练库数据指纹（历史修订检测）
        # 旧 schema（v1）加载标记：训练状态不可靠 → 必须先全量重训
        self.requires_full_retrain = False

    # ── 核心公式 ────────────────────────────────────────────

    def expected(self, rating: float, opp_rating: float, is_home: bool,
                 is_neutral: bool = False,
                 suppress_home_advantage: bool = False) -> float:
        """
        API contract：恒返回【第一个参数 rating 所属球队】的 expected score（0-1）。

        主场优势只作用于主队侧：
          is_home=True  → rating 方是主队：给自己 +home_adv
          is_home=False → rating 方是客队：给对手（主队）opp_rating +home_adv
          is_neutral    → 双方都不加
        suppress_home_advantage（2026-08-16）：主队身份未知时的独立降级通道——
        只取消主场优势加成，不改 is_neutral 的场地语义（unknown team 与 neutral
        venue 是两个维度，见 model_engine.run）。效果等价于"该主队不享受主场优势"。
        最后始终计算"rating 相对对手"，不因主客位置交换返回对象。

        对称性：expected(r1, r2, is_home=True) + expected(r2, r1, is_home=False) = 1
        （中立场同理，双方均无加成）。
        """
        if is_neutral or suppress_home_advantage:
            self_eff, opp_eff = rating, opp_rating
        elif is_home:
            self_eff, opp_eff = rating + self.home_adv, opp_rating
        else:  # rating 方为客队：主队（opp_rating）享受主场优势
            self_eff, opp_eff = rating, opp_rating + self.home_adv
        return 1.0 / (1.0 + 10 ** ((opp_eff - self_eff) / 400.0))

    def update(self, home_id: str, away_id: str, result: int,
               ts: str, is_neutral: bool = False) -> tuple[float, float]:
        """
        按一场赛果更新两队 rating，返回 (旧主队分, 旧客队分) 前的 expected。

        result 编码：0=主胜 1=平 2=客胜（与概率数组索引一致）。
        """
        rh = self.ratings.get(home_id, self.initial)
        ra = self.ratings.get(away_id, self.initial)
        eh = self.expected(rh, ra, True, is_neutral)
        ea = self.expected(ra, rh, False, is_neutral)   # 客队视角（symmetry 保证 eh+ea≈1）

        if result == 0:
            sh, sa = 1.0, 0.0
        elif result == 1:
            sh, sa = 0.5, 0.5
        else:
            sh, sa = 0.0, 1.0

        self.ratings[home_id] = rh + self.k * (sh - eh)
        self.ratings[away_id] = ra + self.k * (sa - ea)
        self.games[home_id] = self.games.get(home_id, 0) + 1
        self.games[away_id] = self.games.get(away_id, 0) + 1
        self.last_ts[home_id] = ts
        self.last_ts[away_id] = ts
        self.trained_until = ts
        self.total_games += 1
        # 平局率学习：学习模式（非配置固定）下平局计数滚动更新 draw_base
        if result == 1:
            self.draw_count += 1
        if not self.draw_fixed and self.total_games > 0:
            self.draw_base = self.draw_count / self.total_games

    # ── 预测 ───────────────────────────────────────────────

    def predict(self, home_id: str, away_id: str,
                is_neutral: bool = False,
                suppress_home_advantage: bool = False) -> tuple[float, float, float]:
        """1X2 概率 (p_home, p_draw, p_away)。

        suppress_home_advantage：只取消主队的主场优势加成（主队身份未知时用），
        不改变 is_neutral 的场地语义。
        """
        rh = self.ratings.get(home_id, self.initial)
        ra = self.ratings.get(away_id, self.initial)
        eh = self.expected(rh, ra, True, is_neutral, suppress_home_advantage)
        ea = self.expected(ra, rh, False, is_neutral, suppress_home_advantage)

        draw_base = self.draw_base if self.draw_base is not None else 0.26
        draw = draw_base * 2 * min(eh, ea)
        remain = 1.0 - draw
        ph = remain * eh / (eh + ea) if (eh + ea) > 0 else remain * 0.5
        pa = remain * ea / (eh + ea) if (eh + ea) > 0 else remain * 0.5
        return (ph, draw, pa)

    # ── 训练（按时间序） ───────────────────────────────────

    def train(self, matches: list[dict], from_cursor: Optional[tuple] = None,
              from_ts: Optional[str] = None) -> int:
        """
        按时间序训练。matches 需已按 (time, match_key) 排序。

        from_cursor：(time, match_key) 二元组增量游标——同开赛时间（同分钟多场）
        或新补录的场次不会漏训（仅用时间比较会静默跳过）。
        from_ts：旧版兼容（仅时间比较）。
        返回实际训练场次数。
        """
        n = 0
        for m in matches:
            if from_cursor is not None:
                c = (m["time"], m.get("match_key") or "")
                if c <= from_cursor:
                    continue
            elif from_ts and m["time"] <= from_ts:
                continue
            self.update(m["home_team_id"], m["away_team_id"], m["result"],
                        m["time"], bool(m.get("is_neutral")))
            self.trained_last_key = m.get("match_key")
            n += 1
        if self.total_games > 0 and not self.draw_fixed:
            logger.info("Elo 平局率 draw_base（学习模式）: %.4f（%d/%d 场）",
                        self.draw_base, self.draw_count, self.total_games)
        return n

    # ── 持久化 ─────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model_type": "elo",
            "schema_version": SCHEMA_VERSION,
            "params": {"initial_rating": self.initial, "k_factor": self.k,
                       "home_advantage": self.home_adv, "draw_base": self.draw_base},
            "ratings": self.ratings,
            "games": self.games,
            "last_ts": self.last_ts,
            "trained_until": self.trained_until,
            "trained_last_key": self.trained_last_key,
            "total_games": self.total_games,
            "draw_count": self.draw_count,
            "draw_fixed": self.draw_fixed,
            "trained_db_count": self.trained_db_count,
            "dataset_version": self.dataset_version,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> Optional["EloModel"]:
        p = Path(path)
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        model = cls(initial_rating=data["params"]["initial_rating"],
                    k_factor=data["params"]["k_factor"],
                    home_advantage=data["params"]["home_advantage"],
                    draw_base=data["params"].get("draw_base"))
        # schema 检查：旧版本（v1）无 draw_count/draw_fixed 训练状态，
        # draw_base 可能冻结在部分数据上——训练状态不可靠，不静默迁移，
        # 标记 requires_full_retrain，训练侧强制全量重训
        version = data.get("schema_version")
        if version is None or int(version) < SCHEMA_VERSION:
            model.trained_until = data.get("trained_until")
            model.trained_last_key = data.get("trained_last_key")
            model.total_games = int(data.get("total_games", 0))
            model.trained_db_count = data.get("trained_db_count")
            model.dataset_version = data.get("dataset_version")
            model.requires_full_retrain = True
            logger.warning(
                "Elo 模型为旧 schema v%s（当前 v%d，draw 训练状态不可靠）"
                "→ requires_full_retrain，重训前禁止使用",
                version or 1, SCHEMA_VERSION)
            return model
        model.ratings = {str(k): float(v) for k, v in data["ratings"].items()}
        model.games = {str(k): int(v) for k, v in data["games"].items()}
        model.last_ts = {str(k): str(v) for k, v in data["last_ts"].items()}
        model.trained_until = data.get("trained_until")
        model.trained_last_key = data.get("trained_last_key")
        model.total_games = int(data.get("total_games", 0))
        model.draw_count = int(data.get("draw_count", 0))
        model.draw_fixed = bool(data.get("draw_fixed", model.draw_fixed))
        model.trained_db_count = data.get("trained_db_count")
        model.dataset_version = data.get("dataset_version")
        return model


def load_or_new(path: str | Path, cfg: dict) -> EloModel:
    """加载已有模型做增量；不存在则新建。"""
    model = EloModel.load(path)
    if model is not None:
        logger.info("加载 Elo 模型: %d 队, 已训练至 %s",
                    len(model.ratings), model.trained_until)
        return model
    return EloModel(initial_rating=cfg["elo"]["initial_rating"],
                    k_factor=cfg["elo"]["k_factor"],
                    home_advantage=cfg["elo"]["home_advantage"],
                    draw_base=cfg["elo"]["draw_base"])
