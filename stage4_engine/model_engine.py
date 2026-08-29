"""
Model Engine — 模型概率面（Elo/Poisson，输入禁止有赔率）

只做：Elo、Poisson、λ_home/λ_away、score matrix、1X2、OU、BTTS、AH settlement。

架构约束：
- 本模块绝不读取任何赔率数据（防 Market Leakage），模型对象与权重由调用方注入
- 只依赖 stage3_model 的模型类；与其他引擎模块无任何 import 关系

result 编码约定（全局一致）：0=主胜 1=平 2=客胜。
"""
import hashlib
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """模型不可用（fail-closed）：Elo+Poisson 双模型就绪但无合法 champion 时抛出。

    禁止静默 fallback 到 default_weight_elo——mixed 权重必须有可审计来源。
    """


def _file_sha256(path) -> Optional[str]:
    """产物文件 sha256 指纹（16 字符截断）。

    Release Gate（2026-08-17 P0 修复）：必须与 producer 同一格式——
    cmd_pipeline 绑定 champion 时用 stage3_model/main._sha256（[:16]），
    skill/master.check_artifact_integrity 也用 [:16]。此前这里返回完整
    64 字符，导致任何带绑定的 champion 在 load_defaults 校验永远失败
    （producer/consumer schema mismatch，生产分析路径被阻断）。
    """
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return None


def _validate_champion(champion: Optional[dict], cfg: dict,
                       elo_path, poi_path) -> tuple[bool, str]:
    """champion 合法性校验（mixed 模式前置条件）。

    校验项：存在 / model_type=mixed / weight_elo 非空且 ∈[0,1] /
    elo_sha256 / poisson_sha256 与当前模型文件一致（champion 绑定产物版本）。
    返回 (ok, reason)；ok=False 时调用方必须 fail-closed，禁止使用默认权重。
    """
    if champion is None:
        return False, "registry 无 champion"
    if champion.get("model_type") not in (None, "mixed"):
        return False, f"champion model_type={champion.get('model_type')!r} 非 mixed"
    w = champion.get("weight_elo")
    if w is None:
        return False, f"champion(model_id={champion.get('model_id')}) 无 weight_elo"
    try:
        w = float(w)
    except (TypeError, ValueError):
        return False, f"champion weight_elo={w!r} 非法"
    if not (0.0 <= w <= 1.0):
        return False, f"champion weight_elo={w} 超出 [0,1]"
    # hash 绑定校验：champion 记录了产物 hash 就必须与当前文件一致——
    # 模型文件被未验证训练覆盖（hash 不匹配）→ 该 champion 权重不可信。
    # 旧库 champion 无 hash 记录（NULL）→ 无法校验，仅告警不拦截（兼容升级）。
    for col, path in (("elo_sha256", elo_path), ("poisson_sha256", poi_path)):
        bound = champion.get(col)
        if bound:
            cur = _file_sha256(path)
            if cur is not None and cur != bound:
                return False, (f"champion 绑定的 {col} 与当前模型文件不一致"
                               f"（文件可能被未验证训练覆盖）")
    return True, "ok"


def _settle(d: float, line: float) -> float:
    """单盘结算：净胜球 d vs 盘口 line（正=主让）。赢 1 / 走水 0.5 / 输 0。

    注意：0.5 是"结果分"口径（走水 = 退一半本金的概念在亚盘中是 push 全退，
    这里 0.5 仅用于拆半盘的加权，见 _settle_dist）。
    """
    if d > line:
        return 1.0
    if d == line:
        return 0.5
    return 0.0


def _settle_dist(matrix: list[list[float]], line: float) -> tuple[float, float, float]:
    """从比分矩阵算盘口结算分布 (p_win, p_push, p_lose)。

    亚盘语义：赢 = 全赢；走水 = 本金全退（push，计 1.0）；输 = 全输。
    """
    m = len(matrix) - 1
    win = push = 0.0
    for i in range(m + 1):
        for j in range(m + 1):
            p = matrix[i][j]
            d = i - j
            if d > line:
                win += p
            elif d == line:
                push += p  # 走水：全退
    lose = 1.0 - win - push
    return round(win, 6), round(push, 6), round(lose, 6)


def ah_settlement(matrix: list[list[float]], line: float) -> dict:
    """盘口结算分布；0.25 刻度盘按两半拆分（如 0.25 = 一半 0.0 + 一半 0.5）。"""
    if abs(line * 4) % 2 == 1:  # 0.25 刻度（如 0.25/0.75/-0.25/-0.75）
        lower, upper = line - 0.25, line + 0.25
        win_l, push_l, lose_l = _settle_dist(matrix, lower)
        win_u, push_u, lose_u = _settle_dist(matrix, upper)
        return {"line": line, "p_win": round(0.5 * win_l + 0.5 * win_u, 6),
                "p_push": round(0.5 * push_l + 0.5 * push_u, 6),
                "p_lose": round(0.5 * lose_l + 0.5 * lose_u, 6)}
    win, push, lose = _settle_dist(matrix, line)
    return {"line": line, "p_win": win, "p_push": push, "p_lose": lose}


def ah_outcome_distribution(matrix: list[list[float]], line: float) -> dict:
    """AH 结算 outcome 分布（home_cover / 让球方视角，2026-08-17 P0 修复）。

    返回 {full_win, half_win, push, half_loss, full_loss}——五态结算
    outcome 的独立概率，供 Stage 5/8 的 contract-specific confidence
    使用（不再把 quarter 半赢/半输权重折叠进加权 p_win）。

    - 整盘（.0/.5 刻度）：half_win = half_loss = 0
    - quarter 盘：同一比分在两半盘的结算结果**相关**（由同一净胜球
      决定），必须逐格组合判定（W+P → half_win，P+L → half_loss），
      不可按两半独立相乘。
    - away_cover / 受让方视角由调用方对称转换（win ↔ lose 互换）。

    判定语义与 _settle_dist 完全一致（d > line 赢 / d == line 走水），
    单一事实来源，禁止下游复制一套。
    """
    m = len(matrix) - 1
    out = {"full_win": 0.0, "half_win": 0.0, "push": 0.0,
           "half_loss": 0.0, "full_loss": 0.0}

    def _tag(d: float, hline: float) -> str:
        if d > hline:
            return "W"
        if d == hline:
            return "P"
        return "L"

    if abs(line * 4) % 2 == 1:  # 0.25 刻度：两半逐格组合
        lo, hi = line - 0.25, line + 0.25
        for i in range(m + 1):
            for j in range(m + 1):
                p = matrix[i][j]
                if p == 0.0:
                    continue
                d = i - j
                r = (_tag(d, lo), _tag(d, hi))
                if r == ("W", "W"):
                    out["full_win"] += p
                elif r == ("P", "P"):
                    out["push"] += p
                elif r == ("L", "L"):
                    out["full_loss"] += p
                elif "W" in r:      # (W,P) / (P,W)：半赢
                    out["half_win"] += p
                else:               # (P,L) / (L,P)：半输
                    out["half_loss"] += p
    else:
        win, push, lose = _settle_dist(matrix, line)
        out["full_win"], out["push"], out["full_loss"] = win, push, lose
    return {k: round(v, 6) for k, v in out.items()}


def _ou_settle(matrix: list[list[float]], line: float) -> tuple[float, float, float]:
    """总进球 vs 大小球线单盘结算：(p_over, p_push, p_under)。
    整数盘（如 2.0）：总进球 == 线 → 走水（push 全退）。"""
    m = len(matrix) - 1
    over = push = 0.0
    for i in range(m + 1):
        for j in range(m + 1):
            p = matrix[i][j]
            t = i + j
            if t > line:
                over += p
            elif t == line:
                push += p
    lose = 1.0 - over - push
    return round(over, 6), round(push, 6), round(lose, 6)


def ou_probability(matrix: list[list[float]], line: float
                   ) -> tuple[float, float, float]:
    """(p_over, p_push, p_under)：总进球 vs 大小球线。

    - X.5 半盘（2.5）：无走水，over+under=1
    - 整数盘（2.0）：总进球 == 线 → push（走水全退）
    - 1/4 盘（2.25）：拆成 2.0/2.5 各半（与亚盘拆半一致）
    """
    if abs(line * 4) % 2 == 1:  # 1/4 刻度
        lo, hi = line - 0.25, line + 0.25
        ov_l, ps_l, un_l = _ou_settle(matrix, lo)
        ov_h, ps_h, un_h = _ou_settle(matrix, hi)
        return (round(0.5 * ov_l + 0.5 * ov_h, 6),
                round(0.5 * ps_l + 0.5 * ps_h, 6),
                round(0.5 * un_l + 0.5 * un_h, 6))
    return _ou_settle(matrix, line)


def ou_outcome_distribution(matrix: list[list[float]], line: float) -> dict:
    """OU 结算 outcome 分布（over / 大球视角，2026-08-17 P0 修复）。

    返回 {full_win, half_win, push, half_loss, full_loss}——与
    ah_outcome_distribution 同构：quarter 线（2.25/2.75）逐格组合
    判定（总进球 t 对两半线），整数/半盘 half_* = 0。
    under / 小球视角由调用方对称转换（win ↔ lose 互换）。
    """
    m = len(matrix) - 1
    out = {"full_win": 0.0, "half_win": 0.0, "push": 0.0,
           "half_loss": 0.0, "full_loss": 0.0}

    def _tag(t: float, hline: float) -> str:
        if t > hline:
            return "W"
        if t == hline:
            return "P"
        return "L"

    if abs(line * 4) % 2 == 1:  # 1/4 刻度：两半逐格组合
        lo, hi = line - 0.25, line + 0.25
        for i in range(m + 1):
            for j in range(m + 1):
                p = matrix[i][j]
                if p == 0.0:
                    continue
                t = i + j
                r = (_tag(t, lo), _tag(t, hi))
                if r == ("W", "W"):
                    out["full_win"] += p
                elif r == ("P", "P"):
                    out["push"] += p
                elif r == ("L", "L"):
                    out["full_loss"] += p
                elif "W" in r:
                    out["half_win"] += p
                else:
                    out["half_loss"] += p
    else:
        over, push, under = _ou_settle(matrix, line)
        out["full_win"], out["push"], out["full_loss"] = over, push, under
    return {k: round(v, 6) for k, v in out.items()}


class ModelEngine:
    def __init__(self, elo=None, poisson=None, weight_elo: float = 0.5,
                 cfg: Optional[dict] = None):
        self.elo = elo
        self.poisson = poisson
        self.weight_elo = float(weight_elo)
        self.cfg = cfg or {}
        self.ou_lines = [float(x) for x in (cfg or {}).get("model", {}).get("ou_lines", [1.5, 2.5, 3.5])]
        self.ah_lines = [float(x) for x in (cfg or {}).get("model", {}).get("ah_lines", [])]

    # ── 预测 ───────────────────────────────────────────────

    def run(self, competition_id: str, home_id: Optional[str], away_id: Optional[str],
            is_neutral: bool = False) -> dict:
        """
        输出模型概率面：
          lambda / p_1x2 / score_matrix / ou / btts / ah_settlement / sources / venue
        两队缺失（未知队伍）→ 模型仍可预测（默认 1500 / 默认强度）。

        场地语义（2026-08-16 修复）：is_neutral 只表达真实场地属性，绝不因
        队伍未知而改写。unknown team 走独立通道：
          - Elo：主队身份未知 → suppress_home_advantage（只取消主场优势加成，
            不改变 is_neutral）
          - Poisson：λ 使用真实场地的 baseline（venue 差异属于场地，不属于队伍）
        输出 venue 字段便于审计两个维度的最终取值。
        """
        h = str(home_id) if home_id is not None else "unknown_home"
        a = str(away_id) if away_id is not None else "unknown_away"
        home_unknown = home_id is None or str(home_id).startswith("unknown")
        away_unknown = away_id is None or str(away_id).startswith("unknown")
        # 主队身份未知 → 不享受完整主场优势（独立通道，不冒充 neutral）
        suppress_home_adv = home_unknown

        p_elo = (self.elo.predict(h, a, is_neutral,
                                  suppress_home_advantage=suppress_home_adv)
                 if self.elo else None)
        poi_probs = None
        lam = None
        if self.poisson is not None:
            # Poisson 始终收到真实场地标志 is_neutral（venue baseline 属于场地）
            lam = self.poisson.lambdas(competition_id, h, a, is_neutral)
            if lam[0] is not None:
                poi_probs = self.poisson.probs(competition_id, h, a, is_neutral)

        p_poi = poi_probs["p_1x2"] if poi_probs else None

        # 混合（归一化兜底）
        if p_elo is not None and p_poi is not None:
            p_1x2 = [self.weight_elo * p_elo[k] + (1 - self.weight_elo) * p_poi[k]
                     for k in range(3)]
            source = f"mixed-w{self.weight_elo:.2f}"
        elif p_elo is not None:
            p_1x2 = list(p_elo)
            source = "elo_only"
        elif p_poi is not None:
            p_1x2 = list(p_poi)
            source = "poisson_only"
        else:
            p_1x2 = None
            source = "no_model"

        if p_1x2 is not None:
            total = sum(p_1x2)
            p_1x2 = [round(x / total, 6) for x in p_1x2]

        # 比分面（需 λ）
        score_matrix = None
        ou = None
        btts = None
        ah = None
        if lam is not None and lam[0] is not None and self.poisson is not None:
            score_matrix = self.poisson.score_matrix(lam[0], lam[1])
            ou = {str(line): {"p_over": ov, "p_push": ps, "p_under": un}
                  for line in self.ou_lines
                  for ov, ps, un in [ou_probability(score_matrix, line)]}
            # 矩阵尺寸随 λ 动态扩展 → m = len(matrix)-1（非固定 max_goals）
            m = len(score_matrix) - 1
            btts = round(sum(score_matrix[i][j]
                             for i in range(1, m + 1) for j in range(1, m + 1)), 6)
            ah = [ah_settlement(score_matrix, line) for line in self.ah_lines]

        return {
            "lambda": {"lam_home": round(lam[0], 4), "lam_away": round(lam[1], 4)}
                     if lam and lam[0] is not None else None,
            "p_1x2": p_1x2,
            "score_matrix": score_matrix,
            "ou": ou,
            "btts": btts,
            "ah_settlement": ah,
            # venue 审计字段：is_neutral = 真实场地属性；suppress_home_advantage =
            # unknown 主队的独立降级通道；team_known = 两队身份是否已知
            "venue": {
                "is_neutral": bool(is_neutral),
                "suppress_home_advantage": suppress_home_adv,
                "team_known": {"home": not home_unknown, "away": not away_unknown},
            },
            "sources": {
                "model": source,
                "weight_elo": self.weight_elo,
                # 概率来源 provenance：1X2 为 Elo/Poisson 混合；
                # 比分矩阵/AH/OU/BTTS 由纯 Poisson 进球模型计算
                "provenance": "1X2: mixed elo/poisson; AH/OU/BTTS: poisson goal model",
            },
        }

    # ── 加载默认（pipeline 用） ────────────────────────────

    @classmethod
    def load_defaults(cls, cfg: dict) -> tuple["ModelEngine", dict]:
        """
        加载阶段 3 产物：Elo/Poisson 模型文件 + registry champion 权重。

        返回 (engine, champion_info)。champion_info 含审计元数据：
          model_mode / champion_id / weight_elo / champion_version /
          champion_trained_until / champion_validation_passed

        模式与 fail-closed 规则（2026-08-16）：
          - Elo + Poisson 均可用 → mixed：必须有合法 champion
            （存在 / type=mixed / weight_elo ∈[0,1] / 产物 hash 绑定一致），
            否则抛 ModelUnavailableError——禁止静默 fallback 到 default_weight_elo
          - 仅 Elo 可用（Poisson 缺失或旧 schema 需重训）→ elo_only：合法场景，
            不需要 champion（weight 未使用），继续允许
          - 仅 Poisson 可用 → poisson_only：同理
          - 均不可用 → no_model（引擎返回 None 概率面）
        """
        from stage3_model.elo import EloModel
        from stage3_model.poisson import PoissonModel
        from stage3_model.registry import get_champion

        elo_path = cfg["model_dir"] / "elo_ratings.json"
        poi_path = cfg["model_dir"] / "poisson_models.json"
        elo = EloModel.load(elo_path)
        poisson = PoissonModel.load(poi_path)
        poi_usable = poisson is not None and not poisson.requires_full_retrain
        champion = get_champion(cfg["registry_db_path"])

        if elo is not None and poi_usable:
            # mixed 模式：无合法 champion → fail-closed（绝不用默认 0.5）
            ok, reason = _validate_champion(champion, cfg, elo_path, poi_path)
            if not ok:
                raise ModelUnavailableError(
                    f"Elo+Poisson 双模型就绪但 champion 不可用（{reason}）——"
                    f"禁止静默使用默认混合权重 {cfg['model']['default_weight_elo']}。"
                    f"请先运行阶段 3 训练+验证并 promote champion")
            weight_elo = float(champion["weight_elo"])
            model_mode = "mixed"
        else:
            weight_elo = float(cfg["model"]["default_weight_elo"])
            if elo is not None:
                model_mode = "elo_only"      # 合法场景：Poisson 无 coverage
            elif poi_usable:
                model_mode = "poisson_only"
            else:
                model_mode = "no_model"

        engine = cls(elo=elo, poisson=poisson, weight_elo=weight_elo, cfg=cfg)
        logger.info("Model Engine 加载: elo=%s poisson=%s mode=%s weight_elo=%s",
                    "有" if elo else "无", "有" if poisson else "无",
                    model_mode, weight_elo if model_mode == "mixed" else "(未使用)")

        # 审计元数据：mixed-w0.50 的真实来源可追溯（champion 或降级模式）
        metrics = (champion or {}).get("metrics_json") or {}
        val = (metrics or {}).get("validation") or {}
        val_summary = val.get("summary") or {}
        champion_info = {
            "model_mode": model_mode,
            "champion_id": champion.get("model_id") if champion else None,
            "weight_elo": weight_elo if model_mode == "mixed" else None,
            "champion_version": champion.get("version") if champion else None,
            "champion_trained_until": champion.get("trained_until") if champion else None,
            "champion_validation_passed": (val_summary.get("passed")
                                            if champion else None),
            # 模型版本追踪（2026-08-16 Stage 12）：产物自包含可审计
            "elo_sha256": champion.get("elo_sha256") if champion else None,
            "poisson_sha256": champion.get("poisson_sha256") if champion else None,
            "poisson_form_estimator": (poisson.form_estimator
                                       if poisson is not None else None),
        }
        return engine, champion_info
