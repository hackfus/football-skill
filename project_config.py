"""
全项目共享配置常量（单一来源，防止阶段间配置漂移）。

Stage 5 与 Stage 7 的 EV 阈值同源（2026-08-15 审计修正）：
- Stage 7 以 min_ev 作为最终决策阈值（EV 不足 → SKIP）
- Stage 5 以此作为候选 eligibility 阈值——低于它的报价候选在 Stage 7
  必然被淘汰，不应进入下游（一次真实运行 72,697 条候选中的低 EV 冗余
  即来自 Stage 5 min_ev=0.0 与 Stage 7 min_ev=0.05 的漂移）

两阶段 config 一律引用本常量，禁止各自硬编码数字。

Stage 5/7/8 EV 极端阈值同源（2026-08-16 第二阶段）：
- Stage 7 极端 EV（> ev_extreme_threshold）先做 quote sanity 验证
  （bookmaker tier / outlier / cross-book support）——异常 → SKIP，
  正常（真实高价）→ 放行 Candidate（阈值是异常触发器，非机械禁止）
- Stage 8 的 best EV 展示过滤使用同一阈值（展示层不再另立硬编码 0.3）
"""
DECISION_MIN_EV = 0.05
DECISION_EV_EXTREME = 0.5

# 关键风险判定（Research，2026-08-16 修复）：
# "关键风险"= 明确负面且高影响的伤情/停赛/阵容缺席——详细情报（首发公布、
# 轮换可能、伤愈复出）≠ 关键风险。命中负面词 且 未命中正面词。
# ingest.has_key_risks 与 stage7 key_risks 共用本判定（单一来源防漂移）。
KEY_RISK_NEGATIVE_TERMS = (
    "缺阵", "伤缺", "伤停", "受伤", "停赛", "禁赛", "缺席", "无缘",
    "报销", "赛季报销", "拉伤", "扭伤", "骨折", "撕裂", "挫伤", "伤病",
    "伤", "ruled out", "injured", "suspended", "doubtful",
    "absent", "out",
)
KEY_RISK_POSITIVE_TERMS = (
    "复出", "伤愈", "替补", "待命", "可出战", "可出场", "出场",
    "候补", "available", "return", "back", "cleared", "fits", "bench",
)


def is_key_risk(risk_type: str, detail: str) -> bool:
    """判定 risk 是否"关键风险"（负面且高影响）。

    仅 injury/suspension/lineup 类型参与；detail 命中负面词且未命中
    正面词才算。中性情报（首发/轮换/状态）不算关键风险。
    """
    t = str(risk_type or "").lower()
    if t not in ("injury", "suspension", "lineup"):
        return False
    text = str(detail or "").lower()
    has_neg = any(kw in text for kw in KEY_RISK_NEGATIVE_TERMS)
    if not has_neg:
        return False
    return not any(kw in text for kw in KEY_RISK_POSITIVE_TERMS)


# Quote Quality Gate（Stage 5）阈值（单一来源）
QUOTE_OUTLIER_REL_DEV = 0.12     # 相对 median 偏离 >12% 视为 cross-book outlier
QUOTE_OUTLIER_MAD_K = 3.0        # MAD 稳健 z 分 >3 视为 outlier
MIN_SUPPORT_FOR_UNKNOWN_TIER = 2 # unknown/low-tier 报价需 ≥2 家 support

# 冷门/背离执行诊断（2026-08-16 第三阶段）：
# 1x2 欧赔 ≥ 该值（隐含概率 ≤ 25%）且执行方向 ≠ 模型最高概率方向 →
# 标记 long_shot + direction_divergence（诊断标注，非阻断阈值——
# Stage 5/7/8 风控阈值不因标注改变）。
LONG_SHOT_PRICE = 4.0

# 冷门背离执行门槛（2026-08-16 用户策略要求"减少冷门、要稳定"）：
# 1x2 高赔（≥ LONG_SHOT_PRICE）且执行方向背离模型最高方向的候选，
# 模型裕度（p_model − breakeven_prob）低于该值 → SKIP
# （divergent_long_shot）。裕度 = EV 敏感性：模型尾部估计误差超过裕度
# 即亏——门槛保证只有模型对市场错误定价有充分信心的冷门才放行。
# 方向一致候选 / 让球 / 大小球不受影响。单一来源，禁止各阶段硬编码。
COLD_VALUE_MIN_MARGIN_PP = 8.0

# 冷门背离 EV 上限（2026-08-16 全链路审计：用户报告 +556%/+151% 等
# 荒谬 EV）：
# 1x2 高赔且背离模型最高方向的候选，EV 超过该值 → SKIP（cold_ev_cap）。
# 根源：模型在样本不足/低级别/女足赛事的尾部估计是幻觉，margin≥8pp
# 的"信心"不可靠；EV>30% 意味着模型认为市场错了 30pp 以上——真实市场
# 几乎不可能，是模型幻觉的特征（实测被拦案例：苏女超 away@50.0 EV+556%、
# 洪都甲 away@15.0 EV+151%）。上限后 CANDIDATE max EV 从 556% → 35%。
COLD_VALUE_MAX_EV = 0.30

# 决策层排除的赛事关键词（2026-08-16 用户反馈：球会友谊不应进下注清单）。
# 与联网黑名单同源（stage6 research_league_exclude 引用本常量，禁止
# 两处独立维护漂移）。命中 → Stage 7 SKIP(league_excluded)。
EXCLUDED_LEAGUE_KEYWORDS = ("友谊",)

# ── Stage 7 conflict resolution / exposure（2026-08-17 P0 修复）──
# 同场同 market family 的互斥 selection 同时正 EV ≠ 两个独立下注机会。
# 必须进入 conflict resolver（选一），并受 match exposure 约束。
# 单一来源，禁止 Stage 5/7/8 各算一套。
MAX_CONTRACTS_PER_MATCH = 1     # 每场最多执行的合同数（默认 1；>1 需组合风险理由）
CONFLICT_MIN_GAP = 5.0          # resolver 分差 < 该值 → 无法可靠决定 → 全部 WAIT（不硬选）
EDGE_HARD_CAP_PP = 20.0         # 模型-市场背离 hard cap：超过 → SKIP（极端分歧 fail-safe）
EDGE_SOFT_START_PP = 10.0       # 背离进入连续 penalty 的起点（原 edge_skip_pp 悬崖起点）

# 连续 edge penalty 的刻度（Stage 8 评分用，单位：总分/pp）：
# edge ∈ [EDGE_SOFT_START, EDGE_HARD_CAP] 时按比例扣分，避免 9.9/10.1 悬崖
EDGE_PENALTY_PER_PP = 0.5
