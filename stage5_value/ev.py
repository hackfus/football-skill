"""
EV / settlement 共享纯函数（Stage 5 生成候选 与 Stage 7 决策时点复核共用）

唯一来源原则（2026-08-16）：Stage 7 对 fallback / 漂移报价重算 EV 时，
禁止另写一套公式——1X2 / AH / OU / quarter line / push 的结算语义必须与
Stage 5 完全一致。本模块是两阶段共用的 EV 公式层：

  - settlement（p_win/p_push/p_lose、quarter line 拆半）→ stage4_engine
    的 ah_settlement / ou_probability（stage4 纯函数，本模块只转交不重写）
  - EV 公式（EV = p_sel × price − p_other，push 全退不计）→ 本模块

指标与 quote 变化的关系（公式口径，测试覆盖）：
  - ev         ：跟 quote（odds/water/line）——执行报价变化必须重算
  - edge_pp    ：1x2 不跟 quote（reference 是 analysis 时点 p_market 快照，
                 与执行报价无关，见 value_engine._base_record）；
                 AH/OU 跟 line 与水位（fair_p 与 market reference 都按线结算），
                 line/water 变化时必须重算（见 stage7 decide._recompute_ev）
"""
from typing import Optional

from stage4_engine.model_engine import ah_settlement, ou_probability

# ── EV 公式（唯一来源） ────────────────────────────────────


def ev_1x2(p_model: float, odds: float) -> float:
    """1X2：EV = P_model[selection] × odds − 1。"""
    return p_model * odds - 1.0


def ev_ah_home(p_win: float, home_water: float, p_lose: float) -> float:
    """亚盘主队（home_cover）视角：EV = P_win × water − P_lose（走水全退不计）。"""
    return p_win * home_water - p_lose


def ev_ah_away(p_lose: float, away_water: float, p_win: float) -> float:
    """亚盘客队（away_cover）视角：EV = P_lose × water − P_win。"""
    return p_lose * away_water - p_win


def ev_ou_over(p_over: float, over_water: float, p_under: float) -> float:
    """大小球大球（over）：EV = P_over × water − P_under。"""
    return p_over * over_water - p_under


def ev_ou_under(p_under: float, under_water: float, p_over: float) -> float:
    """大小球小球（under）：EV = P_under × water − P_over。"""
    return p_under * under_water - p_over


# ── 结算（统一转交 stage4 纯函数，含 quarter line 拆半 / push） ──


def settle_ah(matrix: list[list[float]], line: float) -> dict:
    """AH 结算分布 {p_win, p_push, p_lose}（0.25 刻度盘按两半拆分）。"""
    return ah_settlement(matrix, line)


def settle_ou(matrix: list[list[float]], line: float) -> dict:
    """OU 结算分布 {p_over, p_push, p_under}（含整数盘 push / 1/4 线拆半）。"""
    p_over, p_push, p_under = ou_probability(matrix, line)
    return {"p_over": p_over, "p_push": p_push, "p_under": p_under}


# ── 市场 reference（水位隐含 no-vig，edge_pp 用） ────────────


def ah_cover_probability(quotes: list[dict], line: Optional[float] = None
                         ) -> Optional[float]:
    """水位隐含的主队 cover 概率（港赔 → decimal implied → no-vig）。

    line 非空 → 只统计同一盘口线公司（异线混平均失真）。
    quotes 元素需含 live_handicap_value / live_home_water / live_away_water
    （Stage 5 的 odds_asian_current 行与 Stage 7 QuoteIndex 行同构）。
    """
    probs = []
    for q in quotes:
        if line is not None and q.get("live_handicap_value") != line:
            continue
        hw, aw = q.get("live_home_water"), q.get("live_away_water")
        if hw and aw:
            q_h = 1.0 / (1.0 + hw)
            q_a = 1.0 / (1.0 + aw)
            probs.append(q_h / (q_h + q_a))
    return round(sum(probs) / len(probs), 6) if probs else None


def ou_over_probability(quotes: list[dict], line: Optional[float] = None
                        ) -> Optional[float]:
    """水位隐含的大球概率（港赔 → decimal → no-vig）。

    quotes 元素需含 live_total_line_value / live_over_water / live_under_water。
    """
    probs = []
    for q in quotes:
        if line is not None and q.get("live_total_line_value") != line:
            continue
        ow, uw = q.get("live_over_water"), q.get("live_under_water")
        if ow and uw:
            q_o = 1.0 / (1.0 + ow)
            q_u = 1.0 / (1.0 + uw)
            probs.append(q_o / (q_o + q_u))
    return round(sum(probs) / len(probs), 6) if probs else None


# ── 组合入口：按实际可执行报价计算 EV ───────────────────────


def compute_ev(market_type: str, selection: str, p_model: float,
               p_push: Optional[float], line_saved: Optional[float],
               matrix: Optional[list[list[float]]], quote: dict
               ) -> Optional[float]:
    """用冻结模型概率 + 实际可执行报价计算 EV。返回 None = 无法结算。

    参数：
      p_model   — Stage 5 保存的选中方概率（1x2=选择概率；ah/ou=p_win 或
                   p_lose/p_over/p_under，取决于 selection）
      p_push    — ah/ou 的 push 概率（Stage 5 保存；matrix 缺失时推导
                  对手概率用：p_other = 1 − p_model − p_push）
      line_saved— Stage 5 候选原盘口线（同线且 matrix 缺失时可不用矩阵）
      matrix    — score_matrix（analysis 记录）；None 且执行线 == 原线时
                  用保存的 p_model/p_push 推导
      quote     — 实际可执行报价 {odds 或 water, line}

    结算语义（与 Stage 5 完全一致）：
      1X2 : EV = p_model × odds − 1
      AH  : EV = p_win × water − p_lose（push 全退，quarter line 由
             settle_ah 按两半拆分）
      OU  : EV = p_over × water − p_under（整数盘 push / 1/4 线同 settle_ou）
    """
    if market_type == "1x2":
        odds = quote.get("odds")
        if not odds or odds <= 1:
            return None
        return ev_1x2(p_model, float(odds))

    line = quote.get("line")
    water = quote.get("water")
    if line is None or water is None:
        return None
    line = float(line)
    water = float(water)
    # 结算概率：优先 score_matrix 按执行线结算；matrix 缺失且执行线 == 原线
    # 时用保存的 p_model/p_push 推导（p_other = 1 − p_model − p_push）
    if matrix is not None:
        st = settle_ah(matrix, line) if market_type == "ah" \
            else settle_ou(matrix, line)
        if market_type == "ah":
            p_win, p_lose = st["p_win"], st["p_lose"]
            return (ev_ah_home(p_win, water, p_lose) if selection == "home_cover"
                    else ev_ah_away(p_lose, water, p_win))
        p_over, p_under = st["p_over"], st["p_under"]
        return (ev_ou_over(p_over, water, p_under) if selection == "over"
                else ev_ou_under(p_under, water, p_over))
    if p_push is None or line_saved is None or abs(line - float(line_saved)) > 1e-9:
        return None  # 无线矩阵且线已变 → 无法结算（调用方 fail-closed SKIP）
    p_other = 1.0 - p_model - float(p_push)
    if market_type == "ah":
        return (ev_ah_home(p_model, water, p_other) if selection == "home_cover"
                else ev_ah_away(p_model, water, p_other))
    return (ev_ou_over(p_model, water, p_other) if selection == "over"
            else ev_ou_under(p_model, water, p_other))
