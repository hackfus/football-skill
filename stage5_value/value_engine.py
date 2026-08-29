"""
Value Engine — P_model 与真实 quote 对比产生 EV

- EV 只由 P_model（阶段 4 analysis.jsonl 冻结快照）与可执行报价（football.db）计算
- P_market（去水共识）仅作 benchmark / market state → edge_pp 信息字段
- Reference Market 与 Executable Quote 显式区分
- Value 绑定 price + bookmaker_id + bookmaker_name + timestamp + line

EV 公式（2026-08-16 起与 Stage 7 共用 stage5_value.ev 唯一来源）：
  1X2 : EV = P_model[selection] × odds − 1
  亚盘: EV(主) = P_win(line) × home_water − P_lose(line)
        EV(客) = P_lose(line) × away_water − P_win(line)   （走水退本，不计入）
  大小球: EV(大) = P_over(line) × over_water − P_under(line)
          EV(小) = P_under(line) × under_water − P_over(line)

任意盘口线用 analysis 的 score_matrix 重算（复用 stage4 纯函数 ah_settlement / ou_probability）。

Contract 聚合（2026-08-15）：
- 投注合同唯一键 = (match_id, market_type, selection, line)；
  同一合同在多家 bookmaker 的重复报价不再各自成为完整候选
- 每合同保留 Top K（默认 3）可执行报价：best 进 executable_quote，
  其余进 fallback_quotes（Stage 7 决策时按序复核轮换）
- 不同 line / selection / market_type 绝不合并（quarter-line、AH 正负方向严格区分）
- 报价携带稳定 company_id（不只用展示名）
"""
import logging
import sqlite3
from collections import Counter
from datetime import datetime
from typing import Optional

from .ev import (ah_cover_probability, ev_1x2, ev_ah_away, ev_ah_home,
                 ev_ou_over, ev_ou_under, ou_over_probability,
                 settle_ah, settle_ou)
from .quote_quality import (BookmakerTierResolver, is_outlier, support_ok)

logger = logging.getLogger(__name__)

SELECTIONS = {"1x2": ("home", "draw", "away"),
              "ah": ("home_cover", "away_cover"),
              "ou": ("over", "under")}

_TS_FMT = "%Y-%m-%d %H:%M:%S"


def contract_key(match_id, market_type: str, selection: str,
                 line: Optional[float]) -> tuple:
    """投注合同唯一键。line 保留原始值（quarter-line 与 AH 正负方向严格区分）。

    - 1x2：line=None，selection ∈ {home, draw, away}
    - AH：line=让球值（如 0.25/0.5/0.75，含正负方向），selection ∈ {home_cover, away_cover}
    - OU：line=总进球线（如 2.5/2.75），selection ∈ {over, under}
    """
    return (str(match_id), market_type, selection,
            round(line, 6) if line is not None else None)


def _timestamp_key(ts: Optional[str]) -> tuple:
    """报价新鲜度排序键：新者在前（缺失/无法解析排最后）。"""
    if not ts:
        return (0,) * 6
    try:
        dt = datetime.strptime(ts, _TS_FMT)
    except ValueError:
        return (0,) * 6
    return (-dt.year, -dt.month, -dt.day, -dt.hour, -dt.minute, -dt.second)


class ValueEngine:
    def __init__(self, fb_conn: sqlite3.Connection, cfg: dict):
        self.conn = fb_conn
        self.cfg = cfg
        self.min_ev = float(cfg["min_ev"])
        self.max_quotes = int(cfg["max_quotes_per_match"])
        self.top_k = int(cfg.get("top_k_quotes_per_contract", 3))
        self._stats = Counter()  # 统计桶（run() 时重置；恒等链见 run()）
        # Quote Quality Gate（2026-08-16）：bookmaker tier + cross-book outlier
        self.tier_resolver = BookmakerTierResolver(
            cfg.get("bookmaker_tiers_path"))
        self.outlier_rel_dev = float(cfg.get("quote_outlier_rel_dev", 0.12))
        self.outlier_mad_k = float(cfg.get("quote_outlier_mad_k", 3.0))
        self.min_support = int(cfg.get("min_support_for_unknown_tier", 2))
        self.ev_extreme = float(cfg.get("ev_extreme_threshold", 0.5))

    # ── 报价加载（football.db 即时数据，保留稳定 company_id） ──

    def _load_1x2_quotes(self, match_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT company_id, company_name, live_home_win, live_draw,
                      live_away_win, created_at
               FROM odds_1x2 WHERE match_id = ?""", (match_id,)).fetchall()
        return [dict(r) for r in rows]

    def _load_ah_quotes(self, match_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT company_id, company_name, live_handicap_value,
                      live_home_water, live_away_water, created_at
               FROM odds_asian_current
               WHERE match_id = ? AND is_closed = 0""", (match_id,)).fetchall()
        return [dict(r) for r in rows]

    def _load_ou_quotes(self, match_id: str) -> list[dict]:
        rows = self.conn.execute(
            """SELECT company_id, company_name, live_total_line_value,
                      live_over_water, live_under_water, created_at
               FROM odds_overdown_current
               WHERE match_id = ? AND is_closed = 0""", (match_id,)).fetchall()
        return [dict(r) for r in rows]

    # ── 单场评估 ──────────────────────────────────────────

    def evaluate_match(self, rec: dict) -> list[dict]:
        """对一场比赛输出 EV>min_ev、按投注合同聚合（Top K 报价）的候选列表。"""
        model = rec.get("model") or {}
        market = rec.get("market") or {}
        cm = market.get("current_market") or {}
        p_1x2 = model.get("p_1x2")
        matrix = model.get("score_matrix")
        p_market = cm.get("p_market") if not cm.get("unavailable") else None
        overround = cm.get("overround")
        base = {
            "match_id": str(rec["match_id"]),
            "league_name": rec.get("league_name"),
            "home_team": rec.get("home_team"),
            "away_team": rec.get("away_team"),
            "kickoff": rec.get("kickoff"),
            "reference_market": {"p_market": p_market, "overround": overround},
        }
        out: list[dict] = []
        # 每场报价只加载一次（消除 AH/OU reference 计算的逐公司 N+1 查询）
        q_1x2 = self._load_1x2_quotes(base["match_id"])
        q_ah = self._load_ah_quotes(base["match_id"])
        q_ou = self._load_ou_quotes(base["match_id"])
        if p_1x2:
            out.extend(self._eval_1x2(base, p_1x2, p_market, q_1x2))
        if matrix:
            out.extend(self._eval_ah(base, matrix, p_market, q_ah))
            out.extend(self._eval_ou(base, matrix, p_market, q_ou))
        # Quote Quality Gate（2026-08-16）：outlier / 孤立报价剔除
        #（support_n 回填 + 统计），之后才做合同聚合
        out = self._filter_quote_quality(out)
        # 同一投注合同在多家 bookmaker 的重复报价 → 每合同保留 Top K
        out = self._aggregate_contracts(out)
        # 每市场类型限流（聚合后按合同 EV 降序）
        if self.max_quotes > 0:
            out = self._cap_quotes(out)
        return out

    def _filter_quote_quality(self, candidates: list[dict]) -> list[dict]:
        """质量门过滤：孤立报价（support_n==1 且 tier≥3）与 cross-book
        outlier 不进入正式候选（统计计数，不丢弃诊断信息）。

        同合同有效报价数 support_n 在此回填到 quote_quality（供 Stage7 审计）。
        """
        support: dict[tuple, int] = Counter()
        for c in candidates:
            support[contract_key(c["match_id"], c["market_type"],
                                 c["selection"], c.get("line"))] += 1
        kept = []
        for c in candidates:
            qq = c.get("quote_quality") or {}
            key = contract_key(c["match_id"], c["market_type"],
                               c["selection"], c.get("line"))
            n = support[key]
            qq["support_n"] = n
            qq["isolated"] = not support_ok(int(qq.get("tier", 4)), n,
                                            self.min_support)
            c["quote_quality"] = qq
            if qq.get("outlier"):
                self._stats["outlier_rejected_quotes"] += 1
                continue
            if qq.get("isolated"):
                self._stats["isolated_rejected_quotes"] += 1
                continue
            kept.append(c)
        return kept

    def _base_record(self, base: dict, market_type: str, selection: str,
                     line: Optional[float], p_model: float,
                     p_reference: Optional[float], quote: dict,
                     ev: float, fair_p: Optional[float] = None) -> dict:
        rec = dict(base)
        rec["market_type"] = market_type
        rec["selection"] = selection
        rec["line"] = line
        rec["p_model"] = round(p_model, 6)
        # edge 与市场对比需同口径：AH/OU 含 push 分解（p_model=p_win），市场是二元
        # no-vig 概率 → 用条件公平概率 fair_p = p_win/(p_win+p_lose) 对比
        rec["edge_pp"] = round(
            ((fair_p if fair_p is not None else p_model) - p_reference) * 100, 2) \
            if p_reference is not None else None
        rec["executable_quote"] = quote
        rec["ev"] = round(ev, 6)
        # Quote Quality（2026-08-16）：bookmaker tier / cross-book outlier /
        # 孤立保护支持数——Stage7 极端 EV 检查与审计使用
        rec.setdefault("quote_quality", {
            "tier": 4, "tier_name": "unknown",
            "outlier": False, "support_n": 1, "isolated": False,
        })
        # EV 极端标记（异常检查触发器；Stage7 结合质量验证，不在此剔除）
        if ev > self.ev_extreme:
            rec["ev_extreme"] = True
        return rec

    def _eval_1x2(self, base: dict, p_1x2: list[float],
                  p_market: Optional[list[float]],
                  quotes: Optional[list[dict]] = None) -> list[dict]:
        out = []
        qs = quotes if quotes is not None else self._load_1x2_quotes(base["match_id"])
        # cross-book outlier：同一 (match, selection) 的 odds 组（robust）
        _ODDS_COLS = ("live_home_win", "live_draw", "live_away_win")
        price_groups = {k: [float(x[_ODDS_COLS[k]]) for x in qs
                            if x[_ODDS_COLS[k]] and x[_ODDS_COLS[k]] > 1]
                        for k in range(3)}
        for q in qs:
            odds = (q["live_home_win"], q["live_draw"], q["live_away_win"])
            for k, sel in enumerate(SELECTIONS["1x2"]):
                self._stats["total_quotes"] += 1
                o = odds[k]
                if not o or o <= 1:
                    self._stats["invalid_quotes"] += 1
                    continue
                self._stats["valid_quotes"] += 1
                ev = ev_1x2(p_1x2[k], o)   # 共享公式（与 Stage 7 重算同源）
                if ev <= self.min_ev:
                    self._stats["low_ev_quotes"] += 1
                    continue
                self._stats["eligible_quotes"] += 1
                ref = p_market[k] if p_market else None
                rec = self._base_record(
                    base, "1x2", sel, None, p_1x2[k], ref,
                    {"company_id": q.get("company_id"),
                     "bookmaker": q["company_name"], "odds": o, "water": None,
                     "timestamp": q.get("created_at"), "line": None},
                    ev)
                rec["quote_quality"] = {
                    "tier": self.tier_resolver.tier_of(q.get("company_id"),
                                                       q["company_name"]),
                    "tier_name": self.tier_resolver.tier_name(
                        self.tier_resolver.tier_of(q.get("company_id"),
                                                   q["company_name"])),
                    "outlier": is_outlier(o, price_groups[k],
                                          self.outlier_rel_dev,
                                          self.outlier_mad_k),
                    "support_n": 0,   # 聚合层回填（同合同有效报价数）
                    "isolated": False,  # 聚合层回填
                }
                # contract_probability（2026-08-17 P0 修复，统一五态 schema）：
                # 1x2 结算只有 full_win = P(selection) / full_loss = 1−P，
                # 无 push/half（五态和 = 1 数学一致）
                rec["contract_probability"] = {
                    "full_win": round(p_1x2[k], 6), "half_win": 0.0,
                    "push": 0.0, "half_loss": 0.0,
                    "full_loss": round(1.0 - p_1x2[k], 6),
                    "selection_prob": round(p_1x2[k], 6),
                }
                out.append(rec)
        return out

    def _eval_ah(self, base: dict, matrix: list[list[float]],
                 p_market: Optional[list[float]],
                 quotes: Optional[list[dict]] = None) -> list[dict]:
        out = []
        qs = quotes if quotes is not None else self._load_ah_quotes(base["match_id"])
        # cross-book outlier：同一 (match, line) 的主/客水位组（robust）
        hw_groups: dict[float, list[float]] = {}
        aw_groups: dict[float, list[float]] = {}
        for x in qs:
            ln = x["live_handicap_value"]
            if ln is None or not x["live_home_water"] or not x["live_away_water"]:
                continue
            if abs(round(ln * 4) - ln * 4) > 1e-7:
                continue
            hw_groups.setdefault(float(ln), []).append(float(x["live_home_water"]))
            aw_groups.setdefault(float(ln), []).append(float(x["live_away_water"]))
        for q in qs:
            self._stats["total_quotes"] += 2   # selection 粒度（home/away 双向）
            line = q["live_handicap_value"]
            hw, aw = q["live_home_water"], q["live_away_water"]
            if line is None or not hw or not aw:
                self._stats["invalid_quotes"] += 2
                continue
            if abs(round(line * 4) - line * 4) > 1e-7:
                self._stats["invalid_quotes"] += 2
                continue  # 非 0.25 刻度盘口（页面异常）不参与 EV 计算
            self._stats["valid_quotes"] += 2
            tier = self.tier_resolver.tier_of(q.get("company_id"),
                                              q["company_name"])
            qq = {"tier": tier,
                  "tier_name": self.tier_resolver.tier_name(tier),
                  "outlier": False, "support_n": 0, "isolated": False}
            st = settle_ah(matrix, float(line))   # 共享结算（quarter line 拆半）
            p_win, p_push, p_lose = st["p_win"], st["p_push"], st["p_lose"]
            # contract_probability（2026-08-17 P0 修复）：五态结算 outcome
            # 分布（stage4 单一事实来源），供 Stage 8 contract-specific
            # confidence 使用——不再让下游复用 max(p_1x2) 或加权 p_win 冒充。
            # home_cover 视角；away_cover 对称转换（win ↔ lose）。
            from stage4_engine.model_engine import ah_outcome_distribution
            od = ah_outcome_distribution(matrix, float(line))
            # 市场 reference 只统计同一盘口线的公司（不同线混平均会失真）；
            # 直接过滤已加载的 quotes（不再逐公司 SQL）
            ref_cover = self._ah_cover_probability(
                base["match_id"], line=line, quotes=quotes)
            # edge 对比用条件公平概率（剔除 push）：p_win/(p_win+p_lose)
            fair_h = p_win / (p_win + p_lose) if (p_win + p_lose) > 0 else None
            fair_a = p_lose / (p_win + p_lose) if (p_win + p_lose) > 0 else None
            # 主队（让球方视角）
            ev_h = ev_ah_home(p_win, hw, p_lose)   # 共享公式
            if ev_h <= self.min_ev:
                self._stats["low_ev_quotes"] += 1
            else:
                self._stats["eligible_quotes"] += 1
                rec = self._base_record(
                    base, "ah", "home_cover", line, p_win, ref_cover,
                    {"company_id": q.get("company_id"),
                     "bookmaker": q["company_name"], "odds": None, "water": hw,
                     "timestamp": q.get("created_at"), "line": line}, ev_h,
                    fair_p=fair_h)
                rec["p_push"] = p_push
                # contract_probability（home_cover 视角原样；selection_prob =
                # 加权赢率 full_win + 0.5*half_win，与 EV 公式同口径）
                rec["contract_probability"] = {
                    "full_win": od["full_win"], "half_win": od["half_win"],
                    "push": od["push"],
                    "half_loss": od["half_loss"], "full_loss": od["full_loss"],
                    "selection_prob": round(od["full_win"] + 0.5 * od["half_win"], 6),
                }
                rec["quote_quality"] = dict(qq, outlier=is_outlier(
                    hw, hw_groups.get(float(line), [hw]),
                    self.outlier_rel_dev, self.outlier_mad_k))
                out.append(rec)
            # 客队（受让方视角）
            ev_a = ev_ah_away(p_lose, aw, p_win)   # 共享公式
            if ev_a <= self.min_ev:
                self._stats["low_ev_quotes"] += 1
            else:
                self._stats["eligible_quotes"] += 1
                ref_away = (1 - ref_cover) if ref_cover is not None else None
                rec = self._base_record(
                    base, "ah", "away_cover", line, p_lose, ref_away,
                    {"company_id": q.get("company_id"),
                     "bookmaker": q["company_name"], "odds": None, "water": aw,
                     "timestamp": q.get("created_at"), "line": line}, ev_a,
                    fair_p=fair_a)
                rec["p_push"] = p_push
                # away_cover 视角：受让方（win ↔ lose 互换，半赢 ↔ 半输）
                rec["contract_probability"] = {
                    "full_win": od["full_loss"], "half_win": od["half_loss"],
                    "push": od["push"],
                    "half_loss": od["half_win"], "full_loss": od["full_win"],
                    "selection_prob": round(od["full_loss"] + 0.5 * od["half_loss"], 6),
                }
                rec["quote_quality"] = dict(qq, outlier=is_outlier(
                    aw, aw_groups.get(float(line), [aw]),
                    self.outlier_rel_dev, self.outlier_mad_k))
                out.append(rec)
        return out

    def _eval_ou(self, base: dict, matrix: list[list[float]],
                 p_market: Optional[list[float]],
                 quotes: Optional[list[dict]] = None) -> list[dict]:
        out = []
        qs = quotes if quotes is not None else self._load_ou_quotes(base["match_id"])
        ow_groups: dict[float, list[float]] = {}
        uw_groups: dict[float, list[float]] = {}
        for x in qs:
            ln = x["live_total_line_value"]
            if ln is None or not x["live_over_water"] or not x["live_under_water"]:
                continue
            if abs(round(ln * 4) - ln * 4) > 1e-7:
                continue
            ow_groups.setdefault(float(ln), []).append(float(x["live_over_water"]))
            uw_groups.setdefault(float(ln), []).append(float(x["live_under_water"]))
        for q in qs:
            self._stats["total_quotes"] += 2   # selection 粒度（over/under 双向）
            line = q["live_total_line_value"]
            ow, uw = q["live_over_water"], q["live_under_water"]
            if line is None or not ow or not uw:
                self._stats["invalid_quotes"] += 2
                continue
            if abs(round(line * 4) - line * 4) > 1e-7:
                self._stats["invalid_quotes"] += 2
                continue  # 非 0.25 刻度线（页面异常）不参与 EV 计算
            self._stats["valid_quotes"] += 2
            tier = self.tier_resolver.tier_of(q.get("company_id"),
                                              q["company_name"])
            qq = {"tier": tier,
                  "tier_name": self.tier_resolver.tier_name(tier),
                  "outlier": False, "support_n": 0, "isolated": False}
            st = settle_ou(matrix, float(line))   # 共享结算（整数盘 push / 1/4 拆半）
            p_over, p_push, p_under = st["p_over"], st["p_push"], st["p_under"]
            # contract_probability（2026-08-17 P0 修复）：五态结算 outcome
            # 分布（over 视角；under 对称转换），供 Stage 8 contract-specific
            # confidence 使用——禁止复用 max(p_1x2)。
            from stage4_engine.model_engine import ou_outcome_distribution
            od = ou_outcome_distribution(matrix, float(line))
            ref_over = self._ou_over_probability(
                base["match_id"], line=line, quotes=quotes)
            fair_o = p_over / (p_over + p_under) if (p_over + p_under) > 0 else None
            fair_u = p_under / (p_over + p_under) if (p_over + p_under) > 0 else None
            # EV：走水全退（push 不参与）；整数/1/4 盘的 over/under 概率已正确拆算
            ev_o = ev_ou_over(p_over, ow, p_under)   # 共享公式
            if ev_o <= self.min_ev:
                self._stats["low_ev_quotes"] += 1
            else:
                self._stats["eligible_quotes"] += 1
                rec = self._base_record(
                    base, "ou", "over", line, p_over, ref_over,
                    {"company_id": q.get("company_id"),
                     "bookmaker": q["company_name"], "odds": None, "water": ow,
                     "timestamp": q.get("created_at"), "line": line}, ev_o,
                    fair_p=fair_o)
                rec["p_push"] = p_push
                rec["p_under"] = p_under
                # over 视角原样；selection_prob = full_win + 0.5*half_win
                rec["contract_probability"] = {
                    "full_win": od["full_win"], "half_win": od["half_win"],
                    "push": od["push"],
                    "half_loss": od["half_loss"], "full_loss": od["full_loss"],
                    "selection_prob": round(od["full_win"] + 0.5 * od["half_win"], 6),
                }
                rec["quote_quality"] = dict(qq, outlier=is_outlier(
                    ow, ow_groups.get(float(line), [ow]),
                    self.outlier_rel_dev, self.outlier_mad_k))
                out.append(rec)
            ev_u = ev_ou_under(p_under, uw, p_over)   # 共享公式
            if ev_u <= self.min_ev:
                self._stats["low_ev_quotes"] += 1
            else:
                self._stats["eligible_quotes"] += 1
                ref_under = (1 - ref_over) if ref_over is not None else None
                rec = self._base_record(
                    base, "ou", "under", line, p_under, ref_under,
                    {"company_id": q.get("company_id"),
                     "bookmaker": q["company_name"], "odds": None, "water": uw,
                     "timestamp": q.get("created_at"), "line": line}, ev_u,
                    fair_p=fair_u)
                rec["p_push"] = p_push
                rec["p_over"] = p_over
                # under 视角：win ↔ lose 互换
                rec["contract_probability"] = {
                    "full_win": od["full_loss"], "half_win": od["half_loss"],
                    "push": od["push"],
                    "half_loss": od["half_win"], "full_loss": od["full_win"],
                    "selection_prob": round(od["full_loss"] + 0.5 * od["half_loss"], 6),
                }
                rec["quote_quality"] = dict(qq, outlier=is_outlier(
                    uw, uw_groups.get(float(line), [uw]),
                    self.outlier_rel_dev, self.outlier_mad_k))
                out.append(rec)
        return out

    # 互斥 selection 对（同 match/market/line）
# ── Contract 聚合（每合同 Top K 可执行报价） ──────────

    @staticmethod
    def _quote_sort_key(c: dict) -> tuple:
        """排序：EV 降序 → 报价时间新者优先 → company_id/bookmaker 字典序（确定性）。"""
        q = c["executable_quote"]
        return (-c["ev"], _timestamp_key(q.get("timestamp")),
                str(q.get("company_id") or ""), str(q.get("bookmaker") or ""))

    def _aggregate_contracts(self, candidates: list[dict]) -> list[dict]:
        """按投注合同聚合：同一合同只保留 Top K 报价，best 进 executable_quote。

        top_k <= 0 → 不聚合（保持旧行为）。
        不同 line / selection / market_type 的报价天然落在不同合同键，绝不合并。
        """
        if self.top_k <= 0:
            return candidates
        groups: dict[tuple, list[dict]] = {}
        for c in candidates:
            groups.setdefault(contract_key(c["match_id"], c["market_type"],
                                           c["selection"], c.get("line")),
                              []).append(c)
        out: list[dict] = []
        for key, group in groups.items():
            group.sort(key=self._quote_sort_key)
            keep = group[:self.top_k]
            best = keep[0]
            rec = dict(best)  # 组内 p_model/p_push/line 等模型侧字段一致，best 为代表
            rec["contract"] = {"match_id": key[0], "market_type": key[1],
                               "selection": key[2], "line": key[3]}
            rec["fallback_quotes"] = [c["executable_quote"] for c in keep[1:]]
            rec["quote_count"] = len(group)  # 该合同合格报价总数（聚合前）
            out.append(rec)
        return out

    # ── reference 概率（市场水位隐含，与模型无关） ────────

    def _ah_cover_probability(self, match_id: str,
                              line: Optional[float] = None,
                              quotes: Optional[list[dict]] = None
                              ) -> Optional[float]:
        """水位隐含的主队 cover 概率（共享公式，Stage 7 决策时点同源重算）。

        line 非空 → 只统计同一盘口线公司（异线混平均失真）。
        quotes 传入时使用内存列表（评估循环内复用，避免逐公司 SQL）。
        """
        rows = (quotes if quotes is not None
                else self._load_ah_quotes(match_id))
        return ah_cover_probability(rows, line)

    def _ou_over_probability(self, match_id: str,
                             line: Optional[float] = None,
                             quotes: Optional[list[dict]] = None
                             ) -> Optional[float]:
        """水位隐含的大球概率（共享公式，Stage 7 决策时点同源重算）。

        line 非空 → 只统计同一总进球线的公司。
        quotes 传入时使用内存列表（评估循环内复用，避免逐公司 SQL）。
        """
        rows = (quotes if quotes is not None
                else self._load_ou_quotes(match_id))
        return ou_over_probability(rows, line)

    def _cap_quotes(self, candidates: list[dict]) -> list[dict]:
        """按 max_quotes_per_match 限制每场每市场类型候选数（per-match）。

        2026-08-16 审计 F2 修复：原实现为**全局**按市场类型排序取 top N——
        多场运行时低 EV 比赛该市场类型的全部候选会被整体截掉，与配置名
        "per match"契约不符（单场测试无法暴露）。修复为按 match_id 分组后
        各自截断。max_quotes <= 0 → 不限制（保持原行为）。
        """
        if self.max_quotes <= 0:
            return candidates
        by_match: dict[str, list[dict]] = {}
        for c in candidates:
            by_match.setdefault(str(c["match_id"]), []).append(c)
        capped = []
        for match_cands in by_match.values():
            for mt in ("1x2", "ah", "ou"):
                group = sorted((c for c in match_cands
                                if c["market_type"] == mt),
                               key=lambda c: c["ev"], reverse=True)
                capped.extend(group[:self.max_quotes])
        return capped

    # ── 批量入口 ──────────────────────────────────────────

    def run(self, records: list[dict]) -> dict:
        """对全部 analysis 记录输出候选 + 汇总（含 candidate explosion 统计）。"""
        self._stats.clear()
        candidates: list[dict] = []
        matches_with = 0
        for rec in records:
            cands = self.evaluate_match(rec)
            if cands:
                matches_with += 1
            candidates.extend(cands)

        # ── 统计恒等链（2026-08-16 修复 D） ──
        #   total_quotes = invalid_quotes + valid_quotes
        #   valid_quotes = low_ev_quotes + eligible_quotes
        #   eligible_quotes = outlier_rejected + isolated_rejected + accepted
        # 修复前：invalid 未计入 raw，eligible = raw − invalid − low_ev 重复扣减
        total = self._stats["total_quotes"]
        invalid = self._stats["invalid_quotes"]
        valid = self._stats["valid_quotes"]
        low_ev = self._stats["low_ev_quotes"]
        eligible = self._stats["eligible_quotes"]
        outlier_rej = self._stats["outlier_rejected_quotes"]
        isolated_rej = self._stats["isolated_rejected_quotes"]
        accepted = eligible - outlier_rej - isolated_rej
        # 恒等断言（生产防御：统计桶定义漂移即失败）
        assert total == invalid + valid,             f"统计恒等破坏: total({total}) != invalid({invalid}) + valid({valid})"
        assert valid == low_ev + eligible,             f"统计恒等破坏: valid({valid}) != low_ev({low_ev}) + eligible({eligible})"
        assert eligible == outlier_rej + isolated_rej + accepted,             f"统计恒等破坏: eligible({eligible}) != 质量剔除({outlier_rej}+{isolated_rej}) + accepted({accepted})"
        unique_contracts = len({contract_key(c["match_id"], c["market_type"],
                                             c["selection"], c.get("line"))
                                for c in candidates})
        quotes_after = sum(1 + len(c.get("fallback_quotes") or [])
                           for c in candidates)

        # ── 同场双向候选诊断（2026-08-16 C，不阻断） ──
        dual_stats = _dual_side_diagnostics(candidates)

        summary = {
            "total_matches": len(records),
            "matches_with_candidates": matches_with,
            "total_candidates": len(candidates),
            # 规范统计键（恒等链见上）
            "total_quotes": total,
            "valid_quotes": valid,
            "invalid_quotes": invalid,
            "low_ev_quotes": low_ev,
            "eligible_quotes": eligible,
            "outlier_rejected_quotes": outlier_rej,
            "isolated_rejected_quotes": isolated_rej,
            "selected_quotes": quotes_after,
            # 旧键兼容（语义已更新：raw 现含 invalid，不再重复扣减）
            "raw_quote_candidates": total,
            "eligible_candidates": eligible,
            "unique_contracts": unique_contracts,
            "quotes_after_top_k": quotes_after,
            "filtered_low_ev": low_ev,
            "filtered_invalid": invalid,
            "compression_ratio": round(total / quotes_after, 2) if quotes_after else None,
            "by_market_type": dict(Counter(c["market_type"] for c in candidates)),
            "by_selection": dict(Counter(c["selection"] for c in candidates)),
            "by_league": dict(Counter(c["league_name"] or "(未知)" for c in candidates)),
            "ev_buckets": {
                "ev_gt_0.05": sum(1 for c in candidates if c["ev"] > 0.05),
                "ev_gt_0.02": sum(1 for c in candidates if c["ev"] > 0.02),
                "ev_gt_0": sum(1 for c in candidates if c["ev"] > 0),
            },
            # 同场双向候选（C）：互斥 selection 同合同都产生候选（诊断）
            "dual_side_contracts": dual_stats["dual_side"],
            "arbitrage_like_contracts": dual_stats["arbitrage_like"],
            "dual_side_details": dual_stats["details"][:50],
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        return {"candidates": candidates, "summary": summary}


_EXCLUSIVE_PAIRS = {
    "1x2": [("home", "draw"), ("home", "away"), ("draw", "away")],
    "ah": [("home_cover", "away_cover")],
    "ou": [("over", "under")],
}


def _dual_side_diagnostics(candidates: list[dict]) -> dict:
    """同场双向候选诊断（C，2026-08-16）：同 (match, market, line) 下互斥
    selection 同时产生候选 → 标记（跨书商有效价差合法，不阻断）。

    arbitrage_like：AH/OU 双向同时 EV>0（理论上套利空间）→ 提示审计。
    """
    by_contract: dict[tuple, dict] = {}
    for c in candidates:
        # 按 (match, market, line) 分组（不含 selection）——
        # 同一合同的多方向候选都收进 selections 集合
        key = (str(c["match_id"]), c["market_type"], c.get("line"))
        by_contract.setdefault(key, {"selections": set(), "ev": {}})
        by_contract[key]["selections"].add(c["selection"])
        by_contract[key]["ev"][c["selection"]] = c["ev"]
    dual = 0
    arb = 0
    details = []
    for key, info in by_contract.items():
        sels = info["selections"]
        for a, b in _EXCLUSIVE_PAIRS.get(key[1], []):
            if a in sels and b in sels:
                dual += 1
                detail = {"match_id": key[0], "market_type": key[1],
                          "line": key[2], "selections": [a, b],
                          "ev": {a: info["ev"][a], b: info["ev"][b]}}
                if info["ev"][a] > 0 and info["ev"][b] > 0:
                    arb += 1
                    detail["arbitrage_like"] = True
                details.append(detail)
    return {"dual_side": dual, "arbitrage_like": arb, "details": details}

