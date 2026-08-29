"""
编排 — 加载 value/analysis/research + 决策时点报价复核 → 规则判定 → Immutable Ledger

对每个候选：
  1. 从 value.jsonl 取 EV/edge/selection/quote
  2. 从 analysis.jsonl 取队伍历史（context teams n_games）
  3. 从 research.jsonl 取情报风险（has_key_risks）
  4. 决策时点重查 football.db 复核报价（消失/漂移 → SKIP）
  5. rules.evaluate → CANDIDATE / WAIT / SKIP
  6. 立即写入 Immutable Forward Ledger（append-only + 哈希链）
"""
import json
import logging
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from .rules import (evaluate, precheck, CandidateContext,
                    DECISION_CANDIDATE, DECISION_WAIT, DECISION_SKIP, quote_drifted, _site_now, R_RESEARCH_MISSING,
                    R_RESEARCH_STALE, R_EV_RECOMPUTE)
from .ledger import Ledger

logger = logging.getLogger(__name__)

# 报价复核：selection → 列名
_ODDS_COL = {"home": "live_home_win", "draw": "live_draw", "away": "live_away_win"}

# 每批写入 ledger 的条数：批量写只打开一次文件 + 整批一次 fsync；
# 异常中断时最多丢失本批尚未落盘的缓冲（与原逐条 append 相比极小）
_LEDGER_BATCH = 2000
# 2026-08-17 lineage：当前编排 run_id（decide 入口设置，_record 写入每条
# 决策记录——进程内单 run 执行，无并发风险）
_CURRENT_RUN_ID: Optional[str] = None
_WATER_COL = {"home_cover": "live_home_water", "away_cover": "live_away_water",
              "over": "live_over_water", "under": "live_under_water"}


_EXCLUSIVE_SELECTIONS = {
    "1x2": [("home", "draw"), ("home", "away"), ("draw", "away")],
    "ah": [("home_cover", "away_cover")],
    "ou": [("over", "under")],
}


def _contradictory_candidates(rows: list[dict]) -> dict:
    """同场双向 CANDIDATE 诊断（C，2026-08-16）：互斥 selection 同时
    CANDIDATE → 记录（跨书商有效价差合法，不阻断；arbitrage-like 提示）。"""
    by_contract: dict[tuple, dict] = {}
    for d in rows:
        if d.get("decision") != "CANDIDATE":
            continue
        key = (d["match_id"], d["market_type"], d["selection"], d.get("line"))
        by_contract.setdefault(key, {})
        by_contract[key] = {"ev": d.get("ev"), "quote": d.get("quote_snapshot") or {}}
    pairs = {}
    for key in by_contract:
        # 同 match/market/line 的互斥 selection 都 CANDIDATE → 逐对检查
        match_id, market_type, selection, line = key
        if selection is None:
            continue
        for a, b in _EXCLUSIVE_SELECTIONS.get(market_type, []):
            key_a = (match_id, market_type, a, line)
            key_b = (match_id, market_type, b, line)
            if key_a in by_contract and key_b in by_contract:
                ev_a, ev_b = by_contract[key_a]["ev"], by_contract[key_b]["ev"]
                detail = {"match_id": match_id, "market_type": market_type,
                          "line": line, "selections": [a, b],
                          "ev": {a: ev_a, b: ev_b},
                          "bookmakers": [by_contract[key_a]["quote"].get("bookmaker"),
                                         by_contract[key_b]["quote"].get("bookmaker")]}
                if (ev_a or 0) > 0 and (ev_b or 0) > 0:
                    detail["arbitrage_like"] = True
                pairs[f"{match_id}|{market_type}|{line}|{a}|{b}"] = detail
    details = list(pairs.values())
    return {"count": len(details),
            "arbitrage_like": sum(1 for d in details if d.get("arbitrage_like")),
            "details": details}


def _load_indexed(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    index = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                index[str(rec.get("match_id"))] = rec
    return index


def _latest(cfg: dict, suffix: str, filename: str) -> Optional[Path]:
    candidates = sorted(cfg["output_root"].glob(f"*_{suffix}/{filename}"), reverse=True)
    return candidates[0] if candidates else None


def recheck_quote(conn: sqlite3.Connection, cand: dict, quote: dict) -> Optional[dict]:
    """决策时点复核单个报价。返回 {odds|water, line}；None = 报价已消失。

    company_id 优先匹配（稳定 identity）；旧 value 产物无 company_id 或
    查不到时回退 company_name（展示名可能带后缀变化）。
    """
    match_id = str(cand["match_id"])
    market_type = cand["market_type"]
    selection = cand["selection"]
    cid = quote.get("company_id")
    name = quote.get("bookmaker")

    def _find(sql_cols: str, table: str, extra: str) -> Optional[dict]:
        if cid:
            row = conn.execute(
                f"SELECT {sql_cols} FROM {table} WHERE match_id = ? "
                f"AND company_id = ? {extra}", (match_id, cid)).fetchone()
            if row:
                return dict(row)
        if not name:
            return None
        return conn.execute(
            f"SELECT {sql_cols} FROM {table} WHERE match_id = ? "
            f"AND company_name = ? {extra}", (match_id, name)).fetchone()

    if market_type == "1x2":
        col = _ODDS_COL.get(selection)
        if not col:
            return None
        row = _find(f"{col} AS v", "odds_1x2", "")
        return {"odds": row["v"]} if row and row["v"] else None
    if market_type == "ah":
        col = _WATER_COL.get(selection)
        if not col:
            return None
        # 复核必须同时核对盘口线：线变 + 水位未变 ≠ 无变化（不同 betting contract）
        row = _find("live_handicap_value AS line, {c} AS w".format(c=col),
                    "odds_asian_current", "AND is_closed = 0")
        if not row or not row["w"] or row["line"] is None:
            return None
        return {"water": row["w"], "line": row["line"]}
    if market_type == "ou":
        col = _WATER_COL.get(selection)
        if not col:
            return None
        row = _find("live_total_line_value AS line, {c} AS w".format(c=col),
                    "odds_overdown_current", "AND is_closed = 0")
        if not row or not row["w"] or row["line"] is None:
            return None
        return {"water": row["w"], "line": row["line"]}
    return None


def pick_quote(conn: sqlite3.Connection, cand: dict, cfg: dict
               ) -> tuple[dict, Optional[dict]]:
    """在 best + fallback 报价中选出第一个当前仍可执行（存在且未漂移）的报价。

    返回 (quote, current)：
    - 有可用报价 → (该报价, 复核结果)
    - 全部已消失 → (best 占位, None)      → rules 报 quote_gone
    - 存在但全部漂移 → (最后漂移者, 其复核结果) → rules 报 quote_changed

    单条 SQL 路径（保留用于测试对比/兼容）；pipeline 主路径用 QuoteIndex。
    """
    quotes = [cand.get("executable_quote")] + list(cand.get("fallback_quotes") or [])
    quotes = [q for q in quotes if q]
    drifted = None
    for quote in quotes:
        current = recheck_quote(conn, cand, quote)
        if current is None:
            continue  # 报价已消失 → 试下一个 fallback
        if quote_drifted(cand["market_type"], quote, current, cfg):
            drifted = (quote, current)  # 存在但漂移 → 试下一个 fallback
            continue
        return quote, current
    if drifted:
        return drifted
    return cand.get("executable_quote") or {}, None


# 报价索引表配置：表名 → (selection 所需列, 盘口线列, 附加 WHERE)
_QUOTE_TABLES = {
    "1x2": ("odds_1x2", ("live_home_win", "live_draw", "live_away_win"), None, ""),
    "ah": ("odds_asian_current",
           ("live_home_water", "live_away_water"), "live_handicap_value",
           "AND is_closed = 0"),
    "ou": ("odds_overdown_current",
           ("live_over_water", "live_under_water"), "live_total_line_value",
           "AND is_closed = 0"),
}


class QuoteIndex:
    """批量报价索引：少量 SQL 加载 survivor 所需全部报价，内存查找。

    - 每个 market_type 一次 SELECT（match_id IN (...)），查询次数 O(1)
    - 索引键 (market_type, match_id, company_id) 与 (market_type, match_id,
      company_name)——同一 (match_id, company_id) 在 1X2/AH/OU 三表同时存在时
      不会跨市场串行（first-wins ≈ fetchone）
    - recheck() 与单条 recheck_quote() 语义完全一致（company_id 优先 + name 回退）
    - line 直接用 DB 原始值比较（JSON roundtrip 的 float 精确等值，无近似匹配）
    """

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self._by_id: dict[tuple, dict] = {}
        self._by_name: dict[tuple, dict] = {}
        self._by_match: dict[tuple, list[dict]] = {}
        self.queries = 0
        self.rows_loaded = 0

    def load(self, candidates: list[dict]) -> None:
        """加载 candidates 涉及 match 的全部报价（每市场类型一次 SQL）。"""
        needs: dict[str, set] = {"1x2": set(), "ah": set(), "ou": set()}
        for c in candidates:
            needs[c["market_type"]].add(str(c["match_id"]))
        for market_type, (table, cols, line_col, extra) in _QUOTE_TABLES.items():
            mids = sorted(needs[market_type])
            if not mids:
                continue
            select_cols = cols + ((line_col,) if line_col else ())
            ph = ",".join("?" * len(mids))
            rows = self.conn.execute(
                f"SELECT company_id, company_name, match_id, "
                f"{', '.join(select_cols)} FROM {table} "
                f"WHERE match_id IN ({ph}) {extra}".rstrip(),
                mids).fetchall()
            self.queries += 1
            self.rows_loaded += len(rows)
            for r in rows:
                row = dict(r)
                self._by_id.setdefault(
                    (market_type, row["match_id"], row["company_id"]), row)
                self._by_name.setdefault(
                    (market_type, row["match_id"], row["company_name"]), row)
                self._by_match.setdefault(
                    (market_type, row["match_id"]), []).append(row)

    def rows_for(self, market_type: str, match_id) -> list[dict]:
        """该 (market_type, match_id) 的全部加载行（所有公司）。

        供决策时点 market reference（水位隐含 no-vig）重算——与 Stage 5
        value_engine._ah_cover_probability 的输入同构（含 line 字段）。
        """
        return list(self._by_match.get((market_type, str(match_id)), ()))

    def recheck(self, cand: dict, quote: dict) -> Optional[dict]:
        """内存版复核（与 recheck_quote 单条 SQL 语义一致）。"""
        market_type = cand["market_type"]
        selection = cand["selection"]
        cid = quote.get("company_id")
        name = quote.get("bookmaker")
        mid = str(cand["match_id"])
        table, cols, line_col, _ = _QUOTE_TABLES[market_type]
        row = self._by_id.get((market_type, mid, cid)) if cid else None
        if row is None and name:
            row = self._by_name.get((market_type, mid, name))
        if row is None:
            return None
        if market_type == "1x2":
            col = _ODDS_COL.get(selection)
            if not col:
                return None
            v = row.get(col)
            return {"odds": v} if v else None
        col = _WATER_COL.get(selection)
        if not col:
            return None
        line = row.get(line_col)
        w = row.get(col)
        if not w or line is None:
            return None
        return {"water": w, "line": line}

    def pick(self, cand: dict, cfg: dict) -> tuple[dict, Optional[dict]]:
        """内存版 pick_quote（与单条 SQL 路径同语义，0 次 SQL）。"""
        quotes = [cand.get("executable_quote")] + list(cand.get("fallback_quotes") or [])
        quotes = [q for q in quotes if q]
        drifted = None
        for quote in quotes:
            current = self.recheck(cand, quote)
            if current is None:
                continue
            if quote_drifted(cand["market_type"], quote, current, cfg):
                drifted = (quote, current)
                continue
            return quote, current
        if drifted:
            return drifted
        return cand.get("executable_quote") or {}, None


def _build_ctx(cand: dict, ana: Optional[dict], research_index: dict,
               comp_routes: dict, quote: dict, quote_current: Optional[dict],
               cfg: dict, now, research_status: Optional[str] = None,
               ev: Optional[float] = None,
               edge_pp: Optional[float] = None) -> CandidateContext:
    """构造规则上下文（quote 可为 best 或 pick 后的选中报价）。

    ev / edge_pp：决策时点重算值（见 _recompute_price）；None → 用
    Stage 5 候选原值（未重算路径，如 precheck 或报价已消失）。
    """
    # 冷门/背离诊断（2026-08-16 第三阶段）：注入规则层做稳定性门槛
    diag = _cold_value_diag(cand, ana, quote)
    return CandidateContext(
        ev=float(ev) if ev is not None else float(cand["ev"]),
        edge_pp=edge_pp if edge_pp is not None else cand.get("edge_pp"),
        selection=cand["selection"],
        market_type=cand["market_type"],
        league_name=cand.get("league_name"),
        kickoff=cand.get("kickoff"),
        quote_timestamp=quote.get("timestamp"),
        quote_odds=quote.get("odds"),
        quote_water=quote.get("water"),
        quote_line=quote.get("line"),
        team_n_games=_team_games(ana),
        research=research_index.get(str(cand["match_id"]))
        if str(cand["match_id"]) in research_index else None,
        quote_current=quote_current,
        quote_quality=cand.get("quote_quality"),
        is_cup=_comp_is_cup(ana, comp_routes),
        research_status=research_status,
        long_shot=diag["long_shot"],
        direction_divergence=diag["direction_divergence"],
        prob_margin_pp=diag["prob_margin_pp"],
        # 2026-08-17 P0：赛事验证 gate（analysis 附加字段）
        competition_validation_status=(ana or {}).get("competition_validation_status"),
        competition_validation_n=int((ana or {}).get("competition_validation_n") or 0),
        now=now,
    )


def _quote_price_equal(market_type: str, stage5_q: dict, current_q: dict) -> bool:
    """Stage 5 原报价与决策时点复核值是否完全一致（浮点容差）。

    仅比较价格字段（odds 或 water + line）——身份（company_id/bookmaker）
    由调用方确认（picked quote 是否即原 best）。
    """
    if market_type == "1x2":
        return (stage5_q.get("odds") is not None
                and current_q.get("odds") is not None
                and abs(float(stage5_q["odds"]) - float(current_q["odds"])) <= 1e-9)
    return (stage5_q.get("water") is not None and current_q.get("water") is not None
            and abs(float(stage5_q["water"]) - float(current_q["water"])) <= 1e-9
            and stage5_q.get("line") is not None and current_q.get("line") is not None
            and abs(float(stage5_q["line"]) - float(current_q["line"])) <= 1e-9)


def _recompute_price(cand: dict, ana: Optional[dict], quote: dict,
                     quote_current: Optional[dict], index: QuoteIndex, cfg: dict
                     ) -> tuple[Optional[float], Optional[float], str,
                                Optional[str]]:
    """决策时点价格指标重算：最终 decision 必须针对"现在实际可执行的报价"。

    返回 (ev, edge_pp, ev_source, skip_reason)：
      ev_source — "recomputed"（按 quote_current 重算）/ "stage5"（沿用）
      skip_reason — 报价已变但无法重算（p_model 缺失 / 结算数据缺失）→
                    R_EV_RECOMPUTE（fail-closed，绝不沿用 Stage 5 旧 EV）

    规则（与 stage5_value.ev 公式单一来源）：
    - 执行报价 == Stage 5 原 best（身份 + 价格完全一致）→ 沿用 Stage 5
      ev/edge_pp（Test 5：值在浮点容差内相等）
    - 报价变化（fallback / 漂移）→ EV 必按 quote_current 重算：
      1x2 : p_model × odds − 1
      ah/ou : 统一 settlement（ah_settlement/ou_probability，quarter line
              拆半、push 全退）按执行 line 结算 → p_sel × water − p_other
    - edge_pp 与报价变化的关系（公式口径）：
      1x2 → 不跟报价：reference 是 analysis 时点 p_market 快照（与执行
            报价无关）→ 保留 Stage 5 值
      ah/ou → 跟 line/water：fair_p 与 market reference 都按线结算；
            执行报价变化时重算（fair_p 用统一 settlement，market ref 用
            决策时点水位隐含 no-vig，公式与 Stage 5 同源）
    """
    from stage5_value.ev import (ah_cover_probability, compute_ev,
                                 ou_over_probability, settle_ah, settle_ou)
    market_type = cand["market_type"]
    selection = cand["selection"]
    if quote_current is None:
        # 报价已消失 → evaluate 报 quote_gone；EV 无意义，沿用占位值
        return cand["ev"], cand.get("edge_pp"), "stage5", None

    original = cand.get("executable_quote") or {}
    matrix = ((ana or {}).get("model") or {}).get("score_matrix")
    p_model = cand.get("p_model")

    # 执行报价 == Stage 5 原 best（身份 + 价格一致）→ 无需重算
    picked_is_best = (
        bool(original)
        and ((original.get("company_id") and quote.get("company_id")
              and original["company_id"] == quote["company_id"])
             or (original.get("bookmaker") and quote.get("bookmaker")
                 and original["bookmaker"] == quote["bookmaker"])))
    if picked_is_best and _quote_price_equal(market_type, original, quote_current):
        return cand["ev"], cand.get("edge_pp"), "stage5", None

    # 报价已变（fallback 或漂移）→ 必须重算；数据不足 → fail-closed SKIP
    if p_model is None:
        return None, None, "recomputed", R_EV_RECOMPUTE
    p_model = float(p_model)

    if market_type == "1x2":
        ev = compute_ev("1x2", selection, p_model, None, None, None, quote_current)
        if ev is None:
            return None, None, "recomputed", R_EV_RECOMPUTE
        # 1x2 edge_pp 与执行报价无关（reference 为 analysis 时点快照）→ 保留
        return ev, cand.get("edge_pp"), "recomputed", None

    # ── AH / OU：EV 重算 ───────────────────────────────────
    ev = compute_ev(market_type, selection, p_model, cand.get("p_push"),
                    cand.get("line"), matrix, quote_current)
    if ev is None:
        return None, None, "recomputed", R_EV_RECOMPUTE

    # ── AH / OU：edge_pp 重算（报价变化 → line/water 相关指标） ──
    line = float(quote_current["line"])
    if matrix is not None:
        st = settle_ah(matrix, line) if market_type == "ah" \
            else settle_ou(matrix, line)
        if market_type == "ah":
            p_sel = st["p_win"] if selection == "home_cover" else st["p_lose"]
            p_other = st["p_lose"] if selection == "home_cover" else st["p_win"]
        else:
            p_sel = st["p_over"] if selection == "over" else st["p_under"]
            p_other = st["p_under"] if selection == "over" else st["p_over"]
    elif cand.get("p_push") is not None and cand.get("line") is not None \
            and abs(line - float(cand["line"])) <= 1e-9:
        # 同线且无线矩阵：用保存的 p_model/p_push 推导
        p_other = 1.0 - p_model - float(cand["p_push"])
        p_sel = p_model
    else:
        return ev, None, "recomputed", None   # 无线矩阵且线已变：edge 无法重算
    fair = p_sel / (p_sel + p_other) if (p_sel + p_other) > 0 else None
    ref = (ah_cover_probability(index.rows_for(market_type, cand["match_id"]),
                                line) if market_type == "ah"
           else ou_over_probability(index.rows_for(market_type, cand["match_id"]),
                                    line))
    if selection in ("away_cover", "under") and ref is not None:
        ref = 1.0 - ref
    edge_pp = round((fair - ref) * 100, 2) \
        if (fair is not None and ref is not None) else None
    return ev, edge_pp, "recomputed", None


_SEL_DIR = {"home": "home", "draw": "draw", "away": "away",
            "home_cover": "home", "away_cover": "away",
            "over": None, "under": None}


def _cold_value_diag(cand: dict, ana: Optional[dict], quote: dict) -> dict:
    """冷门/背离执行诊断（2026-08-16 第三阶段，问题2 修复）：

    用户报告"模型明显偏主胜却执行客胜"（拉齐奥 vs 曼托瓦等）——EV 数学
    （p×odds−1）无误，本质是：模型与市场在尾部概率上的分歧被高赔率放大，
    执行方向与模型最高置信方向背离。本诊断把该语义显式化：

      - model_top_direction：模型 1x2 最高概率方向（p_1x2 argmax）
      - direction_divergence：执行方向 ≠ 模型最高方向（1x2/让球可比）
      - breakeven_prob：盈亏平衡概率 1/price（EV=0 的临界 p）
      - prob_margin_pp：p_model − breakeven（模型误差超过该值即亏——
        EV 敏感性透明化，冷门候选的 margin 常只有几个 pp）
      - long_shot：1x2 欧赔 ≥ LONG_SHOT_PRICE（隐含 ≤25%）

    纯诊断字段，不参与任何 gate 判定（Stage 5/7/8 风控阈值不变）。
    """
    p1x2 = ((ana or {}).get("model") or {}).get("p_1x2")
    mt = cand.get("market_type")
    sel = str(cand.get("selection") or "")
    price = quote.get("odds") or quote.get("water")
    diag = {"model_top_direction": None, "model_top_prob": None,
            "direction_divergence": False, "long_shot": False,
            "breakeven_prob": None, "prob_margin_pp": None}
    if not p1x2 or price is None:
        return diag
    price = float(price)
    k_top = max(range(3), key=lambda i: p1x2[i])
    diag["model_top_direction"] = ["home", "draw", "away"][k_top]
    diag["model_top_prob"] = p1x2[k_top]
    direction = _SEL_DIR.get(sel)
    if mt == "1x2" and direction:
        diag["direction_divergence"] = direction != diag["model_top_direction"]
    elif mt == "ah" and direction:
        diag["direction_divergence"] = (direction == "home") != (k_top == 0)
    # 盈亏平衡：1x2 用欧赔；让球/大小球 water 换算欧赔口径（1+water）
    decimal = price if mt == "1x2" else 1.0 + price
    if decimal > 1.0:
        diag["breakeven_prob"] = round(1.0 / decimal, 4)
        p_sel = cand.get("p_model")
        if p_sel is not None:
            diag["prob_margin_pp"] = round(
                (float(p_sel) - diag["breakeven_prob"]) * 100, 2)
    from project_config import LONG_SHOT_PRICE
    if mt == "1x2" and price >= LONG_SHOT_PRICE:
        diag["long_shot"] = True
    return diag


def _record(pending: list[dict], cand: dict, decision: str, reasons: list[str],
            quote: dict, ctx: CandidateContext, stats: dict,
            reason_counter: dict, ev_source: str = "stage5",
            ana: Optional[dict] = None) -> None:
    """构造决策记录进 pending + 累计统计（precheck-SKIP 与 survivor 共用）。"""
    # 情报状态标记（不阻塞决策，供渲染提示与策略验证）：
    # research_gap = 情报缺失（未搜索 / 搜索失败 / 无可用情报）——
    # INSUFFICIENT-with-facts（搜到了事实但覆盖不足）不标 gap，
    # 渲染显示"情报有限（覆盖不足）"而非"缺失"（2026-08-16 修正）；
    # key_risks = 伤情/阵容风险明细（附 confirmed：对应 coverage 维度
    # 是否有证据——无证据的风险为 agent 声称，渲染弱化显示"未证实"）
    research_gap = (ctx.research is None
                    or not ctx.research.get("has_intel", True))
    research_cov = (ctx.research or {}).get("coverage") or {}
    # 关键风险（2026-08-16 修复）：仅明确负面（伤缺/停赛/缺席，共享判定
    # project_config.is_key_risk）且有证据；详细情报/轮换可能 ≠ 关键风险
    from project_config import is_key_risk
    _RISK_DIM = {"injury": "injuries", "suspension": "suspensions",
                 "lineup": "lineup"}
    key_risks = [
        {"type": r.get("type", "risk"),
         "detail": r.get("detail", ""),
         "confirmed": research_cov.get(_RISK_DIM.get(r.get("type", "")))
         in ("FOUND_RELIABLE", "FOUND_LOW_CONFIDENCE", "CONFLICTING")}
        for r in (ctx.research or {}).get("risks", [])
        if is_key_risk(r.get("type"), r.get("detail")) and r.get("detail")
    ]
    pending.append({
        "match_id": str(cand["match_id"]),
        "run_id": _CURRENT_RUN_ID,   # 2026-08-17 lineage
        "league_name": cand.get("league_name"),
        "home_team": cand.get("home_team"),
        "away_team": cand.get("away_team"),
        "kickoff": cand.get("kickoff"),
        "market_type": cand["market_type"],
        "selection": cand["selection"],
        "line": cand.get("line"),
        "decision": decision,
        "reasons": reasons,
        # EV/edge 审计（2026-08-16）：ev 为最终使用的值（决策时点重算或
        # Stage 5 原值，见 ev_source）；stage5_* 保留候选来源，可追溯
        # "为什么 Stage 5 是 candidate、Stage 7 为什么执行/跳过"
        "ev": ctx.ev,
        "edge_pp": ctx.edge_pp,
        "ev_source": ev_source,
        "stage5_ev": cand["ev"],
        "stage5_edge_pp": cand.get("edge_pp"),
        "stage5_quote": cand.get("executable_quote"),
        "p_model": cand.get("p_model"),
        "quote_snapshot": quote,
        # 2026-08-17 P0：报价质量与背离连续 penalty 持久化——
        # conflict resolver 与审计需要（修复 F8：ledger 可追溯报价质量）
        "quote_quality": ctx.quote_quality,
        "conflict_penalty": getattr(ctx, "conflict_penalty", 0.0),
        "competition_validation_status": getattr(ctx, "competition_validation_status", None),
        "competition_validation_n": getattr(ctx, "competition_validation_n", 0),
        "competition_penalty": getattr(ctx, "competition_penalty", 0.0),
        "research_gap": research_gap,
        "research_status": ctx.research_status,
        "key_risks": key_risks,
        # 冷门/背离执行诊断（2026-08-16 第三阶段）：模型最高方向 vs 执行
        # 方向、盈亏平衡概率与裕度——解释"模型偏主胜为何执行客胜"
        **(_cold_value_diag(cand, ana, quote)),
        # 2026-08-17 P0：最终执行状态（阶段 4 冲突解析后填）——
        # is_executable 是 Stage 8 唯一消费依据（fail-closed）
        "final_status": None,
        "is_executable": False,
        "execution_blockers": [],
    })
    stats[decision] += 1
    for r in reasons:
        reason_counter[r] = reason_counter.get(r, 0) + 1




def _research_status_for(match_id: str, research_rec: Optional[dict],
                         tasks_matches: set, cfg: dict,
                         now, tasks_known: bool = True) -> str:
    """推导比赛的 research 状态（兼容旧产物：无 status 字段 → 按 has_intel）。

    NOT_REQUIRED：不在 predecision whitelist（无需调查）
    PENDING     ：whitelist 内但尚无 research 结果
    COMPLETE    ：已回填且有可用情报
    INSUFFICIENT：已回填但无可用情报（空/来源不可识别）
    FAILED      ：回填校验失败（搜索失败 ≠ 球队负面）
    STALE       ：情报超过 research_max_age_hours（需刷新）
    """
    if research_rec is None:
        if not tasks_known:
            return "PENDING"  # 无 whitelist 信息 → 保守视为待调查
        return "PENDING" if match_id in tasks_matches else "NOT_REQUIRED"
    status = research_rec.get("status") or (
        "COMPLETE" if research_rec.get("has_intel", True) else "INSUFFICIENT")
    if status == "COMPLETE":
        max_age_s = float(cfg.get("research_max_age_hours", 24)) * 3600
        searched = research_rec.get("searched_at")
        if searched:
            try:
                ts = datetime.fromisoformat(searched)
                if ts.tzinfo is not None:
                    # 统一为站点时区口径（Asia/Shanghai = UTC+8，无 DST）
                    ts = ts.astimezone(timezone(timedelta(hours=8))).replace(tzinfo=None)
                if (now - ts).total_seconds() > max_age_s:
                    return "STALE"
            except (ValueError, TypeError):
                pass  # 无法解析的时间戳不判过期（保守）
    return status


def _team_games(ana: Optional[dict]) -> dict:
    """从 analysis 记录取主客队历史场次（context teams n_games）。"""
    if not ana:
        return {}
    ctx = ana.get("context") or {}
    teams = ctx.get("teams") or {}
    return {
        "home": (teams.get("home") or {}).get("n_games", 0),
        "away": (teams.get("away") or {}).get("n_games", 0),
    }


def _load_competition_routes(cfg: dict) -> dict[str, str]:
    """training.db 的 competition_id → route（'leagues'/'cups'），杯赛判定用。"""
    tr = cfg.get("training_db_path")
    if not tr or not Path(tr).exists():
        return {}
    conn = sqlite3.connect(str(tr))
    try:
        rows = conn.execute(
            "SELECT DISTINCT competition_id, route FROM matches_train").fetchall()
        return {str(r[0]): r[1] for r in rows}
    finally:
        conn.close()


def _comp_is_cup(ana: Optional[dict], comp_routes: dict[str, str]) -> Optional[bool]:
    """该场所在赛事的 route 是否为杯赛；route 未知返回 None（rules 关键词 fallback）。"""
    if not ana or not comp_routes:
        return None
    route = comp_routes.get(str(ana.get("sclass_id") or ""))
    if route is None:
        return None
    return route == "cups"


# ═══════════════════════════════════════════════════════════
# 阶段 4：conflict resolution / arbitrage / exposure（2026-08-17 P0）
# ═══════════════════════════════════════════════════════════
# 核心语义：单 contract EV>0 ≠ 最终可执行。CANDIDATE 必须经过
#   Contract Evaluation → Conflict Resolution → Match Exposure
# 之后才可能成为 EXECUTABLE。
# 状态（final_status）：EXECUTABLE / CANDIDATE / WAIT / SKIP /
#   REJECTED_CONFLICT / ARBITRAGE_DIAGNOSTIC
# Stage 8 唯一消费依据：is_executable == True（fail-closed）。
# ═══════════════════════════════════════════════════════════

FINAL_EXECUTABLE = "EXECUTABLE"
FINAL_REJECTED_CONFLICT = "REJECTED_CONFLICT"
FINAL_ARBITRAGE_DIAGNOSTIC = "ARBITRAGE_DIAGNOSTIC"

# 互斥 selection 对（同 match/market_type/line）——冲突解析与套利检测单位
_EXCLUSIVE_PAIRS = {
    "1x2": [("home", "draw"), ("home", "away"), ("draw", "away")],
    "ah": [("home_cover", "away_cover")],
    "ou": [("over", "under")],
}


def _two_way_arbitrage(qa: dict, qb: dict, market_type: str) -> bool:
    """真套利数学检测（2026-08-17 P0）：基于可实际执行的 bookmaker 报价。

    - AH/OU（两方向完备覆盖全部结果，同 line 同 settlement）：
      1/(1+water_a) + 1/(1+water_b) < 1 → 真套利（跨书商同时可执行）。
    - 1x2：双向报价无法构成套利证明（缺 draw 方向）→ 恒 False——
      绝不把"模型认为两方向都 +EV"误称 arbitrage。
    - 不同 line / 缺失报价 → False（不做错误配对）。
    """
    if market_type == "1x2":
        return False
    wa, wb = (qa or {}).get("water"), (qb or {}).get("water")
    if not wa or not wb:
        return False
    try:
        pa = 1.0 / (1.0 + float(wa))
        pb = 1.0 / (1.0 + float(wb))
    except (TypeError, ValueError):
        return False
    return pa + pb < 1.0


def _safe_score_float(v, default: float = 0.0) -> float:
    """conflict resolver 的 fail-safe 数值转换（2026-08-17 P0 审查）：
    None/NaN/inf → default（不得让 NaN 污染排序/评分）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):  # NaN / ±inf
        return default
    return f


def _conflict_score(rec: dict, ana: Optional[dict], cfg: dict) -> float:
    """conflict resolver 的风险调整评分（同组互斥候选排序用，单一实现）。

    输入：uncertainty-adjusted EV（edge 越大调整后 EV 越低——模型-市场
    分歧即不确定性）、contract probability、price/market quality、
    stability（背离惩罚）、competition validation。
    返回分数；仅用于组内相对排序，非下注置信度。

    2026-08-17 架构重构：Quant Decision 纯量化——移除 research 与
    league 品牌 bonus（联网内容与主流联赛品牌不得影响决策排序）。
    """
    ev = _safe_score_float(rec.get("ev"))
    edge = abs(_safe_score_float(rec.get("edge_pp")))
    soft = float(cfg.get("edge_soft_start_pp", 10.0))
    # uncertainty-adjusted EV：背离越大（edge 越高）→ 调整后越低（连续）
    adj_ev = ev - max(0.0, edge - soft) / 100.0 * 0.5
    score = adj_ev * 100.0
    # contract probability（合同自身赢盘概率；无则不加分——fail-safe）
    p_sel = rec.get("p_model")
    if p_sel is not None:
        pv = _safe_score_float(p_sel)
        if pv > 0:
            score += min(3.0, max(0.0, (pv - 0.30)) * 5.0)
    # price / market quality（quote_quality 2026-08-17 起持久化在记录）
    qq = rec.get("quote_quality") or {}
    if qq.get("outlier") or qq.get("isolated"):
        score -= 10.0
    score += {1: 3.0, 2: 2.0, 3: 1.0}.get(qq.get("tier"), 0.0)
    # stability：背离模型最高方向 → 惩罚（连续，非离散跳过）
    if rec.get("direction_divergence"):
        score -= 5.0
    return round(score, 2)


def _resolve_contracts(pending: list[dict], cfg: dict,
                       analysis_index: dict) -> dict:
    """阶段 4：CANDIDATE → 冲突解析 + 套利 + exposure（就地更新记录）。

    返回诊断统计 {conflicts, arbitrage, rejected_conflict, unresolved,
    exposure_rejected, executable}。

    规则：
      1. 组（同 match+market_type+line）内单方向 → EXECUTABLE（待 exposure）
      2. 互斥多方向：
         a. 真套利（AH/OU 数学，跨书商同时可执行）→ 全部
            ARBITRAGE_DIAGNOSTIC（报告，不自动执行——当前无资金分配）
         b. 模型冲突 → resolver 选最高分；分差 < conflict_min_gap →
            全部 WAIT（CONFLICT_UNRESOLVED，不硬选）
         c. 其余 → 胜者 EXECUTABLE / 败者 REJECTED_CONFLICT
      3. match exposure：同场 EXECUTABLE ≤ max_contracts_per_match；
         同方向偏好（home/away）重复表达（如 Home ML + Home −0.5）→
         只保留最高分，其余 REJECTED_CONFLICT（CORRELATED_DUPLICATE）
    """
    from collections import defaultdict
    stats = {"conflicts": 0, "arbitrage": 0, "rejected_conflict": 0,
             "unresolved": 0, "exposure_rejected": 0, "executable": 0,
             "incomplete": 0}

    # 关键数据完整性 gate（fail-closed，2026-08-17 P0 审查）：
    # CANDIDATE 缺报价价格或缺报价质量（旧产物/异常）→ WAIT——
    # 绝不因数据缺失获得 EXECUTABLE（要求 9：缺 quote/validation → WAIT/SKIP）
    for r in pending:
        if r.get("decision") != "CANDIDATE":
            continue
        q = r.get("quote_snapshot") or {}
        has_price = bool(q.get("odds") or q.get("water"))
        if not has_price:
            r["final_status"] = DECISION_WAIT
            r["is_executable"] = False
            r["execution_blockers"] = ["MISSING_QUOTE_DATA"]
            stats["incomplete"] += 1
            continue
        if not r.get("quote_quality"):
            r["final_status"] = DECISION_WAIT
            r["is_executable"] = False
            r["execution_blockers"] = ["MISSING_QUOTE_QUALITY"]
            stats["incomplete"] += 1

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in pending:
        # 已被完整性 gate 标记（final_status 已设）的记录不进 resolver 组
        if r.get("decision") == "CANDIDATE" and r.get("final_status") is None:
            groups[(r["match_id"], r["market_type"], r.get("line"))].append(r)

    executable_pool: list[tuple[float, dict]] = []
    for (mid, mt, line), recs in groups.items():
        ana = analysis_index.get(str(mid))
        # 互斥对中双方皆 CANDIDATE → 冲突
        pairs = []
        for a, b in _EXCLUSIVE_PAIRS.get(mt, []):
            ra = next((r for r in recs if r.get("selection") == a), None)
            rb = next((r for r in recs if r.get("selection") == b), None)
            if ra is not None and rb is not None:
                pairs.append((ra, rb))
        if not pairs:
            # 无互斥冲突 → EXECUTABLE（待 exposure）
            for r in recs:
                r["final_status"] = FINAL_EXECUTABLE
                r["is_executable"] = True
                r["execution_blockers"] = []
                executable_pool.append((_conflict_score(r, ana, cfg), r))
            continue
        stats["conflicts"] += len(pairs)
        # 真套利检测（须同 line / 同 settlement / 可同时执行的报价）
        arb = any(_two_way_arbitrage(ra.get("quote_snapshot") or {},
                                     rb.get("quote_snapshot") or {}, mt)
                  for ra, rb in pairs)
        if arb:
            stats["arbitrage"] += 1
            for r in recs:
                r["final_status"] = FINAL_ARBITRAGE_DIAGNOSTIC
                r["is_executable"] = False
                r["execution_blockers"] = ["ARBITRAGE_NOT_EXECUTABLE"]
            continue
        # 模型冲突 → resolver
        scored = [(_conflict_score(r, ana, cfg), r) for r in recs]
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored[0][0] - scored[-1][0] < float(cfg.get("conflict_min_gap", 5.0)):
            # 无法可靠决定 → 全部 WAIT（绝不硬选）
            stats["unresolved"] += 1
            for r in recs:
                r["final_status"] = DECISION_WAIT
                r["is_executable"] = False
                r["execution_blockers"] = ["CONFLICT_UNRESOLVED"]
            continue
        best_score, best = scored[0]
        for s, r in scored:
            if r is best:
                r["final_status"] = FINAL_EXECUTABLE
                r["is_executable"] = True
                r["execution_blockers"] = []
                executable_pool.append((s, r))
            else:
                r["final_status"] = FINAL_REJECTED_CONFLICT
                r["is_executable"] = False
                r["execution_blockers"] = ["CONTRADICTORY_LOWER_RISK_ADJUSTED_EV"]
                stats["rejected_conflict"] += 1

    # ── match exposure guard ──
    def _lean(r: dict) -> str:
        sel = r.get("selection")
        if sel in ("home", "home_cover"):
            return "home"
        if sel in ("away", "away_cover"):
            return "away"
        return "neutral"

    by_match: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    for s, r in executable_pool:
        by_match[str(r["match_id"])].append((s, r))
    max_n = int(cfg.get("max_contracts_per_match", 1))
    for mid, pool in by_match.items():
        pool.sort(key=lambda x: x[0], reverse=True)
        kept: list[tuple[float, dict]] = []
        for s, r in pool:
            l = _lean(r)
            if l != "neutral" and any(_lean(k) == l for _, k in kept):
                # 相关合同重复表达同一观点（如 Home ML + Home −0.5）
                r["final_status"] = FINAL_REJECTED_CONFLICT
                r["is_executable"] = False
                r["execution_blockers"] = ["CORRELATED_DUPLICATE_EXPRESSION"]
                stats["exposure_rejected"] += 1
                continue
            kept.append((s, r))
        for s, r in kept[max_n:]:
            r["final_status"] = FINAL_REJECTED_CONFLICT
            r["is_executable"] = False
            r["execution_blockers"] = ["EXPOSURE_LIMIT_REACHED"]
            stats["exposure_rejected"] += 1

    # 非 CANDIDATE 记录补齐最终字段
    for r in pending:
        if r.get("final_status") is None:
            r["final_status"] = r.get("decision") or "SKIP"
            r["is_executable"] = False
            r["execution_blockers"] = []
    stats["executable"] = sum(1 for r in pending if r.get("is_executable"))
    return stats


def decide(cfg: dict, value_path: Optional[Path] = None,
           analysis_path: Optional[Path] = None,
           research_path: Optional[Path] = None,
           tasks_path: Optional[Path] = None,
           limit: Optional[int] = None,
           output_dir: Optional[Path] = None,
           now: Optional[datetime] = None,
           run_id: Optional[str] = None) -> dict:
    """执行决策流水线，返回输出路径与统计。now 可注入（测试确定性）。

    tasks_path（2026-08-16 C2）：research_tasks 必须来自同一 run——
    优先显式传入（master 经 manifest 解析）；缺省才回退 latest glob。
    """
    # 2026-08-17 lineage：run_id 记录（None = 手动/调试模式，下游 render
    # 校验会 fail-closed 要求一致）
    global _CURRENT_RUN_ID
    _CURRENT_RUN_ID = run_id
    # ── 输入加载 ──────────────────────────────────────────
    value_path = value_path or _latest(cfg, "value", "value.jsonl")
    if value_path is None:
        raise SystemExit("未找到 value 结果（请先运行阶段 5）")
    analysis_path = analysis_path or _latest(cfg, "analysis", "analysis.jsonl")
    research_path = research_path or _latest(cfg, "research", "research.jsonl")

    candidates = []
    with open(value_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    if limit:
        candidates = candidates[:limit]
    logger.info("候选: %d 条（%s）", len(candidates), value_path.name)

    analysis_index = _load_indexed(analysis_path) if analysis_path else {}
    research_index = _load_indexed(research_path) if research_path else {}
    comp_routes = _load_competition_routes(cfg)
    # predecision whitelist（research_tasks.jsonl）= 需要调查的比赛集合
    tasks_matches: set = set()
    tasks_path = tasks_path or _latest(cfg, "research", "research_tasks.jsonl")
    if tasks_path:
        with open(tasks_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks_matches.add(str(json.loads(line).get("match_id")))
    else:
        logger.warning("未找到 research_tasks.jsonl（whitelist）；"
                       "research 仅 annotation，不改变量化裁决（2026-08-17 架构重构）")
        tasks_matches = None  # 无 whitelist → 所有未调查比赛保守 PENDING
    research_now = now or _site_now(cfg)
    logger.info("上下文: analysis %d 场, research %d 场, 赛事 route %d 个",
                len(analysis_index), len(research_index), len(comp_routes))

    # ── 三段式流水线 ──────────────────────────────────────
    # 1. 静态 precheck（0 次 SQL）：必然 SKIP 的候选不触碰 quote DB
    # 2. 批量 quote 加载（每市场类型一次 SQL，O(1) 查询数）
    # 3. survivor 内存 pick + 全量 evaluate（动态规则）
    fb_path = cfg["football_db_path"]
    conn = sqlite3.connect(str(fb_path))
    conn.row_factory = sqlite3.Row
    ledger = Ledger(output_dir / "ledger.jsonl") if output_dir else \
        Ledger(cfg["output_root"] / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_decision" / "ledger.jsonl")
    stats = {"CANDIDATE": 0, "WAIT": 0, "SKIP": 0}
    reason_counter: dict[str, int] = {}
    research_missing = 0
    pending: list[dict] = []

    try:
        # ── 阶段 1：静态 precheck（无 DB 查询） ────────────
        t0 = time.perf_counter()
        precheck_skipped = 0
        survivors: list[tuple[dict, Optional[dict]]] = []  # (cand, ana)
        for cand in candidates:
            ana = analysis_index.get(str(cand["match_id"]))
            rstatus = _research_status_for(str(cand["match_id"]),
                                           research_index.get(str(cand["match_id"])),
                                           tasks_matches, cfg, research_now,
                                           tasks_known=tasks_matches is not None)
            ctx = _build_ctx(cand, ana, research_index, comp_routes,
                             cand.get("executable_quote") or {}, None, cfg, now,
                             research_status=rstatus)
            if ctx.research is None:
                research_missing += 1
            # data_error 预检需要全部候选报价（best + fallbacks），
            # 与原 evaluate 第 4 步优先级一致；无报价 → None（用 ctx 判定）
            all_quotes = [q for q in
                          ([cand.get("executable_quote")]
                           + list(cand.get("fallback_quotes") or [])) if q]
            static_skip = precheck(ctx, cfg, quotes=all_quotes or None)
            if static_skip is not None:
                decision, reasons = static_skip
                precheck_skipped += 1
                _record(pending, cand, decision, reasons,
                        cand.get("executable_quote") or {}, ctx, stats,
                        reason_counter, ana=ana)
                continue
            survivors.append((cand, ana))
        t1 = time.perf_counter()

        # ── 阶段 2：批量 quote 加载（O(1) SQL，内存索引） ──
        index = QuoteIndex(conn)
        index.load([c for c, _ in survivors])
        t2 = time.perf_counter()

        # ── 阶段 3：survivor 决策（内存 pick + 全量 evaluate） ──
        for cand, ana in survivors:
            quote, quote_current = index.pick(cand, cfg)
            # 决策时点 EV/edge 重算：最终 decision 针对"实际可执行报价"
            # （fallback 或漂移后的 quote_current），绝不沿用 Stage 5 best 报价的 EV
            ev_final, edge_final, ev_source, skip_reason = \
                _recompute_price(cand, ana, quote, quote_current, index, cfg)
            rstatus = _research_status_for(str(cand["match_id"]),
                                           research_index.get(str(cand["match_id"])),
                                           tasks_matches, cfg, research_now,
                                           tasks_known=tasks_matches is not None)
            ctx = _build_ctx(cand, ana, research_index, comp_routes,
                             quote, quote_current, cfg, now,
                             research_status=rstatus, ev=ev_final,
                             edge_pp=edge_final)
            if skip_reason is not None:
                # 执行报价无法重算 EV（fail-closed：绝不沿用 Stage 5 旧 EV）
                _record(pending, cand, DECISION_SKIP, [skip_reason], quote, ctx,
                        stats, reason_counter, ev_source=ev_source, ana=ana)
                continue
            decision, reasons = evaluate(ctx, cfg)
            _record(pending, cand, decision, reasons, quote, ctx, stats,
                    reason_counter, ev_source=ev_source, ana=ana)
        t3 = time.perf_counter()
    finally:
        conn.close()

    # ── 阶段 4：conflict resolution / arbitrage / exposure（2026-08-17 P0）──
    # 单 contract EV>0 ≠ 最终可执行：同场同 market family 的互斥方向必须
    # 冲突解析（选一），真套利仅报告不自动执行，match exposure 限制同场
    # 合同数。解析后统一写 ledger（组内记录必须同批落盘）。
    resolve_stats = _resolve_contracts(pending, cfg, analysis_index)
    if pending:
        ledger.append_many(pending)

    # ── 运行指标（性能可观测） ─────────────────────────────
    metrics = {
        "input_candidates": len(candidates),
        "precheck_skipped": precheck_skipped,
        "quote_recheck_candidates": len(survivors),
        "quote_queries": index.queries,
        "quote_rows_loaded": index.rows_loaded,
        "final_skip": stats["SKIP"],
        "final_wait": stats["WAIT"],
        "final_candidate": stats["CANDIDATE"],
        # 2026-08-17 P0：阶段 4 冲突解析 / 套利 / exposure 统计
        "executable_contracts": resolve_stats.get("executable", 0),
        "conflict_groups": resolve_stats.get("conflicts", 0),
        "arbitrage_diagnostic": resolve_stats.get("arbitrage", 0),
        "rejected_conflict": resolve_stats.get("rejected_conflict", 0),
        "conflict_unresolved": resolve_stats.get("unresolved", 0),
        "exposure_rejected": resolve_stats.get("exposure_rejected", 0),
        "decision_waiting_for_research": sum(
            v for k, v in reason_counter.items()
            if k in (R_RESEARCH_MISSING, R_RESEARCH_STALE)),
        "elapsed_precheck": round(t1 - t0, 4),
        "elapsed_quote_load": round(t2 - t1, 4),
        "elapsed_final_decision": round(t3 - t2, 4),
    }
    logger.info(
        "pipeline: input=%d precheck_skip=%d survivors=%d quote_sql=%d rows=%d "
        "(%s)",
        metrics["input_candidates"], metrics["precheck_skipped"],
        metrics["quote_recheck_candidates"], metrics["quote_queries"],
        metrics["quote_rows_loaded"],
        f"precheck {metrics['elapsed_precheck']}s / "
        f"quote_load {metrics['elapsed_quote_load']}s / "
        f"decision {metrics['elapsed_final_decision']}s")

    # ── 输出 ──────────────────────────────────────────────
    rows = ledger.load()
    out = ledger.path.parent
    out.mkdir(parents=True, exist_ok=True)  # 空候选时目录可能尚未创建
    jsonl_path = out / "decision.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 同场双向 CANDIDATE 诊断（2026-08-16 C，不阻断）：
    # 同 (match, market, line) 互斥 selection 同时 CANDIDATE——跨书商有效
    # 价差合法，允许保留；标记 diagnostic 供审计（arbitrage-like 提示）。
    contradict = _contradictory_candidates(rows)
    summary = {
        **stats,
        "total": len(rows),
        "candidate_ratio": round(stats["CANDIDATE"] / len(rows), 4) if rows else 0,
        "reasons": dict(sorted(reason_counter.items(), key=lambda x: -x[1])),
        "research_missing": research_missing,
        "ledger_verified": ledger.verify()[0],
        "metrics": metrics,
        # 双向 CANDIDATE（诊断）
        "contradictory_candidate_pairs": contradict["count"],
        "arbitrage_like_pairs": contradict["arbitrage_like"],
        "contradictory_pairs": contradict["details"][:50],
        "value_source": str(value_path),
        "research_source": str(research_path) if research_path else None,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    summary_path = out / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("决策完成: CANDIDATE=%d WAIT=%d SKIP=%d（ledger 链校验 %s）",
                stats["CANDIDATE"], stats["WAIT"], stats["SKIP"],
                "通过" if summary["ledger_verified"] else "失败")
    return {"summary": summary, "jsonl": str(jsonl_path),
            "ledger": str(ledger.path), "summary_path": str(summary_path),
            "output_dir": str(out)}
