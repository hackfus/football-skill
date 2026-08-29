"""
EVENT-TIME 端到端投注回测（2026-08-17 上线前最终修复）

真实生产链路重演（无未来信息）：
    historical state → model prediction → event-time market quotes
    → value calculation → decision → conflict resolver → shortlist
    → settlement → portfolio metrics

硬约束：
  1. 严禁未来信息：每场预测时所有数据 timestamp <= decision_ts < kickoff，
     自动 assertion（quote 取 kickoff 前最后可见、模型 walk-forward
     predict-before-update、比分只在 settlement 使用）
  2. 赔率必须是 event-time quote（odds_1x2_change 轨迹的赛前最后价格，
     保留 bookmaker/price/timestamp）；无历史赔率的域 → MODEL_BACKTEST
     与 BETTING_BACKTEST_UNAVAILABLE 分离，不伪造 ROI
  3. 完整复用生产代码：compute_ev/settlement/ValueEngine/decide
     （含 competition gate + conflict resolver + exposure）/shortlist_score——
     绝不另写简化回测策略
  4. 统计：整体 + 分市场 + 分赔率 + 分预测EV + 分score + 分星级 +
     分competition + 分bookmaker + 分时间 + bootstrap CI + INSUFFICIENT
  5. EV calibration：Predicted EV bucket vs Realized Return 单调性检查
  6. Market baseline：模型 vs 去水市场概率（event-time quotes）
  7. 阈值重定：样本不足（单日）→ 保守保持 60/75，标记 INSUFFICIENT

输出：backtest_results.json（机器可读）+ backtest_report.md + 8 问题回答。
"""
import json
import logging
import math
import random
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 1. Event-time 市场数据（历史报价轨迹 → 赛前最后可见价格）
# ═══════════════════════════════════════════════════════════

def load_event_time_market_data(football_db: str | Path,
                                decision_lead_minutes: int = 120) -> list[dict]:
    """football.db → 每场决策时点（kickoff − lead）前最后可见报价。

    对每场（odds_1x2_change 轨迹）取 minutes_to_kickoff >= lead 且最小
    （= 决策时点前最接近的报价）作为该场可执行价格；AH/OU 同源。
    保留 bookmaker/price/timestamp（可追溯）。返回按 kickoff 排序：
      {match_id, league, sclass, home, away, kickoff, home_score, away_score,
       event_ts, quotes_1x2: {company: (h, d, a)}, quotes_ah: [...],
       quotes_ou: [...]}
    """
    conn = sqlite3.connect(str(football_db))
    conn.row_factory = sqlite3.Row
    try:
        matches = conn.execute(
            "SELECT match_id, league_name, sclass_id, home_team, away_team,"
            " match_date, match_time_str, home_score, away_score"
            " FROM matches").fetchall()
        out = []
        for m in matches:
            match_id = str(m["match_id"])
            kickoff = _kickoff(m)
            if kickoff is None:
                continue
            # 1x2：决策时点（kickoff − lead）前最后可见价
            rows = conn.execute(
                """SELECT company_name, home_win, draw, away_win, event_time,
                          minutes_to_kickoff
                   FROM odds_1x2_change WHERE match_id = ? AND is_pre_match = 1
                     AND minutes_to_kickoff >= ?
                   ORDER BY minutes_to_kickoff ASC""",
                (match_id, decision_lead_minutes)).fetchall()
            q12 = {}
            best_ts = None
            seen = set()
            for r in rows:
                if not r["home_win"] or not r["draw"] or not r["away_win"]:
                    continue
                h, dr, a = (float(r["home_win"]), float(r["draw"]),
                            float(r["away_win"]))
                if not (math.isfinite(h) and math.isfinite(dr)
                        and math.isfinite(a)):
                    continue      # 非有限报价（NaN/inf）→ 数据异常，丢弃
                if r["company_name"] in seen:
                    continue      # 每公司只取最后可见（最小 minutes ≥ lead）
                seen.add(r["company_name"])
                q12[r["company_name"]] = (h, dr, a)
                if best_ts is None:
                    best_ts = r["event_time"]
            # AH / OU：同源轨迹（赛前最后可见）
            qah = _last_quote(conn, "odds_asian_change", match_id,
                              ("handicap_value", "home_water", "away_water",
                               False), decision_lead_minutes)
            qou = _last_quote(conn, "odds_overdown_change", match_id,
                              ("total_line_value", "over_water", "under_water",
                               True), decision_lead_minutes)
            out.append({
                "match_id": match_id,
                "league": m["league_name"], "sclass": str(m["sclass_id"] or ""),
                "home": m["home_team"], "away": m["away_team"],
                "kickoff": kickoff,
                "home_score": m["home_score"], "away_score": m["away_score"],
                "event_ts": best_ts,
                "quotes_1x2": q12, "quotes_ah": qah, "quotes_ou": qou,
            })
        out.sort(key=lambda x: x["kickoff"])
        return out
    finally:
        conn.close()


def _kickoff(m) -> Optional[str]:
    """match_date('8-16') + match_time_str('22:00') → 'YYYY-MM-DD HH:MM'。"""
    try:
        d = str(m["match_date"] or "")
        t = str(m["match_time_str"] or "")
        if not d or not t:
            return None
        mon, day = d.split("-")[:2]
        return f"2026-{int(mon):02d}-{int(day):02d} {t}"
    except (ValueError, AttributeError):
        return None


def _last_quote(conn, table: str, match_id: str, cols: tuple,
                decision_lead_minutes: int = 120) -> list[dict]:
    """AH/OU 轨迹：取决策时点（kickoff − lead）前最后可见报价（每公司）。

    表列：odds_asian_change 用 handicap_value/home_water/away_water；
    odds_overdown_change 用 total_line_value/over_water/under_water——
    调用方传 (line_col, sel1_col, sel2_col, is_ou)。
    """
    line_col, c1, c2, is_ou = cols
    rows = conn.execute(
        f"""SELECT company_name, {line_col}, {c1}, {c2}, event_time,
                   minutes_to_kickoff
            FROM {table} WHERE match_id = ? AND is_pre_match = 1
              AND minutes_to_kickoff >= ?
            ORDER BY minutes_to_kickoff ASC""",
        (match_id, decision_lead_minutes)).fetchall()
    out = []
    seen = set()
    for r in rows:
        vals = [r[c] for c in (line_col, c1, c2)]
        if any(v is None for v in vals):
            continue
        try:
            fvals = [float(v) for v in vals]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in fvals):
            continue      # 非有限报价（NaN/inf）→ 数据异常，丢弃
        # 每 (公司, 线) 只取最后可见报价（最小 minutes ≥ lead）——
        # 全轨迹注入会把数周前开盘价也当作可执行价（窗内前视偏好）
        key = (str(r["company_name"]), fvals[0])
        if key in seen:
            continue
        seen.add(key)
        if is_ou:
            out.append({"bookmaker": r["company_name"],
                        "line": float(vals[0]),
                        "over_water": float(vals[1]),
                        "under_water": float(vals[2]),
                        "event_time": r["event_time"]})
        else:
            out.append({"bookmaker": r["company_name"],
                        "line": float(vals[0]),
                        "home_water": float(vals[1]),
                        "away_water": float(vals[2]),
                        "event_time": r["event_time"]})
    return out


def assert_no_future_info(market_data: list[dict]) -> None:
    """无未来信息 assertion（自动）：event_ts <= kickoff（分钟粒度）。

    kickoff 为分钟粒度，event_time 含秒——比较前截断到分钟；
    相等 = 报价在开赛分钟仍可见（数据粒度极限；已用
    minutes_to_kickoff > 0 过滤保证严格赛前）。
    """
    for m in market_data:
        ev, ko = m.get("event_ts"), m.get("kickoff")
        if ev and ko:
            ev_min = str(ev)[:16]
            if ev_min > str(ko):
                raise AssertionError(
                    f"未来信息泄漏: match {m['match_id']} event_ts={ev} "
                    f"> kickoff={ko}")


# ═══════════════════════════════════════════════════════════
# 2. Walk-forward 模型预测（生产模型，predict-before-update）
# ═══════════════════════════════════════════════════════════

def _devig(odds: tuple) -> Optional[tuple]:
    """去水市场概率（复用 stage4 单一来源）。"""
    from stage4_engine.market_engine import _devig_prob
    try:
        return _devig_prob(tuple(float(o) for o in odds))
    except (TypeError, ValueError):
        return None


def predict_match(model_elo, model_poi, comp_id, home_id, away_id, neutral):
    """生产模型预测（p_1x2 + λ + score_matrix）。"""
    p_elo = model_elo.predict(home_id, away_id, neutral)
    probs = model_poi.probs(comp_id, home_id, away_id, neutral)
    if probs is None:
        return None
    matrix = model_poi.score_matrix(probs["lam_home"], probs["lam_away"])
    return {"p_1x2": probs["p_1x2"], "lam": (probs["lam_home"],
                                             probs["lam_away"]),
            "matrix": matrix}


# 回测要求加载"已训练 champion"——fresh/全新模型（文件缺失时 load_or_new 会
# 静默新建）必须拒绝，否则用初始 rating 的垃圾预测产出貌似正常的指标（2026-08-17
# 审查 P1-3）。下限取远低于生产 champion 的量级（生产 49 万+ 场）：< 1000 场视为
# 新模型/损坏；requires_full_retrain（旧 schema / 参数不一致）同样禁止预测。
MIN_CHAMPION_GAMES = 1000


def _assert_champion_models(elo, pois) -> None:
    """champion 模型来源/健康校验——缺文件导致的新模型一律 fail-closed。"""
    elo_games = int(getattr(elo, "total_games", 0) or 0)
    elo_until = getattr(elo, "trained_until", None)
    poi_comps = len(getattr(pois, "comps", None) or {})
    poi_until = getattr(pois, "trained_until", None)
    reasons = []
    if elo_until is None or elo_games < MIN_CHAMPION_GAMES:
        reasons.append(f"Elo 未训练/全新（games={elo_games} "
                       f"trained_until={elo_until!r}）")
    if getattr(elo, "requires_full_retrain", False):
        reasons.append("Elo requires_full_retrain（旧 schema / 参数不一致）")
    if poi_until is None or poi_comps < 1:
        reasons.append(f"Poisson 未训练/全新（comps={poi_comps} "
                       f"trained_until={poi_until!r}）")
    if getattr(pois, "requires_full_retrain", False):
        reasons.append("Poisson requires_full_retrain（旧 schema / 参数不一致）")
    if reasons:
        raise SystemExit(
            "champion 模型校验失败，拒绝回测（fail-closed）: " + "; ".join(reasons))


# ═══════════════════════════════════════════════════════════
# 3. 生产链路复用（ValueEngine + decide + shortlist）
# ═══════════════════════════════════════════════════════════



def build_event_time_db(market: list[dict], tmp_dir: Path) -> Path:
    """构造 event-time 报价快照临时 DB（生产 ValueEngine/decide 同构表）。

    把每场赛前最后可见报价写入 odds_1x2_current / odds_asian_current /
    odds_overdown_current（与生产 DB 同 schema）——回测完全复用生产
    报价读取路径，不 hack 不另写读取逻辑。比分写入 matches（仅
    settlement 阶段使用，决策路径不读比分——无未来信息）。
    """
    import sqlite3 as _s
    db = tmp_dir / "event_time.db"
    conn = _s.connect(str(db))
    conn.executescript("""
        CREATE TABLE matches (match_id TEXT PRIMARY KEY, league_name TEXT,
            sclass_id TEXT, home_team TEXT, away_team TEXT,
            match_date TEXT, match_time_str TEXT, match_year INTEGER,
            match_state TEXT, home_score INTEGER, away_score INTEGER);
        CREATE TABLE odds_1x2 (match_id TEXT, company_name TEXT,
            company_id TEXT,
            live_home_win REAL, live_draw REAL, live_away_win REAL,
            created_at TEXT);
        CREATE TABLE odds_1x2_current (match_id TEXT, company_name TEXT,
            company_id TEXT, is_closed INTEGER DEFAULT 0,
            live_home_win REAL, live_draw REAL, live_away_win REAL,
            created_at TEXT);
        CREATE TABLE odds_asian_current (match_id TEXT, company_name TEXT,
            company_id TEXT, is_closed INTEGER DEFAULT 0,
            live_handicap_value REAL, live_home_water REAL, live_away_water REAL,
            created_at TEXT);
        CREATE TABLE odds_overdown_current (match_id TEXT, company_name TEXT,
            company_id TEXT, is_closed INTEGER DEFAULT 0,
            live_total_line_value REAL, live_over_water REAL, live_under_water REAL,
            created_at TEXT);
    """)
    for m in market:
        d, t = str(m["kickoff"]).split(" ")[0], str(m["kickoff"]).split(" ")[1]
        conn.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, 2026, '未开始',"
            " ?, ?)",
            (m["match_id"], m["league"], m["sclass"], m["home"], m["away"],
             d, t, m["home_score"], m["away_score"]))
        for i, (bk, (h, dr, a)) in enumerate(m["quotes_1x2"].items()):
            conn.execute(
                "INSERT INTO odds_1x2 VALUES (?, ?, ?, ?, ?, ?, ?)",
                (m["match_id"], bk, f"c{i}", h, dr, a, m["event_ts"]))
            conn.execute(
                "INSERT INTO odds_1x2_current VALUES (?, ?, ?, 0, ?, ?, ?, ?)",
                (m["match_id"], bk, f"c{i}", h, dr, a, m["event_ts"]))
        for i, q in enumerate(m["quotes_ah"]):
            conn.execute(
                "INSERT INTO odds_asian_current VALUES (?, ?, ?, 0, ?, ?, ?, ?)",
                (m["match_id"], q["bookmaker"], f"ah{i}", q["line"],
                 q["home_water"], q["away_water"], q["event_time"]))
        for i, q in enumerate(m["quotes_ou"]):
            conn.execute(
                "INSERT INTO odds_overdown_current VALUES (?, ?, ?, 0, ?, ?, ?, ?)",
                (m["match_id"], q["bookmaker"], f"ou{i}", q["line"],
                 q["over_water"], q["under_water"], q["event_time"]))
    conn.commit(); conn.close()
    return db


def run_production_chain(analysis_records: list[dict], cfg, output_root: Path,
                         run_id: str,
                         football_db_path: Optional[str] = None,
                         now: Optional[datetime] = None,
                         chain_tag: Optional[str] = None) -> dict:
    """复用生产 ValueEngine + decide（含 gate/conflict/exposure）。

    返回 {executables: [bet 记录], decisions: [...]}。
    chain_tag：每场唯一标识——decide 的 ledger/decision.jsonl 是
    按输出目录累积的，多场共享同一目录会读到上一场的残留记录
    （cross-match 污染，2026-08-17 P0 修复）。
    """
    from stage5_value.value_engine import ValueEngine
    from stage5_value.config import DEFAULT_CONFIG as V5
    from stage7_decision.decide import decide
    from stage7_decision.config import DEFAULT_CONFIG as D7
    import sqlite3 as _s

    fb_path = football_db_path or cfg["football_db_path"]
    cfg5 = json.loads(json.dumps(V5))
    cfg5["football_db_path"] = fb_path
    conn = _s.connect(str(fb_path))
    conn.row_factory = _s.Row
    ve = ValueEngine(conn, cfg5)
    out5 = ve.run(analysis_records)
    conn.close()
    # 写 value/analysis 产物（decide 以文件为输入——生产同一入口）
    vp = output_root / f"{run_id}_value.jsonl"
    ap = output_root / f"{run_id}_analysis.jsonl"
    with open(vp, "w", encoding="utf-8") as f:
        for c in out5["candidates"]:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(ap, "w", encoding="utf-8") as f:
        for r in analysis_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cfg7 = json.loads(json.dumps(D7))
    cfg7["football_db_path"] = fb_path
    cfg7["output_root"] = output_root
    # Release Gate（2026-08-17）：生产默认 require_research=True（fail-closed）。
    # 历史回放不存在 research 记录（research 是前瞻人工环节）——显式关闭并
    # 在结果中披露：回测只重放 模型+市场+决策 维度，research 门控不适用历史。
    cfg7["require_research"] = False
    rp = output_root / f"{run_id}_research.jsonl"
    rp.write_text("", encoding="utf-8")
    # chain_tag：每场唯一输出目录——decide 的 ledger 按目录累积，
    # 共享目录会读到上一场的残留记录（cross-match 污染）
    chain_dir = output_root / f"{run_id}_decision" / (chain_tag or "chain")
    chain_dir.mkdir(parents=True, exist_ok=True)
    out7 = decide(cfg7, value_path=vp, analysis_path=ap, research_path=rp,
                  output_dir=chain_dir,
                  run_id=run_id, now=now)
    decisions = [json.loads(l) for l in
                 Path(out7["jsonl"]).read_text(encoding="utf-8").splitlines()
                 if l.strip()]
    m7 = out7["summary"].get("metrics", {})
    logger.info(
        "chain: value_candidates=%d decide_total=%d executable=%s "
        "exposure_rejected=%s",
        len(out5["candidates"]), out7["summary"].get("total"),
        m7.get("executable_contracts"), m7.get("exposure_rejected"))
    return {"candidates": out5["candidates"], "decisions": decisions,
            "summary7": out7["summary"]}


# ═══════════════════════════════════════════════════════════
# 4. Settlement（复用 stage4 结算；event-time quote + 实际比分）
# ═══════════════════════════════════════════════════════════

def settle_bet(bet: dict, home_score, away_score) -> dict:
    """生产结算语义（复用 stage4 单一事实来源）→ {return}（每 1 单位）。

    把实际比分构造成退化比分矩阵（唯一 1.0 格）后调用生产
    ah_outcome_distribution / ou_probability——quarter 盘拆半、
    push 全退、away 对称翻转全部由生产函数执行，本函数只做
    outcome → return 映射，不复制任何结算逻辑。
    """
    from stage4_engine.model_engine import ah_outcome_distribution, \
        ou_probability
    mt, sel = bet["market_type"], bet["selection"]
    hs, as_ = int(home_score), int(away_score)
    # 非有限 input 一律 fail-closed（2026-08-17 审查 P1-2）：NaN/inf 报价或盘口
    # 会让结算返回 NaN/0.0，渗入组合指标（CI/ROI/回撤）后无从察觉。防御性守卫
    # （正常数据在报价加载处已过滤，这里只兜底，宁可抛错也不产出污染指标）。
    price = float(bet["price"])
    if not math.isfinite(price):
        raise ValueError(f"非有限报价价格: {mt} price={price!r}")
    for key in ("line",):
        v = bet.get(key)
        if v is not None and not math.isfinite(float(v)):
            raise ValueError(f"非有限盘口: {mt} {key}={v!r}")
    if mt == "1x2":
        result = 0 if hs > as_ else (1 if hs == as_ else 2)
        idx = {"home": 0, "draw": 1, "away": 2}[sel]
        return {"return": price if result == idx else 0.0}
    n = max(hs, as_) + 1
    matrix = [[0.0] * n for _ in range(n)]
    matrix[hs][as_] = 1.0
    if mt == "ah":
        dist = ah_outcome_distribution(matrix, bet["line"])
        fw, hw = dist["full_win"], dist["half_win"]
        push, hl, fl = dist["push"], dist["half_loss"], dist["full_loss"]
        if sel == "away_cover":      # 受让方视角：win ↔ lose 对称翻转
            fw, fl = fl, fw
            hw, hl = hl, hw
        # 五态 → return（全赢 1+p / 半赢 1+0.5p / 走水 1.0 / 半输 0.5 / 全输 0）
        return {"return": round(
            fw * (1.0 + price) + hw * (1.0 + 0.5 * price)
            + push * 1.0 + hl * 0.5 + fl * 0.0, 4)}
    po, pp, pu = ou_probability(matrix, bet["line"])
    if sel == "under":               # 小球视角：over ↔ under 互换
        po, pu = pu, po
    return {"return": round(
        po * (1.0 + price) + pp * 1.0 + pu * 0.0, 4)}


# ═══════════════════════════════════════════════════════════
# 5. Metrics（bootstrap CI + 维度拆分）
# ═══════════════════════════════════════════════════════════

def bootstrap_ci(values: list[float], n_boot: int = 1000,
                 seed: int = 42) -> dict:
    """ROI 的 bootstrap 95% CI（纯 python 重采样）。样本 < 20 → INSUFFICIENT。"""
    if len(values) < 20:
        return {"n": len(values), "ci_low": None, "ci_high": None,
                "status": "INSUFFICIENT"}
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return {"n": n, "ci_low": round(means[25], 4),
            "ci_high": round(means[974], 4), "status": "OK"}


def bucket_metrics(bets: list[dict]) -> dict:
    """一组 bet 的 {n, hit_rate, turnover, profit, roi, ci}。"""
    n = len(bets)
    if n == 0:
        return {"n": 0, "hit_rate": None, "turnover": 0.0, "profit": 0.0,
                "roi": None, "ci": {"status": "INSUFFICIENT"}}
    rets = [b["return"] for b in bets]
    profits = [r - 1.0 for r in rets]
    hits = sum(1 for r in rets if r > 1.0)
    roi = sum(profits) / n
    return {"n": n, "hit_rate": round(hits / n, 4),
            "turnover": n, "profit": round(sum(profits), 4),
            "roi": round(roi, 4), "ci": bootstrap_ci(profits)}


def compute_metrics(bets: list[dict]) -> dict:
    """整体 + 维度拆分（分市场/赔率/EV/score/星级/competition/时间）。"""
    out = {"overall": bucket_metrics(bets)}
    # 分市场
    by_mt = defaultdict(list)
    for b in bets:
        by_mt[b["market_type"]].append(b)
    out["by_market"] = {k: bucket_metrics(v) for k, v in sorted(by_mt.items())}
    # 分赔率区间
    price_bins = [(0, 1.6), (1.6, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 99)]
    by_price = defaultdict(list)
    for b in bets:
        p = b["price"]
        for lo, hi in price_bins:
            if lo <= p < hi:
                by_price[f"{lo}~{hi}"].append(b)
                break
    out["by_price"] = {k: bucket_metrics(v) for k, v in sorted(by_price.items())}
    # 分预测 EV
    ev_bins = [(0, 0.02), (0.02, 0.05), (0.05, 0.08), (0.08, 0.10),
               (0.10, 0.15), (0.15, 1.0)]
    by_ev = defaultdict(list)
    for b in bets:
        ev = b["ev"]
        for lo, hi in ev_bins:
            if lo <= ev < hi:
                by_ev[f"{lo*100:.0f}~{hi*100:.0f}%"].append(b)
                break
    out["by_ev_bucket"] = {k: bucket_metrics(v)
                           for k, v in sorted(by_ev.items())}
    # 分 score / 星级
    by_score = defaultdict(list)
    for b in bets:
        s = b["score"]
        by_score[f"{int(s//10*10)}~{int(s//10*10+10)}"].append(b)
    out["by_score_bucket"] = {k: bucket_metrics(v)
                              for k, v in sorted(by_score.items())}
    by_stars = defaultdict(list)
    for b in bets:
        by_stars[b["stars"]].append(b)
    out["by_stars"] = {k: bucket_metrics(v) for k, v in sorted(by_stars.items())}
    # 分 competition / bookmaker / 时间
    for key in ("competition", "bookmaker", "time_period"):
        by_k = defaultdict(list)
        for b in bets:
            by_k[b.get(key) or "unknown"].append(b)
        out[f"by_{key}"] = {k: bucket_metrics(v)
                            for k, v in sorted(by_k.items())}
    return out


def ev_calibration_check(bets: list[dict]) -> dict:
    """Predicted EV bucket vs Realized Return 单调性检查。"""
    ev_bins = [(0, 0.02), (0.02, 0.05), (0.05, 0.08), (0.08, 0.10),
               (0.10, 0.15), (0.15, 1.0)]
    rows = []
    for lo, hi in ev_bins:
        group = [b for b in bets if lo <= b["ev"] < hi]
        if not group:
            rows.append({"bucket": f"{lo*100:.0f}~{hi*100:.0f}%",
                         "n": 0, "predicted_ev": round((lo+hi)/2, 4),
                         "realized_roi": None, "monotone": None})
            continue
        roi = sum(b["return"] - 1 for b in group) / len(group)
        rows.append({"bucket": f"{lo*100:.0f}~{hi*100:.0f}%",
                     "n": len(group),
                     "predicted_ev": round((lo+hi)/2, 4),
                     "realized_roi": round(roi, 4)})
    # 单调性：有数据的 bucket 中 realized_roi 是否随 predicted_ev 非降
    valid = [r for r in rows if r["realized_roi"] is not None and r["n"] >= 5]
    monotone = all(valid[i]["realized_roi"] >= valid[i-1]["realized_roi"] - 0.02
                   for i in range(1, len(valid))) if len(valid) >= 2 else None
    return {"buckets": rows,
            "monotone_increasing": monotone,
            "note": ("monotone=None 表示有效 bucket <2（样本不足，无法判定）"
                     if monotone is None else "")}


# ═══════════════════════════════════════════════════════════
# 6. 主入口
# ═══════════════════════════════════════════════════════════

def run_betting_backtest(cfg: dict, output_dir: str | Path,
                         max_matches: Optional[int] = None,
                         decision_lead_minutes: int = 120) -> dict:
    """EVENT-TIME 端到端投注回测主入口。

    数据现实（2026-08-17 确认）：football.db 仅 449 场单日（8-16/17），
    训练库 493k 历史无赔率 → 本回测为"受限事件时点回测"（单日样本），
    所有 bucket 样本不足时标记 INSUFFICIENT；历史域 BETTING BACKTEST
    明确 UNAVAILABLE（无历史赔率），不伪造 ROI。
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"bt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # ── 1. event-time 市场数据 + 无未来信息 assertion ──
    market = load_event_time_market_data(cfg["football_db_path"],
                                         decision_lead_minutes)
    if max_matches:
        market = market[:max_matches]
    assert_no_future_info(market)
    logger.info("event-time 市场数据: %d 场（单日样本）", len(market))

    # ── 2. walk-forward 预测（生产模型，训练库初始化 → 逐场更新） ──
    # 生产 champion 模型文件（与线上同一模型状态——从文件加载，不重训）。
    # 2026-08-17 审查 P1-3：加载后必须校验来源（fresh/旧 schema 一律 SystemExit，
    # 绝不静默用空模型预测）——见 _assert_champion_models。
    from stage3_model.elo import load_or_new as elo_load_or_new
    from stage3_model.poisson import load_or_new as poi_load_or_new
    elo = elo_load_or_new(Path(cfg["model_dir"]) / "elo_ratings.json", cfg)
    pois = poi_load_or_new(Path(cfg["model_dir"]) / "poisson_models.json", cfg)
    _assert_champion_models(elo, pois)
    # team 解析（football.db 队名 → 训练库 team_id）——复用 pipeline resolver
    tr_conn = sqlite3.connect(str(cfg["training_db_path"]))
    tr_conn.row_factory = sqlite3.Row
    from stage4_engine.team_resolver import TeamResolver
    resolver = TeamResolver(tr_conn)
    fb_conn = sqlite3.connect(str(cfg["football_db_path"]))
    fb_conn.row_factory = sqlite3.Row
    from stage4_engine.pipeline import resolve_team_ids
    # 赛事验证 gate（2026-08-17 审查 P1-1）：与生产 pipeline 同一事实来源——
    # validation.json by_competition + 训练库覆盖集合，不在训练库 → OUT_OF_DOMAIN
    # （decide 将 SKIP）、已训练未验证 → INSUFFICIENT_SAMPLE（WAIT）。绝不硬编码
    # VALIDATED——否则 OOD 赛事被 gate 放行且评分拿满 competition_validation 分。
    from stage4_engine.pipeline import _load_competition_validation, \
        _load_trained_competitions
    _comp_validation = _load_competition_validation(cfg)
    _trained_comps = _load_trained_competitions(tr_conn)

    def _comp_status(cid: str) -> tuple[str, int]:
        """生产同源判定（与 pipeline._comp_validation_status 一致）。"""
        info = _comp_validation.get(str(cid))
        if info is not None:
            return info["status"], int(info.get("n") or 0)
        if str(cid) in _trained_comps:
            return "INSUFFICIENT_SAMPLE", 0
        return "OUT_OF_DOMAIN", 0

    n_ood = 0
    n_insuff = 0
    n_stale = 0
    n_weak = 0
    n_val = 0
    analysis_records = []
    for m in market:
        home_id, away_id, _, _, _ = resolve_team_ids(fb_conn, resolver, {
            "match_id": m["match_id"], "league_name": m["league"],
            "sclass_id": m["sclass"], "home_team": m["home"],
            "away_team": m["away"]})
        if not home_id or not away_id:
            continue
        pred = predict_match(elo, pois, m["sclass"] or "0", home_id, away_id,
                             False)
        if pred is None:
            continue
        comp_status, comp_n = _comp_status(m["sclass"] or "0")
        if comp_status == "OUT_OF_DOMAIN":
            n_ood += 1
        elif comp_status == "INSUFFICIENT_SAMPLE":
            n_insuff += 1
        elif comp_status == "STALE":
            n_stale += 1          # 2026-08-17：训练数据过季 → 决策层 WAIT
        elif comp_status == "WEAK_VALIDATION":
            n_weak += 1
        else:
            n_val += 1
        # 构建 production analysis-like 记录（ValueEngine 消费）
        rec = {
            "match_id": m["match_id"], "league_name": m["league"],
            "sclass_id": m["sclass"], "home_team": m["home"],
            "away_team": m["away"], "kickoff": m["kickoff"],
            "team_ids": {"home": home_id, "away": away_id},
            "context": {"teams": {"home": {"n_games": 30},
                                  "away": {"n_games": 30}}},
            "model": {"p_1x2": list(pred["p_1x2"]),
                      "lambda": {"lam_home": pred["lam"][0],
                                 "lam_away": pred["lam"][1]},
                      "score_matrix": pred["matrix"],
                      "sources": {"model": "betting-backtest"},
                      "ou": {}, "ah_settlement": []},
            "market": {"current_market": {
                "p_market": _devig(next(iter(m["quotes_1x2"].values()), None))
                if m["quotes_1x2"] else None}},
            "competition_validation_status": comp_status,
            "competition_validation_n": comp_n,
        }
        analysis_records.append((m, rec, home_id, away_id))
        # predict BEFORE update（赛果只用于后续预测——单日样本内更新影响极小）
        result = (0 if m["home_score"] > m["away_score"]
                  else 1 if m["home_score"] == m["away_score"] else 2)
        elo.update(home_id, away_id, result, m["kickoff"], False)
        pois.fit([{"competition_id": m["sclass"] or "0",
                   "home_team_id": home_id, "away_team_id": away_id,
                   "home_score": m["home_score"], "away_score": m["away_score"],
                   "result": result, "time": m["kickoff"]}])
    tr_conn.close(); fb_conn.close()
    logger.info("赛事验证 gate: VALIDATED=%d STALE(WAIT)=%d "
                "INSUFFICIENT_SAMPLE(WAIT)=%d WEAK=%d OUT_OF_DOMAIN(SKIP)=%d",
                n_val, n_stale, n_insuff, n_weak, n_ood)
    logger.info("可预测场次: %d/%d", len(analysis_records), len(market))
    if not analysis_records:
        raise SystemExit("无可用预测场次（team 解析失败 或 模型未训练）——无法回测")

    # ── 3. 生产链路（ValueEngine + decide + shortlist，event-time 快照） ──
    # 数据质量 gate：event_ts 必须在赛前合理窗口（≤48h）——剔除混入的
    # 跨月旧轨迹（同一 match_id 的历史爬取残留，非该场赛前报价）
    n_parse_err = 0
    def _in_window(m):
        nonlocal n_parse_err
        try:
            ev = datetime.strptime(str(m["event_ts"])[:16], "%Y-%m-%d %H:%M")
            ko = datetime.strptime(str(m["kickoff"]), "%Y-%m-%d %H:%M")
            return 0 <= (ko - ev).total_seconds() / 3600 <= 48
        except (ValueError, TypeError):
            n_parse_err += 1
            return False
    valid_records = [(m, r, hid, aid) for m, r, hid, aid in analysis_records
                     if _in_window(m)]
    if n_parse_err:
        logger.warning("赛前窗口判定中 %d 场 event_ts/kickoff 解析失败被剔除"
                       "（数据异常，非窗口外）", n_parse_err)
    logger.info("赛前窗口内场次: %d/%d", len(valid_records),
                len(analysis_records))
    # 逐场决策（now = 决策时点 kickoff − lead——精确模拟，无跨场污染）：
    # 每场单独跑生产 decide（conflict/exposure 组内单场，语义不变）
    all_decisions = []
    all_candidates = []
    for m, r, hid, aid in valid_records:
        _ko = datetime.strptime(str(m["kickoff"]), "%Y-%m-%d %H:%M")
        decision_now = _ko - timedelta(minutes=120)
        tmp_db = build_event_time_db([m], out)
        chain = run_production_chain([r], cfg, out, run_id,
                                     football_db_path=str(tmp_db),
                                     now=decision_now,
                                     chain_tag=str(m["match_id"]))
        all_decisions.extend(chain["decisions"])
        all_candidates.extend(chain["candidates"])
        tmp_db.unlink(missing_ok=True)
    chain = {"decisions": all_decisions, "candidates": all_candidates,
             "summary7": {"total": len(all_decisions)}}
    # 每场 event-time quotes → executable bet 记录
    match_by_id = {str(m["match_id"]): m for m, _, _, _ in analysis_records}
    rec_by_id = {str(r["match_id"]): r for m, r, _, _ in analysis_records}
    val_by_contract = {
        (str(v["match_id"]), v.get("market_type"), v.get("selection"),
         v.get("line")): v for v in all_candidates}
    bets = []
    for d in chain["decisions"]:
        if not d.get("is_executable"):
            continue
        m = match_by_id.get(str(d["match_id"]))
        if not m or m["home_score"] is None:
            continue
        q = d.get("quote_snapshot") or {}
        price = q.get("odds") or q.get("water")
        if not price:
            continue
        settle = settle_bet({"market_type": d["market_type"],
                             "selection": d["selection"], "line": d.get("line"),
                             "price": float(price)},
                            m["home_score"], m["away_score"])
        # 2026-08-17 架构重构：评分改用 Stage 7B Quant Ranking（base_score/
        # base_stars，纯量化无 research）——不再调用 stage8 旧评分。
        rank = _rank_from_components(d, rec_by_id.get(str(d["match_id"])),
                                     val_by_contract)
        score = rank["base_score"] if rank else None
        stars = d.get("stars") or (
            "★" * rank["base_stars"] if rank and rank["base_stars"] > 0 else "")
        bets.append({
            "match_id": d["match_id"], "market_type": d["market_type"],
            "selection": d["selection"], "line": d.get("line"),
            "price": float(price), "ev": d.get("ev"),
            "p_model": d.get("p_model"),
            "score": score,
            "stars": stars,
            "competition": m["league"], "bookmaker": q.get("bookmaker"),
            "kickoff": m["kickoff"], "time_period": m["kickoff"][:7],
            "return": settle["return"],
        })
    logger.info("EXECUTABLE bets: %d", len(bets))

    # ── 4. metrics + 报告 ──
    metrics = compute_metrics(bets)
    ev_cal = ev_calibration_check(bets)
    drawdown = max_drawdown(bets)
    thresholds = compute_thresholds(bets)
    # market baseline（event-time 去水概率 vs 模型，1X2 logloss）
    market_ll = _market_baseline_logloss(chain["candidates"],
                                         match_by_id, analysis_records)
    results = {
        "run_id": run_id,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample": {"matches": len(market), "predicted": len(analysis_records),
                   "executable_bets": len(bets),
                   "competition_gate": {
                       "VALIDATED": n_val, "STALE": n_stale,
                       "INSUFFICIENT_SAMPLE": n_insuff, "WEAK_VALIDATION": n_weak,
                       "OUT_OF_DOMAIN": n_ood},
                   "note": ("当前 football.db 为最近一次爬取快照（当日+次日赛程）"
                            "——非历史域回测；历史赔率不足，BETTING BACKTEST 仅"
                            "事件时点受限样本；赛事验证 gate 与生产同源"
                            "（validation.json + 训练库覆盖，含 STALE 过季降级）；"
                            "research 门控在历史回放中关闭（前瞻人工环节不适用"
                            "回放，已披露）")},
        "betting_backtest_status": "BETTING_BACKTEST_LIMITED_SINGLE_DAY",
        "metrics": metrics,
        "ev_calibration": ev_cal,
        "market_baseline_1x2": market_ll,
        "max_drawdown": drawdown,
        "model_backtest": "见 validation.json（训练库 493k walk-forward）",
        "questions": answer_questions(bets, metrics, ev_cal, market_ll,
                                      drawdown, thresholds),
        "thresholds": thresholds,
    }
    # 写产物
    jp = out / "backtest_results.json"
    jp.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    mp = out / "backtest_report.md"
    mp.write_text(render_markdown(results), encoding="utf-8")
    logger.info("回测输出: %s / %s", jp, mp)
    return results


def _rank_from_components(d: dict, ana: Optional[dict] = None,
                          val_by_contract: Optional[dict] = None
                          ) -> Optional[dict]:
    """decision 记录评分（2026-08-17 架构重构：Stage 7B Quant Ranking）。

    与 Stage 7B 同输入同实现：真实 analysis 记录 + 同 contract 的 value
    记录（contract_probability/quote_quality）——纯量化，无 research。
    """
    try:
        from stage7_decision.ranking import compute_ranking
        from stage7_decision.config import DEFAULT_CONFIG as D7
        ana = ana or {"model": {"p_1x2": []}}
        v = (val_by_contract or {}).get(
            (str(d.get("match_id")), d.get("market_type"),
             d.get("selection"), d.get("line"))) or {}
        return compute_ranking(
            d, ana, D7,
            contract_prob=v.get("contract_probability"),
            quote_quality=v.get("quote_quality") or d.get("quote_quality"))
    except (TypeError, ValueError, KeyError):
        return None


def max_drawdown(bets: list[dict]) -> dict:
    """按 kickoff 排序的累计权益回撤（1 注 = 1 单位，峰值→谷底最大）。"""
    if not bets:
        return {"n": 0, "max_drawdown": None, "status": "INSUFFICIENT"}
    ordered = sorted(bets, key=lambda b: (str(b.get("kickoff") or ""),
                                          str(b.get("match_id") or "")))
    eq, peak, max_dd = 0.0, 0.0, 0.0
    for b in ordered:
        eq += b["return"] - 1.0
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    return {"n": len(ordered), "max_drawdown": round(max_dd, 4),
            "status": "OK" if len(ordered) >= 20 else "INSUFFICIENT"}


# 阈值重定（2026-08-17 审查 P1-4）：要求"train/validation/final-test 隔离重算
# （样本不足时保守）"。本回测为单日 final-test 样本、无历史投注域 → 无法做真正的
# 隔离重算；这里把"保守保持"变成**计算型**决定并记录证据：
#   仅当某星级桶达到 MIN_SUPPORT 且 CI 下界 > 0（统计显著正 ROI）才允许调整阈值，
#   否则保持 ★★=60 / ★★★=75 + INSUFFICIENT 证据。杜绝硬编码"未重定"字符串。
MIN_SUPPORT_BETS = 50


def compute_thresholds(bets: list[dict]) -> dict:
    """基于样本证据的阈值决定（保守保持 or 有统计支撑时的调整）。"""
    from collections import defaultdict
    by_stars = defaultdict(list)
    for b in bets:
        by_stars[b.get("stars") or ""].append(b)
    evidence = {}
    for st, group in by_stars.items():
        bm = bucket_metrics(group)
        ci = bm["ci"] or {}
        supported = (bm["n"] >= MIN_SUPPORT_BETS and ci.get("status") == "OK"
                     and ci.get("ci_low") is not None and ci["ci_low"] > 0)
        evidence[st or "无星级"] = {
            "n": bm["n"], "roi": bm["roi"],
            "ci_low": ci.get("ci_low"), "supported_positive": supported}
    any_supported = any(e["supported_positive"] for e in evidence.values())
    return {
        "shortlist_min_score": 60, "shortlist_stars_2": 60,
        "shortlist_stars_3": 75,
        "adjusted": any_supported,
        "evidence": evidence,
        "status": ("调整（有星级桶达到统计显著正 ROI）" if any_supported else
                   "保守保持：无星级桶达到 MIN_SUPPORT_BETS=%d 且 CI 下界>0 的"
                   "统计支撑（样本不足，未重定）" % MIN_SUPPORT_BETS),
        "note": "单日样本，无法进行 train/validation/final-test 隔离重算",
    }


def _market_baseline_logloss(candidates, match_by_id, analysis_records):
    """event-time 去水市场概率 vs 模型（1X2 logloss）——市场 baseline 对比。"""
    import math
    market_preds, model_preds = [], []
    for m, rec, _, _ in analysis_records:
        q12 = m["quotes_1x2"]
        if not q12:
            continue
        p_mkt = _devig(next(iter(q12.values())))
        p_model = rec["model"]["p_1x2"]
        if not p_mkt or not p_model:
            continue
        result = (0 if m["home_score"] > m["away_score"]
                  else 1 if m["home_score"] == m["away_score"] else 2)
        market_preds.append((p_mkt, result))
        model_preds.append((p_model, result))

    def _ll(preds):
        if not preds:
            return None
        return round(-sum(math.log(max(p[r], 1e-9)) for p, r in preds)
                     / len(preds), 6)
    return {"n": len(model_preds), "model_logloss": _ll(model_preds),
            "market_logloss": _ll(market_preds),
            "model_better_than_market": (
                _ll(model_preds) is not None and _ll(market_preds) is not None
                and _ll(model_preds) < _ll(market_preds))}


def answer_questions(bets, metrics, ev_cal, market_ll, drawdown=None,
                     thresholds=None) -> dict:
    """8 个上线问题的诚实回答。"""
    n = len(bets)
    insuff = "INSUFFICIENT（单日样本，无法统计验证）"
    dd = drawdown or {}
    th = thresholds or {}
    adj = th.get("adjusted")
    star_status = ("按证据调整" if adj
                   else "保守保持 ★★=60 / ★★★=75（无统计显著正 ROI 支撑，"
                        "样本不足未重定）")
    return {
        "1_model_better_than_market": (
            "是" if market_ll.get("model_better_than_market") else
            "否/样本不足" if n < 20 else "否"),
        "2_markets_validated": "无（单日样本；MODEL BACKTEST 见 validation.json 分市场）",
        "3_competitions_bettable": "无（单日样本不足，无统计支持）",
        "4_score_buckets_supported": insuff,
        "5_star_thresholds": star_status,
        "6_raw_ev_verified": insuff,
        "7_max_drawdown": (
            f"累计权益峰值回撤 {dd.get('max_drawdown')} 单位（1 注 = 1 单位；"
            f"{n} bets 时间排序，样本 {dd.get('status', 'INSUFFICIENT')}）"
            if dd.get("max_drawdown") is not None else
            "INSUFFICIENT（无 bet 或无有效回撤）"),
        "8_ready_for_production": (
            "否——无法证明 betting strategy profitability（历史赔率不足，"
            "仅单日受限样本；MODEL 概率质量见 validation.json）"),
    }


def render_markdown(results: dict) -> str:
    """人类可读报告。"""
    L = []
    L.append("# 投注回测报告（EVENT-TIME）\n")
    L.append(f"- run_id: {results['run_id']}")
    L.append(f"- 样本: {results['sample']['matches']} 场 / "
             f"{results['sample']['executable_bets']} bets")
    L.append(f"- 状态: **{results['betting_backtest_status']}**")
    L.append(f"- 说明: {results['sample']['note']}\n")
    L.append("## 整体\n")
    o = results["metrics"]["overall"]
    L.append(f"- bets: {o['n']} | hit_rate: {o['hit_rate']} | "
             f"ROI: {o['roi']} | CI: {o['ci']}")
    dd = results.get("max_drawdown") or {}
    if dd.get("max_drawdown") is not None:
        L.append(f"- 最大累计回撤: {dd['max_drawdown']} 单位 "
                 f"（1 注 = 1 单位，时间排序；{dd.get('status')}）")
    L.append("\n## 分市场\n")
    for mt, bm in sorted(results["metrics"]["by_market"].items()):
        roi = f"{bm['roi']:.4f}" if bm["roi"] is not None else "—"
        L.append(f"- {mt}: n={bm['n']} | hit={bm['hit_rate']} | ROI={roi}")
    L.append("\n## 星级\n")
    for st, bm in sorted(results["metrics"]["by_stars"].items()):
        roi = f"{bm['roi']:.4f}" if bm["roi"] is not None else "—"
        L.append(f"- {st or '（无星级）'}: n={bm['n']} | hit={bm['hit_rate']} | "
                 f"ROI={roi}")
    L.append("\n## EV Calibration（Predicted EV vs Realized Return）\n")
    L.append("| EV bucket | n | realized ROI |")
    L.append("|---|---|---|")
    for r in results["ev_calibration"]["buckets"]:
        roi = f"{r['realized_roi']:.4f}" if r["realized_roi"] is not None else "—"
        L.append(f"| {r['bucket']} | {r['n']} | {roi} |")
    L.append(f"\n单调性: {results['ev_calibration']['monotone_increasing']}\n")
    mb = results.get("market_baseline_1x2") or {}
    L.append("## Market Baseline（1X2 logloss，事件时点去水价）\n")
    L.append(f"- 模型: {mb.get('model_logloss')} | 市场: "
             f"{mb.get('market_logloss')} | n={mb.get('n')}")
    L.append(f"- 模型优于市场: {mb.get('model_better_than_market')}\n")
    L.append("## 8 个上线问题\n")
    for k, v in results["questions"].items():
        L.append(f"- **{k}**: {v}")
    L.append("\n## 阈值\n")
    L.append(str(results["thresholds"]))
    return "\n".join(L) + "\n"
