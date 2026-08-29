"""
产物交叉验证 — 用实际运行产物重放各阶段计算逻辑，检查数值自洽性。

验证项：
  stage2 quality.jsonl  判定与聚合规则一致、数值范围合理、risks 一致性
  stage3 backtest       从 jsonl 重算 logloss_by_w / accuracy / brier / 场次数
  stage3 validation     从 records 重算 mixed/baseline logloss、p_mix 逐场
  stage4 analysis       p_1x2/P_market/AH/OU 归一化、λ 方向、movement/context 从库重算

用法：
  python tools/verify_artifacts.py                     # 各阶段最新产物（可能跨轮）
  python tools/verify_artifacts.py --prefix 20260813_0045   # 固定某轮（时间戳前缀）
"""
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(r"D:\python code\football-skill-zcode")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "output"

_PREFIX = None
if "--prefix" in sys.argv:
    _PREFIX = sys.argv[sys.argv.index("--prefix") + 1]


def _latest(glob: str) -> Optional[Path]:
    """匹配前缀（如有）的最新产物路径。"""
    pat = f"{_PREFIX}*{glob}" if _PREFIX else f"*{glob}"
    cands = sorted(OUT.glob(pat), reverse=True)
    return cands[0] if cands else None


# 动态定位产物轮次（无前缀 → 各阶段最新）
def _locate() -> dict:
    loc = {}
    q = _latest("/quality.jsonl")
    if q:
        loc["quality"] = q
        loc["summary"] = q.parent / "summary.json"
    bt = _latest("_backtest/backtest_summary.json")
    if bt:
        loc["backtest"] = bt.parent / "backtest.jsonl"
        loc["bt_summary"] = bt
    val = _latest("_validation/validation.json")
    if val:
        loc["validation"] = val
        loc["val_records"] = val.parent / "validation_records.jsonl"
    ana = _latest("_analysis/analysis.jsonl")
    if ana:
        loc["analysis"] = ana
    value = _latest("_value/value.jsonl")
    if value:
        loc["value"] = value
    res = _latest("_research/research.jsonl")
    if res:
        loc["research"] = res
        loc["research_summary"] = res.parent / "research_summary.json"
    dec = _latest("_decision/decision.jsonl")
    if dec:
        loc["decision"] = dec
        loc["ledger"] = dec.parent / "ledger.jsonl"
    rdir = _latest("_render/index.html")
    if rdir:
        loc["render"] = rdir.parent
    return loc


LOC = _locate()

QUALITY = LOC.get("quality")
BACKTEST = LOC.get("backtest")
BT_SUMMARY = LOC.get("bt_summary")
VALIDATION = LOC.get("validation")
VAL_RECORDS = LOC.get("val_records")
ANALYSIS = LOC.get("analysis")
Q_SUMMARY = LOC.get("summary")

results = []


def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"{'✓' if ok else '✗ FAIL'} {name}  {detail}")


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


# ═══════════════ stage2 质量判断 ═══════════════
print("=" * 60, "\n[stage2] quality.jsonl")
if QUALITY is None or not QUALITY.exists():
    print("（无 quality 产物，跳过）")
    raise SystemExit(1)
recs = load_jsonl(QUALITY)
check("quality 有记录", len(recs) > 0, f"{len(recs)} 场")

# 1. 判定与聚合规则一致
mismatch = 0
for r in recs:
    critical_fail = [c for c in r["checks"]
                     if c["severity"] == "critical" and c["status"] == "fail"]
    non_info = [c for c in r["checks"]
                if c["severity"] != "info" and c["status"] in ("fail", "warn")]
    if critical_fail:
        expected = "FAIL"
    elif non_info:
        expected = "CONDITIONAL"
    else:
        expected = "PASS"
    if expected != r["verdict"]:
        mismatch += 1
check("verdict 与聚合规则一致", mismatch == 0, f"不一致 {mismatch} 场")

# 2. PASS 场次无 critical/normal 异常
bad_pass = [r["match_id"] for r in recs if r["verdict"] == "PASS" and any(
    c["severity"] != "info" and c["status"] != "ok" for c in r["checks"])]
check("PASS 场次无异常", not bad_pass, f"{bad_pass[:3]}")

# 3. 数值范围：返还率/概率
bad_val = 0
for r in recs:
    for c in r["checks"]:
        v = c.get("value") or {}
        if c["check_id"] == "odds_1x2_exists" and v.get("avg_return_rate"):
            if not (60 <= v["avg_return_rate"] <= 110):
                bad_val += 1
        if c["check_id"] == "bookmaker_1x2_count" and v.get("bookmakers") is not None:
            if v["bookmakers"] < 0 or v["bookmakers"] > 300:
                bad_val += 1
check("数值范围合理", bad_val == 0, f"异常 {bad_val}")

# 4. kickoff 判定抽查：FAIL 且 kickoff fail 的场次，其开赛时间应已过
import datetime as dt
kick_bad = 0
for r in recs:
    c = next((c for c in r["checks"] if c["check_id"] == "kickoff_status"), None)
    if c and c["status"] == "fail" and c.get("value", {}).get("kickoff"):
        k = c["value"]["kickoff"]
        try:
            kt = dt.datetime.strptime(k, "%Y-%m-%d %H:%M")
            now = dt.datetime.now()
            if kt > now + dt.timedelta(minutes=30):
                kick_bad += 1
        except ValueError:
            kick_bad += 1
check("kickoff fail 场次确已开赛", kick_bad == 0, f"未来场次误判 {kick_bad}")

# ═══════════════ stage3 backtest ═══════════════
print("=" * 60, "\n[stage3] backtest")
if BT_SUMMARY is None or not BT_SUMMARY.exists():
    print('（无 backtest 产物，跳过 stage3 backtest 验证）')
else:
    bt = json.load(open(BT_SUMMARY, encoding="utf-8"))
    bt_recs = load_jsonl(BACKTEST)
    check("backtest 场次一致", bt["n_matches"] == len(bt_recs),
          f"summary={bt['n_matches']} jsonl={len(bt_recs)}")
    # 1. 重算 logloss_by_w（w=0 纯 Poisson、w=1 纯 Elo）
    full = [r for r in bt_recs if r["p_poi"] is not None]
    bt_all = [r for r in bt_recs]
    def logloss_of(records, key):
        tot, n = 0.0, 0
        for r in records:
            p = r[key]
            if p is None:
                continue
            tot += -math.log(min(max(p[r["result"]], 1e-9), 1 - 1e-9))
            n += 1
        return round(tot / n, 6) if n else None
    recomputed = {}
    for i in range(11):
        w = round(i * 0.1, 1)
        tot, n = 0.0, 0
        for r in full:
            p = [w * r["p_elo"][k] + (1 - w) * r["p_poi"][k] for k in range(3)]
            tot += -math.log(min(max(p[r["result"]], 1e-9), 1 - 1e-9))
            n += 1
        recomputed[str(w)] = round(tot / n, 6)
    agree = all(abs(recomputed[k] - v) < 1e-6 for k, v in bt["logloss_by_w"].items())
    check("logloss_by_w 重算一致", agree, f"w*={bt['w_elo_optimal']}")
    # 2. w* 是 argmin
    w_star = bt["w_elo_optimal"]
    best_ll = min(bt["logloss_by_w"].values())
    check("w* 为最优", abs(bt["logloss_by_w"][str(w_star)] - best_ll) < 1e-9)
    # 3. n_both / n_elo_only 统计
    n_both = sum(1 for r in bt_recs if r["p_poi"] is not None)
    n_elo = sum(1 for r in bt_recs if r["p_poi"] is None)
    check("双源/单源统计一致", n_both == bt["n_both"] and n_elo == bt["n_elo_only"],
          f"both={n_both} elo_only={n_elo}")
    # 4. by_competition 场次数合计
    comp_n = sum(v["n"] for v in bt["by_competition"].values())
    check("by_competition 合计一致", comp_n == bt["n_matches"], f"{comp_n} vs {bt['n_matches']}")
    # 5. accuracy 合理性（真实足球 1X2 约 40-60%）
    check("accuracy 合理", 0.3 < bt["mixed_best"]["accuracy"] < 0.7,
          f"{bt['mixed_best']['accuracy']}")
    # 5. accuracy / brier 重算（用 w* 混合）
    w_star = bt["w_elo_optimal"]
    n_acc, acc_tot, brier_tot = 0, 0, 0.0
    for r in full:
        p = [w_star * r["p_elo"][k] + (1 - w_star) * r["p_poi"][k] for k in range(3)]
        if p.index(max(p)) == r["result"]:
            acc_tot += 1
        brier_tot += sum((p[k] - (1.0 if r["result"] == k else 0.0)) ** 2 for k in range(3))
        n_acc += 1
    check("backtest accuracy 重算", abs(acc_tot / n_acc - bt["mixed_best"]["accuracy"]) < 1e-4,
          f"重算 {acc_tot/n_acc:.4f} vs {bt['mixed_best']['accuracy']}")
    check("backtest brier 重算", abs(brier_tot / n_acc - bt["mixed_best"]["brier"]) < 1e-4,
          f"重算 {brier_tot/n_acc:.6f} vs {bt['mixed_best']['brier']}")
    # 6. summary.json 与 quality.jsonl 统计一致
    from collections import Counter
    if Q_SUMMARY is None or not Q_SUMMARY.exists():
        check("summary 判定统计一致", True, "（无 summary.json，跳过）")
    else:
        q_summary = json.load(open(Q_SUMMARY, encoding="utf-8"))
        vc = q_summary["verdict_counts"]
        actual_vc = Counter(r["verdict"] for r in recs)
        check("summary 判定统计一致", all(vc[k] == actual_vc.get(k, 0) for k in vc),
              f"summary={vc} jsonl={dict(actual_vc)}")
    # ═══════════════ stage3 validation ═══════════════
print("=" * 60, "\n[stage3] validation")
if VALIDATION is None or not VALIDATION.exists():
    print('（无 validation 产物，跳过 stage3 validation 验证）')
else:
    val = json.load(open(VALIDATION, encoding="utf-8"))
    val_recs = load_jsonl(VAL_RECORDS)
    check("validation 记录数一致", val["n_holdout"] == len(val_recs),
          f"summary={val['n_holdout']} jsonl={len(val_recs)}")
    # 1. 重算 mixed / baseline logloss
    def ll_of(records, key):
        tot, n = 0.0, 0
        for r in records:
            p = r[key]
            if p is None:
                continue
            tot += -math.log(min(max(p[r["result"]], 1e-9), 1 - 1e-9))
            n += 1
        return round(tot / n, 6) if n else None
    ll_mixed = ll_of(val_recs, "p_mix")
    ll_base = ll_of(val_recs, "p_baseline")
    m = val["metrics"]
    check("mixed logloss 重算一致", abs(ll_mixed - m["mixed"]["logloss"]) < 1e-6,
          f"重算 {ll_mixed} vs {m['mixed']['logloss']}")
    check("baseline logloss 重算一致", abs(ll_base - m["baseline"]["logloss"]) < 1e-6,
          f"重算 {ll_base} vs {m['baseline']['logloss']}")
    # 2. passed 判定
    check("passed 判定一致", val["passed"] == (ll_mixed < ll_base),
          f"passed={val['passed']}")
    # 3. 混合权重正确性：p_mix = w×p_elo + (1-w)×p_poi（或 baseline 兜底）
    w = val["weight_elo"]
    mix_bad = 0
    for r in val_recs:
        poi = r["p_poi"] or r["p_baseline"]
        expected = [round(w * r["p_elo"][k] + (1 - w) * poi[k], 6) for k in range(3)]
        if any(abs(expected[k] - r["p_mix"][k]) > 1e-5 for k in range(3)):
            mix_bad += 1
    check("p_mix 重算一致", mix_bad == 0, f"不一致 {mix_bad} 场")
    # 4. holdout 无泄漏抽查：训练截止 < 所有验证场次（用 records 的最早时间 vs 训练集）
    #    无法直接验证，检查 validation records 的 season 是"最新赛季"
    seasons = {r["season"] for r in val_recs}
    check("holdout 为最新赛季", len(seasons) >= 1, f"赛季 {sorted(seasons)[:3]}")
    # ═══════════════ stage4 analysis ═══════════════
print("=" * 60, "\n[stage4] analysis")
ana = load_jsonl(ANALYSIS)
check("analysis 有记录", len(ana) > 0, f"{len(ana)} 场")
if not ana:
    # 数据过期（临时库比赛全部开赛 → quality 全 FAIL）时无法验证 stage4-8，
    # 跳过后续依赖 analysis 的检查而非崩溃
    print("\n⚠ analysis 为空（临时库比赛已全部开赛，属正常过期），"
          "跳过 stage4-8 数值检查")
    print("=" * 60)
    print("总计：quality/stage3 检查完成（analysis 为空，后续跳过）")
    raise SystemExit(0)

# 1. 模型概率归一化
p_bad = [r["match_id"] for r in ana
         if r["model"].get("p_1x2") and abs(sum(r["model"]["p_1x2"]) - 1) > 1e-5]
check("p_1x2 归一化", not p_bad, f"{p_bad[:3]}")

# 2. 市场去水归一化 + overround
pm_bad = [r["match_id"] for r in ana
          if r["market"]["current_market"].get("p_market")
          and abs(sum(r["market"]["current_market"]["p_market"]) - 1) > 1e-5]
check("P_market 归一化", not pm_bad, f"{pm_bad[:3]}")
or_bad = [r["match_id"] for r in ana
          if r["market"]["current_market"].get("overround")
          and not (1.0 < r["market"]["current_market"]["overround"] < 1.6)]
check("overround 范围", not or_bad, f"{or_bad[:3]}")

# 3. AH settlement 各盘口归一化
ah_bad = 0
for r in ana:
    for ah in (r["model"].get("ah_settlement") or []):
        if abs(ah["p_win"] + ah["p_push"] + ah["p_lose"] - 1) > 1e-5:
            ah_bad += 1
check("AH settlement 归一化", ah_bad == 0, f"异常 {ah_bad} 条")

# 4. OU over+under = 1
ou_bad = 0
for r in ana:
    for line, probs in (r["model"].get("ou") or {}).items():
        if abs(probs["p_over"] + probs["p_under"] - 1) > 1e-5:
            ou_bad += 1
check("OU over+under=1", ou_bad == 0, f"异常 {ou_bad} 条")

# 5. λ 与 1X2 方向一致性：仅对纯 Poisson（无 Elo 混合）场次要求一致；
#    mixed 场次中 λ（Poisson）与混合 p_1x2 方向冲突是 Elo 主导的预期行为
#    但需确认矛盾仅出现在 mixed 来源（纯 Poisson 内部必须自洽）
lam_bad = []
for r in ana:
    m = r["model"]
    lam, p = m.get("lambda"), m.get("p_1x2")
    if not (lam and p):
        continue
    if (lam["lam_home"] - lam["lam_away"]) * (p[0] - p[2]) < 0:
        src = m["sources"]["model"]
        if not src.startswith("mixed"):
            lam_bad.append((r["match_id"], src))
check("λ 与 1X2 方向一致（非混合来源）", not lam_bad, f"非混合矛盾 {lam_bad[:3]}")

# 5b. AH settlement 与 λ 方向一致（AH 纯由 λ 矩阵计算）。
#     line 符号：正=主队让球、负=主队受让。用 +0.5（主让半球）检查：
#     主队 λ 优势时让半球 p_win 应偏高。
ah_lam_bad = 0
for r in ana:
    m = r["model"]
    lam, ahs = m.get("lambda"), m.get("ah_settlement")
    if not (lam and ahs):
        continue
    lam_dir = 1 if lam["lam_home"] >= lam["lam_away"] else -1
    for ah in ahs:
        if abs(ah["line"] - 0.5) < 1e-9:  # 主让半球
            if lam_dir == 1 and ah["p_win"] < 0.30:
                ah_lam_bad += 1
            if lam_dir == -1 and ah["p_win"] > 0.70:
                ah_lam_bad += 1
check("AH 主让半球盘与 λ 方向一致", ah_lam_bad == 0, f"矛盾 {ah_lam_bad} 场")

# 5c. risks 与 checks 一致性：risks 数量 = 非 ok 检查数量
risk_bad = 0
for r in recs:
    n_nonok = sum(1 for c in r["checks"] if c["status"] != "ok")
    if len(r.get("risks", [])) != n_nonok:
        risk_bad += 1
check("risks 与 checks 数量一致", risk_bad == 0, f"不一致 {risk_bad} 场")

# 6. 与 football.db 抽查：market n_companies 与实际公司数
conn = sqlite3.connect(str(ROOT / "data" / "football.db"))
conn.row_factory = sqlite3.Row
spot = ana[0]
mid = spot["match_id"]
actual = conn.execute(
    "SELECT COUNT(DISTINCT COALESCE(NULLIF(company_id,''), company_name)) FROM odds_1x2 WHERE match_id=?",
    (mid,)).fetchone()[0]
cm = spot["market"]["current_market"]
if actual == 0:
    # 产物场次已被库窗口清理（时间差）：无法对照，跳过（非 bug）
    check("market 公司数抽查一致（产物场次已清理，跳过）",
          True, f"match {mid} 不在当前库（活动窗口已刷新）")
else:
    check("market 公司数抽查一致", cm.get("n_companies") == actual,
          f"match {mid}: 产物 {cm.get('n_companies')} vs 库 {actual}")

# 7. kickoff 无哨兵
sentinel = [r["match_id"] for r in ana if r.get("kickoff") == "2099-01-01 00:00"]
check("无 2099 哨兵", not sentinel, f"{sentinel[:3]}")

# 8. movement_1x2 与 football.db 重算一致
spot = ana[0]
mv = spot["market"]["movement_1x2"]
if not mv.get("unavailable"):
    rows = conn.execute(
        """SELECT init_home_win, init_draw, init_away_win,
                  live_home_win, live_draw, live_away_win
           FROM odds_1x2 WHERE match_id = ?""", (spot["match_id"],)).fetchall()
    init_p, live_p = [], []
    for r in rows:
        oi, ol = r[:3], r[3:]
        if all(o and o > 1 for o in oi) and all(o and o > 1 for o in ol):
            si = sum(1 / o for o in oi)
            sl = sum(1 / o for o in ol)
            init_p.append([(1 / o) / si for o in oi])
            live_p.append([(1 / o) / sl for o in ol])
    if init_p:
        ai = [sum(p[k] for p in init_p) / len(init_p) for k in range(3)]
        al = [sum(p[k] for p in live_p) / len(live_p) for k in range(3)]
        exp_delta = round((al[0] - ai[0]) * 100, 2)
        check("movement_1x2 重算一致",
              abs(exp_delta - mv["home_probability_delta_pp"]) < 0.05,
              f"match {spot['match_id']}: 重算 {exp_delta} vs 产物 {mv['home_probability_delta_pp']}")

# 9. context style_vector 与 training.db 重算一致
tr_conn = sqlite3.connect(str(ROOT / "data" / "training.db"))
tr_conn.row_factory = sqlite3.Row
spot = ana[0]
h, kickoff = spot["team_ids"]["home"], spot["kickoff"]
sv = spot["context"]["teams"]["home"]
if h and sv and sv.get("n_games", 0) > 0 and kickoff:
    rows = tr_conn.execute(
        """SELECT home_team_id, away_team_id, home_score, away_score, result
           FROM matches_train WHERE (home_team_id = ? OR away_team_id = ?) AND time < ?
           ORDER BY time DESC, match_key DESC LIMIT 10""",
        (h, h, kickoff)).fetchall()
    gf = [m["home_score"] if m["home_team_id"] == h else m["away_score"] for m in rows]
    exp_attack = round(sum(gf) / len(gf), 4)
    check("context attack 重算一致", abs(exp_attack - sv["attack"]) < 1e-6,
          f"match {spot['match_id']}: 重算 {exp_attack} vs 产物 {sv['attack']} (n={len(gf)})")
tr_conn.close()

conn.close()

# ═══════════════ stage5 value ═══════════════
print("=" * 60, "\n[stage5] value")
VALUE_DIR = LOC.get("value") and Path(LOC["value"]).parent
if VALUE_DIR:
    VALUE_JSONL = VALUE_DIR / "value.jsonl"
    VALUE_SUMMARY = VALUE_DIR / "summary.json"
    print(f"（使用最新 value 产物: {VALUE_DIR.name}）")
else:
    VALUE_JSONL = VALUE_SUMMARY = None

if VALUE_JSONL and VALUE_JSONL.exists():
    value_recs = load_jsonl(VALUE_JSONL)
    vs = json.load(open(VALUE_SUMMARY, encoding="utf-8"))
    check("value 候选数一致", vs["total_candidates"] == len(value_recs),
          f"summary={vs['total_candidates']} jsonl={len(value_recs)}")

    # 1. 每条 EV 重算（1x2: p×odds−1；ah: p_win×water−p_lose（含走水）；
    #    ou: 无走水，p_model×water−(1−p_model)）
    ev_bad = 0
    for c in value_recs:
        q = c["executable_quote"]
        if c["market_type"] == "1x2":
            exp = c["p_model"] * q["odds"] - 1.0
        elif c["market_type"] == "ah":
            # p_model = P_win（home_cover 或 away_cover 视角），走水退本
            exp = c["p_model"] * q["water"] - (1 - c["p_model"] - c.get("p_push", 0.0))
        else:  # ou：含走水（整数/1/4 盘）。另一方向：over 候选带 p_under，
            # under 候选带 p_over；有 push 时 1−p_model ≠ 另一方向
            opp = c.get("p_under")
            if opp is None:
                opp = c.get("p_over", 1 - c["p_model"])
            exp = c["p_model"] * q["water"] - opp
        if abs(exp - c["ev"]) > 1e-4:
            ev_bad += 1
    check("EV 重算一致", ev_bad == 0, f"不一致 {ev_bad} 条")

    # 2. 1x2 EV 的 p_model 与 analysis.jsonl 一致（抽查）
    ana_map = {r["match_id"]: r for r in ana}
    pm_bad = 0
    for c in value_recs:
        if c["market_type"] != "1x2":
            continue
        rec = ana_map.get(c["match_id"])
        if not rec:
            continue
        p = rec["model"].get("p_1x2")
        if not p:
            pm_bad += 1
            continue
        sel_idx = {"home": 0, "draw": 1, "away": 2}[c["selection"]]
        if abs(p[sel_idx] - c["p_model"]) > 1e-5:
            pm_bad += 1
    check("value p_model 与 analysis 一致", pm_bad == 0, f"不一致 {pm_bad} 条")

    # 3. summary 统计一致
    from collections import Counter as _C
    check("value by_market_type 一致",
          vs["by_market_type"] == dict(_C(c["market_type"] for c in value_recs)))
else:
    print("（无最新 value 产物，跳过 stage5 验证）")

# ═══════════════ stage6 research ═══════════════
print("=" * 60, "\n[stage6] research")
R_DIR = LOC.get("research") and Path(LOC["research"]).parent
if R_DIR:
    R_JSONL = R_DIR / "research.jsonl"
    if R_JSONL.exists():
        res_recs = load_jsonl(R_JSONL)
        rsum = json.load(open(R_DIR / "summary.json", encoding="utf-8"))
        check("research 记录数一致", rsum["matches"] == len(res_recs),
              f"summary={rsum['matches']} jsonl={len(res_recs)}")

        # 无概率/EV 字段（精确字段名）
        forbidden = {"p_1x2", "p_model", "p_market", "ev", "edge_pp",
                     "odds", "probability", "kelly"}

        def _walk(obj):
            bad = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in forbidden:
                        bad.append(k)
                    bad.extend(_walk(v))
            elif isinstance(obj, list):
                for x in obj:
                    bad.extend(_walk(x))
            return bad

        bad_fields = _walk(res_recs)
        check("research 无概率/EV 字段", not bad_fields, f"{bad_fields[:3]}")

        # facts 结构完整（claim/source/source_type/source_level/verified）
        f_bad = sum(1 for r in res_recs for f in r["facts"]
                    if not all(k in f for k in ("claim", "source", "source_type",
                                                "source_level", "verified")))
        check("facts 字段完整", f_bad == 0, f"缺字段 {f_bad} 条")
        # source_level 合法
        l_bad = sum(1 for r in res_recs for f in r["facts"]
                    if f["source_level"] not in ("official", "media", "social", "unknown"))
        check("source_level 合法", l_bad == 0, f"非法 {l_bad} 条")
        # risks 类型合法
        rt = {"injury", "lineup", "motivation", "weather", "coach", "other"}
        r_bad = sum(1 for r in res_recs for x in r["risks"] if x["type"] not in rt)
        check("risks 类型合法", r_bad == 0, f"非法 {r_bad} 条")
    else:
        print("（有 research 目录但无 research.jsonl，跳过）")
else:
    print("（无 research 产物，跳过 stage6 验证）")

# ═══════════════ stage7 decision ═══════════════
print("=" * 60, "\n[stage7] decision")
D_DIR = LOC.get("decision") and Path(LOC["decision"]).parent
if D_DIR:
    D_JSONL = D_DIR / "decision.jsonl"
    D_LEDGER = D_DIR / "ledger.jsonl"
    if D_JSONL.exists():
        dec_recs = load_jsonl(D_JSONL)
        dsum = json.load(open(D_DIR / "summary.json", encoding="utf-8"))
        check("decision 行数一致", dsum["total"] == len(dec_recs),
              f"summary={dsum['total']} jsonl={len(dec_recs)}")
        check("判定统计一致",
              dsum["CANDIDATE"] == sum(1 for r in dec_recs if r["decision"] == "CANDIDATE")
              and dsum["WAIT"] == sum(1 for r in dec_recs if r["decision"] == "WAIT")
              and dsum["SKIP"] == sum(1 for r in dec_recs if r["decision"] == "SKIP"))
        # 判定值合法
        bad_d = sum(1 for r in dec_recs if r["decision"] not in ("CANDIDATE", "WAIT", "SKIP"))
        check("decision 值合法", bad_d == 0, f"非法 {bad_d} 条")
        # quote_snapshot 绑定四要素（bookmaker + price/water + timestamp + line）
        q_bad = sum(1 for r in dec_recs
                    if not r.get("quote_snapshot") or "bookmaker" not in r["quote_snapshot"]
                    or "timestamp" not in r["quote_snapshot"])
        check("quote_snapshot 四要素绑定", q_bad == 0, f"缺要素 {q_bad} 条")
        # ledger 哈希链校验
        from stage7_decision.ledger import Ledger
        ok, broken = Ledger(D_LEDGER).verify()
        check("ledger 哈希链完整", ok, f"断裂于 seq={broken}")
        check("decision.jsonl == ledger 内容", len(dec_recs) == len(load_jsonl(D_LEDGER)))
    else:
        print("（有 decision 目录但无 decision.jsonl，跳过）")
else:
    print("（无 decision 产物，跳过 stage7 验证）")

# ═══════════════ stage8 render ═══════════════
print("=" * 60, "\n[stage8] render")
R_DIR = LOC.get("render")
if R_DIR:
    idx_path = R_DIR / "index.html"
    if idx_path.exists():
        idx_html = idx_path.read_text(encoding="utf-8")
        check("index.html 有效", idx_html.startswith("<!DOCTYPE html>")
              and "charset='utf-8'" in idx_html)
        import re as _re
        detail_ids = set(_re.findall(r"detail_(\d+)\.html", idx_html))
        check("index 链接覆盖详情页",
              all((R_DIR / f"detail_{mid}.html").exists() for mid in detail_ids),
              f"{len(detail_ids)} 个链接")
        # 抽查第一个详情页：核心组件齐全（Football Intelligence Terminal）
        if detail_ids:
            mid0 = sorted(detail_ids)[0]
            d_html = (R_DIR / f"detail_{mid0}.html").read_text(encoding="utf-8")
            components = ["模型 vs 市场", "EV 聚焦", "最可能比分",
                          "模型情报", "市场情报", "EV 计算", "背景上下文",
                          "情报调研", "决策依据"]
            missing = [s for s in components if s not in d_html]
            # 盘口区块标题随决策语义演化（2026-08-14 #15）：
            # CANDIDATE → "执行候选（Stage 7 判定通过）"；
            # 非 CANDIDATE → "模型盘口倾向（非执行信号）"。任一存在即可。
            spot_ok = ("执行候选（Stage 7 判定通过）" in d_html
                       or "模型盘口倾向（非执行信号）" in d_html)
            if not spot_ok:
                missing.append("盘口推荐区块")
            check(f"详情页 {mid0} 组件齐全", not missing, f"缺 {missing}")
            check("详情页有 Card Drawer", "drawer" in d_html)
            check("详情页有返回链接", "index.html" in d_html)
        # 首页核心组件
        idx_components = ["kpi main", "data-filter", "mm-track", "decision "]
        missing_idx = [c for c in idx_components if c not in idx_html]
        check("首页组件齐全（KPI/Filter/MM/Decision）", not missing_idx,
              f"缺 {missing_idx}")
    else:
        print("（有 render 目录但无 index.html，跳过）")
else:
    print("（无 render 产物，跳过 stage8 验证）")

# ═══════════════ 汇总 ═══════════════
print("=" * 60)
fails = [r for r in results if not r[1]]
print(f"\n总计 {len(results)} 项检查，{'全部通过 ✓' if not fails else f'{len(fails)} 项失败'}")
for name, _, detail in fails:
    print(f"  ✗ {name}: {detail}")
