"""
固定 walk-forward 评价框架（复用已修复的语义）

与 stage3_model.validate.run_validation 相同的时序纪律：
  - 全局 chronological stream，按 (time, match_key) 排序
  - 预测先于更新（predict-before-update）：每个时点只用 match.time 之前
    真实发生的数据，无冻结、无未来泄漏
  - holdout/全量都逐场 predict → update（本框架对全部比赛出预测，
    用于 A/B；validate 只对 holdout 出预测用于验收）

指标（2026-08-16 精度修复）：
  - LogLoss / Brier / accuracy / ECE / coverage 全部保存 raw 值（不预先
    round）；delta 直接由 raw 值相减（delta = experimental − baseline，
    <0 = 更优）。显示层（render_table）才做 ≥6 位小数格式化。
  - calibration：按 home/draw/away 三个选择方向的 ECE（10 分箱）
  - 分组：by_group（major/small/cups）、by_competition、by_season
  - paired block bootstrap：以 competition-season 为 block，对每场
    loss difference 做 block resample → ΔLogLoss/ΔBrier 的 95% CI 与
    P(Δ<0)。固定 seed，deterministic；只用于 benchmark uncertainty，
    不参与训练。
  - diagnostics：λ 分布；team strength 分布（attack/defense 四变量
    百分位 + 极端比例）；λ>3.5 极端比赛的组成归因（自身 attack /
    对手 defense / league base rate）；market 1X2 偏差（仅诊断，
    数据无交集时 n=0 如实报告）。

A/B 公平性：两模型在完全相同（排序后的）比赛流上运行；records 携带
match_key 与预测掩码，供"match IDs / prediction count 完全一致"断言。
"""
import json
import logging
import math
import random
from datetime import datetime
from typing import Callable, Optional

from .poisson_rolling import RollingPoissonModel

logger = logging.getLogger(__name__)

_EPS = 1e-12


# ── 预测适配：rolling 模型接受 ts/season，production 不接受 ──

def _predict(model, comp_id: str, home_id: str, away_id: str,
             is_neutral: bool, ts: Optional[str], season: Optional[str]
             ) -> tuple[Optional[tuple], Optional[dict]]:
    if isinstance(model, RollingPoissonModel):
        lam = model.lambdas(comp_id, home_id, away_id, is_neutral,
                            ts=ts, season=season)
        if lam[0] is None:
            return lam, None
        return lam, model.probs(comp_id, home_id, away_id, is_neutral,
                                ts=ts, season=season)
    lam = model.lambdas(comp_id, home_id, away_id, is_neutral)
    if lam[0] is None:
        return lam, None
    return lam, model.probs(comp_id, home_id, away_id, is_neutral)


def _league_bases(model, comp_id: str, ts: Optional[str],
                  season: Optional[str]) -> tuple[Optional[float], Optional[float],
                                                  Optional[float]]:
    """预测时点该联赛使用的 (base_home, base_away, base_overall)（诊断用）。

    纯读取，不改变模型状态；venue 缺失回退链与 production 一致（is None）。
    """
    if isinstance(model, RollingPoissonModel):
        comp = model.comps.get(comp_id)
        if comp is None:
            return None, None, None
        return model._baselines(comp, comp_id, ts, season)
    comp = model.comps.get(comp_id)
    if comp is None:
        return None, None, None
    ball = comp.league_avg_overall
    bh = comp.league_avg_home
    ba = comp.league_avg_away
    if bh is None:
        bh = ball
    if ba is None:
        ba = ball
    return bh, ba, ball


def _raw_form(model, comp_id: str, team_id: str):
    """未 shrink 的原始 form：(mean_gf, mean_ga, mass)。

    production/rolling：硬窗口等权均值（comp.teams 窗口列表）；
    ExpForm：指数加权均值。纯只读诊断，不参与预测。
    """
    from .poisson_form import ExpFormPoissonModel
    if isinstance(model, ExpFormPoissonModel):
        form = (model._form.get(str(comp_id)) or {}).get(str(team_id))
        if not form:
            return None
        if model.form_max_history is not None and len(form) > model.form_max_history:
            form = form[-model.form_max_history:]
        L = len(form)
        hl = model.form_half_life
        weights = [0.5 ** ((L - 1 - i) / hl) for i in range(L)]
        n_eff = sum(weights)
        gf = sum(w * g for w, (g, _) in zip(weights, form)) / n_eff
        ga = sum(w * a for w, (_, a) in zip(weights, form)) / n_eff
        return gf, ga, n_eff
    comp = model.comps.get(comp_id)
    ts = comp.teams.get(str(team_id)) if comp is not None else None
    if ts is None or not ts.gf:
        return None
    return (sum(ts.gf) / len(ts.gf), sum(ts.ga) / len(ts.ga), float(len(ts.gf)))


def _form_usage(model, comp_id: str, team_id: str):
    """(sum_weights, ESS_Kish) 或 None（非 ExpForm 模型无此诊断）。"""
    from .poisson_form import ExpFormPoissonModel
    if isinstance(model, ExpFormPoissonModel):
        return model.form_stats(comp_id, team_id)[:2]
    return None


def walk_forward(matches: list[dict], model) -> list[dict]:
    """对全部比赛逐场 predict → 记录 → update（严格时间序，无未来泄漏）。

    matches 可乱序（内部按 (time, match_key) 排序）。
    记录含中间变量（raw/shrunk team strength、league base rate、指数
    form 的 sum_w/ESS）——纯诊断读取，不参与预测、不改变模型状态。
    """
    stream = sorted(matches, key=lambda m: (m["time"], m.get("match_key") or ""))
    records = []
    for m in stream:
        comp = str(m["competition_id"])
        h, a = m["home_team_id"], m["away_team_id"]
        neutral = bool(m.get("is_neutral"))
        ts, season = m["time"], m.get("season")
        lam, probs = _predict(model, comp, h, a, neutral, ts, season)
        rec = {
            "match_id": m.get("match_id"),
            "match_key": m.get("match_key"),
            "time": m["time"],
            "competition_id": comp,
            "competition_name": m.get("competition_name"),
            "season": season,
            "route": m.get("route"),
            "result": m["result"],
            "home_score": m["home_score"],
            "away_score": m["away_score"],
            "lam_home": round(lam[0], 6) if lam and lam[0] is not None else None,
            "lam_away": round(lam[1], 6) if lam and lam[1] is not None else None,
            "p_1x2": [round(x, 6) for x in probs["p_1x2"]] if probs else None,
        }
        if lam and lam[0] is not None:
            # 中间变量诊断（只读，不参与预测）
            atk_h, def_h, _ = model.team_strength(comp, h)
            atk_a, def_a, _ = model.team_strength(comp, a)
            bh, ba, ball = _league_bases(model, comp, ts, season)
            rec["atk_home"] = round(atk_h, 6)
            rec["def_home"] = round(def_h, 6)
            rec["atk_away"] = round(atk_a, 6)
            rec["def_away"] = round(def_a, 6)
            rec["base_home"] = round(bh, 6) if bh is not None else None
            rec["base_away"] = round(ba, 6) if ba is not None else None
            # raw（未 shrink）强度 + 指数 form 用量（7A 归因诊断）
            rh = _raw_form(model, comp, h)
            ra = _raw_form(model, comp, a)
            if rh is not None and ball:
                rec["raw_atk_home"] = round(rh[0] / ball, 6)
                rec["raw_def_home"] = round(max(rh[1], 0.5) / ball, 6)
                rec["mass_home"] = round(rh[2], 6)
            if ra is not None and ball:
                rec["raw_atk_away"] = round(ra[0] / ball, 6)
                rec["raw_def_away"] = round(max(ra[1], 0.5) / ball, 6)
                rec["mass_away"] = round(ra[2], 6)
            for side, tid in (("home", h), ("away", a)):
                usage = _form_usage(model, comp, tid)
                if usage is not None:
                    rec[f"sum_w_{side}"] = round(usage[0], 6)
                    rec[f"ess_{side}"] = round(usage[1], 6)
        records.append(rec)
        model.fit([m])
    return records


def fit_stream(matches: list[dict], model) -> None:
    """只 fit（不预测不记录）——temporal outer validation 的 history 预热。"""
    stream = sorted(matches, key=lambda m: (m["time"], m.get("match_key") or ""))
    model.fit(stream)


# ── 指标（全部 raw，显示层才 round） ────────────────────────

def _predicted(records: list[dict]) -> list[dict]:
    return [r for r in records if r["p_1x2"] is not None]


def logloss(preds: list[tuple], results: list[int]) -> float:
    """raw logloss（不 round；显示层格式化）。"""
    if not preds:
        return float("nan")
    total = 0.0
    for p, r in zip(preds, results):
        total += -math.log(max(p[r], _EPS))
    return total / len(preds)


def brier(preds: list[tuple], results: list[int]) -> float:
    if not preds:
        return float("nan")
    total = 0.0
    for p, r in zip(preds, results):
        y = [0.0, 0.0, 0.0]
        y[r] = 1.0
        total += sum((p[k] - y[k]) ** 2 for k in range(3))
    return total / len(preds)


def accuracy(preds: list[tuple], results: list[int]) -> float:
    if not preds:
        return float("nan")
    hits = sum(1 for p, r in zip(preds, results)
               if max(range(3), key=lambda k: p[k]) == r)
    return hits / len(preds)


def calibration_ece(preds: list[tuple], results: list[int],
                    n_bins: int = 10) -> dict:
    """按选择方向（home/draw/away）的 raw ECE + 分箱数据（诊断用）。"""
    out = {}
    for k, name in enumerate(("home", "draw", "away")):
        bins = [[] for _ in range(n_bins)]
        for p, r in zip(preds, results):
            idx = min(n_bins - 1, int(p[k] * n_bins))
            bins[idx].append((p[k], 1.0 if r == k else 0.0))
        ece = 0.0
        bin_rows = []
        for idx, items in enumerate(bins):
            if not items:
                continue
            mean_pred = sum(x[0] for x in items) / len(items)
            obs = sum(x[1] for x in items) / len(items)
            ece += len(items) / len(preds) * abs(mean_pred - obs)
            bin_rows.append({"bin": idx, "n": len(items),
                             "pred": round(mean_pred, 4), "obs": round(obs, 4)})
        out[name] = {"ece": ece, "bins": bin_rows}
    return out


def metrics(records: list[dict]) -> dict:
    preds = [(tuple(r["p_1x2"]), r["result"]) for r in _predicted(records)]
    p, results = ([x[0] for x in preds], [x[1] for x in preds])
    n = len(records)
    n_pred = len(preds)
    if not n_pred:
        return {"n_matches": n, "n_predicted": 0, "coverage": 0.0,
                "logloss": None, "brier": None, "accuracy": None,
                "calibration": None}
    return {
        "n_matches": n,
        "n_predicted": n_pred,
        "coverage": n_pred / n if n else 0.0,
        "logloss": logloss(p, results),
        "brier": brier(p, results),
        "accuracy": accuracy(p, results),
        "calibration": calibration_ece(p, results),
    }


def group_of(record: dict, major_comps: set) -> str:
    if (record.get("route") or "") == "cups":
        return "cups"
    if record["competition_id"] in major_comps:
        return "major"
    return "small"


def grouped_metrics(records: list[dict], major_comps: set) -> dict:
    by_group: dict[str, list] = {"major": [], "small": [], "cups": []}
    by_comp: dict[str, list] = {}
    by_season: dict[str, list] = {}
    for r in records:
        by_group[group_of(r, major_comps)].append(r)
        by_comp.setdefault(r["competition_id"], []).append(r)
        by_season.setdefault(str(r.get("season") or ""), []).append(r)
    return {
        "by_group": {k: metrics(v) for k, v in sorted(by_group.items())},
        "by_competition": {k: metrics(v) for k, v in sorted(by_comp.items())},
        "by_season": {k: metrics(v) for k, v in sorted(by_season.items())},
    }


# ── paired block bootstrap（benchmark uncertainty 专用） ─────

def per_match_losses(records: list[dict]) -> list[dict]:
    """每场 (match_key, block_id, logloss, brier)。block = competition-season。"""
    out = []
    for r in _predicted(records):
        p = r["p_1x2"]
        y = [0.0, 0.0, 0.0]
        y[r["result"]] = 1.0
        ll = -math.log(max(p[r["result"]], _EPS))
        br = sum((p[k] - y[k]) ** 2 for k in range(3))
        out.append({"match_key": r.get("match_key") or r["time"],
                    "block": f"{r['competition_id']}|{r.get('season') or ''}",
                    "logloss": ll, "brier": br})
    return out


def paired_deltas(base_records: list[dict], exp_records: list[dict]) -> list[dict]:
    """逐场 loss difference d_i = loss_exp_i − loss_base_i（paired）。

    只使用两模型都有预测的场次（按流顺序对齐）；block = competition-season。
    """
    b = per_match_losses(base_records)
    e = per_match_losses(exp_records)
    assert len(b) == len(e), "两模型预测记录数不一致（A/B 流未对齐）"
    out = []
    for rb, re in zip(b, e):
        assert rb["match_key"] == re["match_key"], \
            f"流顺序错位: {rb['match_key']} vs {re['match_key']}"
        out.append({"match_key": rb["match_key"], "block": rb["block"],
                    "d_logloss": re["logloss"] - rb["logloss"],
                    "d_brier": re["brier"] - rb["brier"]})
    return out


def block_bootstrap(deltas: list[dict], n_iter: int = 2000,
                    seed: int = 42) -> dict:
    """按 block（competition-season）resample 的 paired block bootstrap。

    每次迭代：有放回抽取 n_blocks 个 block，pool 内 d_i 求均值 →
    经验分布 → mean Δ 与 95% 百分位 CI、P(Δ<0)。
    固定 seed → deterministic；只用于 benchmark uncertainty。
    """
    by_block: dict[str, list[dict]] = {}
    for d in deltas:
        by_block.setdefault(d["block"], []).append(d)
    blocks = list(by_block.keys())
    rng = random.Random(seed)
    n_blocks = len(blocks)
    if n_blocks == 0:
        return {"mean_d_logloss": None, "ci95_d_logloss": None,
                "mean_d_brier": None, "ci95_d_brier": None,
                "p_d_logloss_lt_0": None, "n_blocks": 0, "n_iter": 0}
    means_ll = []
    means_br = []
    for _ in range(n_iter):
        sample = [by_block[blocks[rng.randrange(n_blocks)]]
                  for _ in range(n_blocks)]
        flat = [d for chunk in sample for d in chunk]
        means_ll.append(sum(d["d_logloss"] for d in flat) / len(flat))
        means_br.append(sum(d["d_brier"] for d in flat) / len(flat))
    means_ll.sort()
    means_br.sort()

    def _ci(sorted_means):
        lo = sorted_means[int(0.025 * n_iter)]
        hi = sorted_means[min(n_iter - 1, int(0.975 * n_iter))]
        return [lo, hi]

    return {
        "mean_d_logloss": sum(means_ll) / n_iter,
        "ci95_d_logloss": _ci(means_ll),
        "mean_d_brier": sum(means_br) / n_iter,
        "ci95_d_brier": _ci(means_br),
        "p_d_logloss_lt_0": sum(1 for x in means_ll if x < 0) / n_iter,
        "n_blocks": n_blocks,
        "n_iter": n_iter,
        "seed": seed,
    }


# ── 诊断：λ 分布 + team strength + market 偏差 ──────────────

def lambda_diagnostics(records: list[dict]) -> dict:
    lam_h = [r["lam_home"] for r in records if r["lam_home"] is not None]
    lam_a = [r["lam_away"] for r in records if r["lam_away"] is not None]

    def _stat(series: list[float]) -> dict:
        if not series:
            return {"n": 0}
        mean = sum(series) / len(series)
        var = sum((x - mean) ** 2 for x in series) / len(series)
        return {
            "n": len(series),
            "mean": round(mean, 4),
            "std": round(math.sqrt(var), 4),
            "min": round(min(series), 4),
            "max": round(max(series), 4),
            "pct_gt_3": round(sum(1 for x in series if x > 3) / len(series), 6),
            "pct_gt_3.5": round(sum(1 for x in series if x > 3.5) / len(series), 6),
            "pct_lt_0.4": round(sum(1 for x in series if x < 0.4) / len(series), 6),
        }

    return {"lam_home": _stat(lam_h), "lam_away": _stat(lam_a)}


_PCTS = (1, 5, 25, 50, 75, 95, 99, 100)


def _dist(series: list[float], nd: int = 4) -> dict:
    """百分位分布（P1..P99 + max 即 P100）。空序列 → {}。"""
    if not series:
        return {}
    s = sorted(series)
    n = len(s)
    out = {"n": n, "mean": round(sum(s) / n, nd)}
    for p in _PCTS:
        out[f"p{p}"] = round(s[min(n - 1, int(p / 100.0 * n))], nd)
    out["max"] = round(s[-1], nd)
    return out


def strength_diagnostics(records: list[dict]) -> dict:
    """attack/defense 四变量分布（2026-08-16 修正：不再用 median≈1 断言
    signal destroyed，改用偏离度统计）：

      mean / std / mean(abs(s−1)) / median(abs(s−1))
      pct abs(s−1) > 0.10 / 0.25 / 0.50 / 1.00
    + 原有百分位分布。
    """
    keys = ("atk_home", "def_home", "atk_away", "def_away")
    out = {}
    for key in keys:
        series = [r[key] for r in records if r.get(key) is not None]
        if not series:
            out[key] = {}
            continue
        d = _dist(series)
        devs = sorted(abs(x - 1.0) for x in series)
        d["std"] = round(math.sqrt(sum((x - d["mean"]) ** 2 for x in series)
                                   / len(series)), 4)
        d["mean_abs_dev"] = round(sum(devs) / len(devs), 4)
        d["median_abs_dev"] = round(devs[len(devs) // 2], 4)
        for thr in (0.10, 0.25, 0.50, 1.00):
            d[f"pct_abs_dev_gt_{thr:.2f}"] = round(
                sum(1 for x in devs if x > thr) / len(devs), 6)
        # 原有极端比例（保留）
        d["pct_gt_1.5"] = round(sum(1 for x in series if x > 1.5) / len(series), 6)
        d["pct_gt_2.0"] = round(sum(1 for x in series if x > 2.0) / len(series), 6)
        d["pct_gt_2.5"] = round(sum(1 for x in series if x > 2.5) / len(series), 6)
        d["pct_lt_0.75"] = round(sum(1 for x in series if x < 0.75) / len(series), 6)
        d["pct_lt_0.5"] = round(sum(1 for x in series if x < 0.5) / len(series), 6)
        out[key] = d
    return out


def _pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    return cov / math.sqrt(vx * vy)


def _spearman(xs: list[float], ys: list[float]) -> Optional[float]:
    def _rank(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rx, ry = _rank(xs), _rank(ys)
    return _pearson(rx, ry)


def strength_correlation(base_records: list[dict], exp_records: list[dict]) -> dict:
    """W10 vs experimental 的 match-level strength 相关（Pearson + Spearman）。

    按流顺序对齐（调用方保证同一 stream）；只统计两模型都有预测的场次。
    """
    assert len(base_records) == len(exp_records), "A/B 记录数不一致"
    out = {}
    for var in ("atk_home", "def_home", "atk_away", "def_away"):
        xs = [r[var] for r, e in zip(base_records, exp_records)
              if r.get(var) is not None and e.get(var) is not None]
        ys = [e[var] for r, e in zip(base_records, exp_records)
              if r.get(var) is not None and e.get(var) is not None]
        if len(xs) < 3:
            out[var] = {"n": len(xs), "pearson": None, "spearman": None}
            continue
        out[var] = {"n": len(xs),
                    "pearson": round(_pearson(xs, ys), 4),
                    "spearman": round(_spearman(xs, ys), 4)}
    return out


def form_usage_diagnostics(records: list[dict]) -> dict:
    """7A-4 诊断：HL12 实际 sum_weights 与 ESS_Kish 百分位（不参与模型）。"""
    out = {}
    for side in ("home", "away"):
        sw = [r[f"sum_w_{side}"] for r in records if r.get(f"sum_w_{side}") is not None]
        ess = [r[f"ess_{side}"] for r in records if r.get(f"ess_{side}") is not None]
        out[f"sum_weights_{side}"] = _dist(sw) if sw else {}
        out[f"ess_kish_{side}"] = _dist(ess) if ess else {}
    return out


def extreme_lambda_attribution(base_records: list[dict],
                               exp_records: list[dict]) -> dict:
    """λ>3 / λ>3.5 极端比赛的组成归因（回答 7A：A raw form 方差 / B shrink /
    C league rate）。

    对每个阈值输出两模型在极端比赛上的：
      raw_atk / raw_def（未 shrink form）
      atk / def（shrunk）
      base rate
    的均值与 p50。league baseline 相同 → C 应近似相等；
    raw 差异 → A；shrunk 相对 raw 的收缩量 → B。
    """
    out = {}
    for thr in (3.0, 3.5):
        def _extreme(records):
            return [r for r in records
                    if (r.get("lam_home") or 0) > thr or (r.get("lam_away") or 0) > thr]

        be, ee = _extreme(base_records), _extreme(exp_records)
        block = {"threshold": thr, "n_baseline": len(be), "n_experimental": len(ee)}

        def _summ(records, var):
            vals = [r[var] for r in records if r.get(var) is not None]
            if not vals:
                return {"mean": None, "p50": None, "n": 0}
            s = sorted(vals)
            return {"mean": round(sum(vals) / len(vals), 4),
                    "p50": round(s[len(s) // 2], 4), "n": len(vals)}

        for var in ("raw_atk_home", "raw_def_home", "atk_home", "def_home",
                    "raw_atk_away", "raw_def_away", "atk_away", "def_away",
                    "base_home", "base_away"):
            block[f"{var}_base"] = _summ(be, var)
            block[f"{var}_exp"] = _summ(ee, var)
        out[f"lambda_gt_{thr}"] = block
    return out


def extreme_lambda_composition(records: list[dict]) -> dict:
    """λ>3.5 的极端比赛组成归因（自身 attack / 对手 defense / league base）。"""
    ex = [r for r in records if (r.get("lam_home") or 0) > 3.5
          or (r.get("lam_away") or 0) > 3.5]
    out = {"n_extreme": len(ex)}
    if not ex:
        return out
    home_ex = [r for r in ex if (r.get("lam_home") or 0) > 3.5]
    away_ex = [r for r in ex if (r.get("lam_away") or 0) > 3.5]
    out["home_extreme"] = {
        "n": len(home_ex),
        # λ_home = base_home × atk_home × def_away
        "attack_strength": _dist([r["atk_home"] for r in home_ex
                                  if r.get("atk_home") is not None]),
        "opponent_defense": _dist([r["def_away"] for r in home_ex
                                   if r.get("def_away") is not None]),
        "league_base_rate": _dist([r["base_home"] for r in home_ex
                                   if r.get("base_home") is not None]),
    }
    out["away_extreme"] = {
        "n": len(away_ex),
        # λ_away = base_away × atk_away × def_home
        "attack_strength": _dist([r["atk_away"] for r in away_ex
                                  if r.get("atk_away") is not None]),
        "opponent_defense": _dist([r["def_home"] for r in away_ex
                                   if r.get("def_home") is not None]),
        "league_base_rate": _dist([r["base_away"] for r in away_ex
                                   if r.get("base_away") is not None]),
    }
    return out


def build_market_index(football_db_path) -> dict[str, tuple]:
    """football.db 1x2 no-vig 共识（诊断专用，绝不作为准确率标签）。

    match_id → (p_home, p_draw, p_away)（公司平均后归一化）。
    训练库 match_id 与 football.db 无交集时返回空（诊断 n=0）。
    """
    import sqlite3
    from pathlib import Path
    if not Path(football_db_path).exists():
        return {}
    conn = sqlite3.connect(str(football_db_path))
    try:
        rows = conn.execute(
            "SELECT match_id, live_home_win, live_draw, live_away_win "
            "FROM odds_1x2").fetchall()
    finally:
        conn.close()
    index: dict[str, list[list[float]]] = {}
    for mid, h, d, a in rows:
        if not (h and d and a) or min(h, d, a) <= 1:
            continue
        inv = [1.0 / h, 1.0 / d, 1.0 / a]
        total = sum(inv)
        index.setdefault(str(mid), []).append([x / total for x in inv])
    out = {}
    for mid, probs in index.items():
        if not probs:
            continue
        avg = [sum(p[k] for p in probs) / len(probs) for k in range(3)]
        out[mid] = tuple(round(x, 6) for x in avg)
    return out


def market_deviation(records: list[dict], market_index: dict) -> dict:
    """Poisson vs market 1X2 最大概率偏差（诊断，n=0 时如实报告）。"""
    devs = []
    for r in records:
        mkt = market_index.get(str(r.get("match_id", "")))
        if mkt is None or r["p_1x2"] is None:
            continue
        devs.append(max(abs(r["p_1x2"][k] - mkt[k]) for k in range(3)))
    if not devs:
        return {"n_matches_with_market": 0, "note": "market 数据与训练库无交集"
                "（match_id 未回填）→ 诊断不可用，不影响模型比较"}
    return {
        "n_matches_with_market": len(devs),
        "max_dev": round(max(devs), 4),
        "mean_dev": round(sum(devs) / len(devs), 4),
        "pct_dev_gt_0.15": round(sum(1 for x in devs if x > 0.15) / len(devs), 6),
    }


# ── 汇总 ────────────────────────────────────────────────────

def benchmark(cfg: dict, matches: list[dict], model,
              market_index: Optional[dict] = None,
              return_records: bool = False):
    """完整 benchmark：walk-forward 记录 + 指标 + 分组 + 诊断。

    return_records=True → 返回 (report, records)；records 供 paired
    bootstrap / 流一致性断言使用。
    """
    records = walk_forward(matches, model)
    major = set(str(x) for x in cfg["backtest"]["competitions"])
    report = {
        "n_matches": len(records),
        "overall": metrics(records),
        **grouped_metrics(records, major),
        "by_recent": recent_split(records),
        "diagnostics": {
            "lambda": lambda_diagnostics(records),
            "strength": strength_diagnostics(records),
            "extreme_lambda_composition": extreme_lambda_composition(records),
            "market_deviation": market_deviation(records, market_index or {}),
        },
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if return_records:
        return report, records
    return report


def recent_split(records: list[dict], n_recent: int = 2) -> dict:
    """recent vs older 拆分：按全流赛季标签时间序取最近 n 个赛季。"""
    seasons = sorted({str(r.get("season") or "") for r in records})
    if not seasons:
        return {"recent": metrics([]), "older": metrics([])}
    recent_set = set(seasons[-n_recent:])
    recent = [r for r in records if str(r.get("season") or "") in recent_set]
    older = [r for r in records if str(r.get("season") or "") not in recent_set]
    return {"recent": metrics(recent), "older": metrics(older)}


def compare(base: dict, experimental: dict,
            base_records: Optional[list[dict]] = None,
            exp_records: Optional[list[dict]] = None) -> dict:
    """A/B 差异表：Δ = experimental − baseline（raw 相减，不 round）。

    logloss/brier/accuracy 越小越好的方向：Δ<0 = experimental 更优。
    传入 records 时附加 paired block bootstrap（competition-season block）。
    """
    out = {"overall": _diff_row(base["overall"], experimental["overall"])}
    for group in ("major", "small", "cups"):
        b = base["by_group"].get(group) or {}
        e = experimental["by_group"].get(group) or {}
        out[f"by_group.{group}"] = _diff_row(b, e)
    for comp in sorted(set(base["by_competition"]) & set(experimental["by_competition"])):
        out[f"by_comp.{comp}"] = _diff_row(base["by_competition"][comp],
                                           experimental["by_competition"][comp])
    for season in sorted(set(base["by_season"]) & set(experimental["by_season"])):
        out[f"by_season.{season}"] = _diff_row(base["by_season"][season],
                                               experimental["by_season"][season])
    if base_records is not None and exp_records is not None:
        deltas = paired_deltas(base_records, exp_records)
        out["paired_block_bootstrap"] = block_bootstrap(deltas)
    return out


def _diff_row(b: dict, e: dict) -> dict:
    row = {}
    for key in ("logloss", "brier", "accuracy", "coverage"):
        bv, ev = b.get(key), e.get(key)
        if bv is None or ev is None or bv != bv or ev != ev:
            row[key] = None
            continue
        row[key] = ev - bv          # raw delta，显示层才 round
    for sel in ("home", "draw", "away"):
        bc = (b.get("calibration") or {}).get(sel, {}).get("ece")
        ec = (e.get("calibration") or {}).get(sel, {}).get("ece")
        row[f"ece.{sel}"] = ec - bc if (bc is not None and ec is not None) else None
    return row


def render_table(rows: list[dict], nd: int = 6) -> str:
    """打印用表格（显示层格式化 ≥6 位小数；不触碰 raw 值）。"""
    header = ("name", "logloss", "brier", "acc", "ece_home", "ece_draw",
              "ece_away", "cov")
    lines = [f"{'name':<30}{'logloss':>12}{'brier':>11}{'acc':>10}"
             f"{'ece_h':>11}{'ece_d':>11}{'ece_a':>11}{'cov':>9}"]
    for r in rows:
        def fmt(v, w):
            if not isinstance(v, float):
                return f"{'':>{w}}"
            return f"{v:>{w}.{nd}f}"
        lines.append(
            f"{str(r['name']):<30}{fmt(r.get('logloss'), 12):>12}"
            f"{fmt(r.get('brier'), 11):>11}{fmt(r.get('accuracy'), 10):>10}"
            f"{fmt(r.get('ece_home'), 11):>11}{fmt(r.get('ece_draw'), 11):>11}"
            f"{fmt(r.get('ece_away'), 11):>11}{fmt(r.get('coverage'), 9):>9}")
    return "\n".join(lines)
