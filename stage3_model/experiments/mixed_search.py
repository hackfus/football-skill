"""
Mixed Elo / New Poisson weight search（Stage 11，2026-08-16）

在冻结的 production Elo + Stage10 候选 Poisson（HL12_FIXED_MASS10）之上，
用项目既有预定义 weight grid（cfg.backtest.weight_grid_step=0.1 →
[0.0, 0.1, ..., 1.0]）搜索 w_elo。grid 运行前固定，运行后不得修改。

混合定义（与 validate.py / model_engine 同一语义）：
  P_mix = w_elo·P_elo + (1−w_elo)·P_poisson_new     （双方概率和均为 1 → 混合和=1）

selection / validation 分离（复用项目已修复的 backtest/validate split）：
  development = 每联赛赛季序 ordered[-(seasons+holdout):-holdout]
                （backtest 窗口，最新 holdout 赛季排除）
  validation  = 每联赛最新 holdout 赛季（validate holdout）
  权重只在 development 上选择；validation 只用冻结权重评价一次。

选择指标优先级：LogLoss > Brier > ECE > accuracy（禁止按 accuracy 选 winner）。
"""
import math
from typing import Optional

from ..elo import EloModel
from ..poisson import PoissonModel


# ── 混合 walk-forward（predict-before-update，与 benchmark 同时序） ──

def mixed_walk_forward(matches: list[dict], elo: EloModel, pois: PoissonModel,
                       weight_elo: float = 0.5) -> list[dict]:
    """逐场 predict（Elo 与 Poisson 各自状态）→ 混合 → 记录 → 更新两模型。

    返回 records：p_elo / p_poi / p_mix（+ match 字段，供任意权重重算）。
    覆盖率语义与 model_engine 一致：Poisson 无数据时 p_mix = p_elo（elo_only）。
    """
    stream = sorted(matches, key=lambda m: (m["time"], m.get("match_key") or ""))
    records = []
    for m in stream:
        comp = str(m["competition_id"])
        h, a = m["home_team_id"], m["away_team_id"]
        neutral = bool(m.get("is_neutral"))
        p_elo = elo.predict(h, a, neutral)
        lam = pois.lambdas(comp, h, a, neutral)
        p_poi = None
        if lam and lam[0] is not None:
            p_poi = pois.probs(comp, h, a, neutral)["p_1x2"]
        if p_poi is not None:
            p_mix = tuple(weight_elo * p_elo[k] + (1 - weight_elo) * p_poi[k]
                          for k in range(3))
        else:
            p_mix = tuple(p_elo)          # elo_only 兜底（同 model_engine）
        records.append({
            "match_key": m.get("match_key"),
            "time": m["time"],
            "competition_id": comp,
            "competition_name": m.get("competition_name"),
            "season": m.get("season"),
            "route": m.get("route"),
            "result": m["result"],
            "lam_home": lam[0] if lam and lam[0] is not None else None,
            "lam_away": lam[1] if lam and lam[1] is not None else None,
            "p_elo": list(p_elo),
            "p_poi": list(p_poi) if p_poi else None,
            "p_mix": list(p_mix),
        })
        elo.update(h, a, m["result"], m["time"], neutral)
        pois.fit([m])
    return records


def mixed_probabilities(rec: dict, w_elo: float) -> Optional[list[float]]:
    """任意权重下该场混合概率（与 P_mix 定义一致；Poisson 缺失 → Elo-only）。"""
    p_poi = rec.get("p_poi")
    if p_poi is None:
        return list(rec["p_elo"])
    return [w_elo * rec["p_elo"][k] + (1 - w_elo) * p_poi[k] for k in range(3)]


# ── dev/val split（复用 backtest/validate 语义） ────────────

def split_dev_val(matches: list[dict], seasons: int = 4,
                  holdout: int = 1) -> tuple[list[dict], list[dict]]:
    """按联赛赛季序切 development / validation（与 backtest/validate 一致）。

    dev = ordered[-(seasons+holdout):-holdout]（backtest 窗口）；
    val = ordered[-holdout:]（validate holdout，最新赛季）。
    """
    by_comp: dict[str, set] = {}
    for m in matches:
        by_comp.setdefault(m["competition_id"], set()).add(m["season"])
    dev_seasons: dict[str, set] = {}
    val_seasons: dict[str, set] = {}
    for cid, ss in by_comp.items():
        ordered = sorted(ss)
        if holdout and len(ordered) <= holdout:
            continue                      # 赛季不足：全部留给 validation，无 dev
        val_seasons[cid] = set(ordered[-holdout:])
        dev_seasons[cid] = set(ordered[-(seasons + holdout):-holdout])
    dev = [m for m in matches
           if m["season"] in dev_seasons.get(m["competition_id"], set())]
    val = [m for m in matches
           if m["season"] in val_seasons.get(m["competition_id"], set())]
    return dev, val


# ── 指标（raw） ─────────────────────────────────────────────

def _ll(p: list[float], result: int) -> float:
    return -math.log(max(p[result], 1e-12))


def _br(p: list[float], result: int) -> float:
    y = [0.0, 0.0, 0.0]
    y[result] = 1.0
    return sum((p[k] - y[k]) ** 2 for k in range(3))


def loss_rows(records: list[dict], w_elo: float) -> list[dict]:
    """每场 (match_key, block, logloss, brier) at 指定权重（paired bootstrap 用）。

    只含两模型都有预测（p_poi 非 None）的场次——单模型对比的口径一致。
    """
    rows = []
    for r in records:
        p_poi = r.get("p_poi")
        if p_poi is None:
            continue
        if w_elo == 1.0:
            p = list(p_poi)
        elif w_elo == 0.0:
            p = list(r["p_elo"])
        else:
            p = [w_elo * r["p_elo"][k] + (1 - w_elo) * p_poi[k] for k in range(3)]
        rows.append({"match_key": r["match_key"] or r["time"],
                     "block": f"{r['competition_id']}|{r.get('season') or ''}",
                     "logloss": _ll(p, r["result"]),
                     "brier": _br(p, r["result"])})
    return rows


def paired_bootstrap(base_rows: list[dict], exp_rows: list[dict],
                     n_iter: int = 2000, seed: int = 42) -> dict:
    """对两模型的逐场 loss rows 做 paired block bootstrap（competition-season）。"""
    assert len(base_rows) == len(exp_rows), "paired rows 数量不一致"
    deltas = [{"match_key": b["match_key"], "block": b["block"],
               "d_logloss": e["logloss"] - b["logloss"],
               "d_brier": e["brier"] - b["brier"]}
              for b, e in zip(base_rows, exp_rows)]
    from .benchmark import block_bootstrap
    return block_bootstrap(deltas, n_iter=n_iter, seed=seed)


def weight_metrics(records: list[dict], w_elo: float) -> dict:
    """给定权重下的整体指标（LogLoss/Brier/accuracy/ECE/coverage）。"""
    preds = []
    for rec in records:
        p = mixed_probabilities(rec, w_elo)
        if p is None:
            continue
        preds.append((p, rec["result"]))
    if not preds:
        return {"n": 0, "coverage": 0.0, "logloss": None, "brier": None,
                "accuracy": None, "ece": None}
    n = len(preds)
    ll = sum(_ll(p, r) for p, r in preds) / n
    br = sum(_br(p, r) for p, r in preds) / n
    acc = sum(1 for p, r in preds if max(range(3), key=lambda k: p[k]) == r) / n
    ece = {}
    for k, name in enumerate(("home", "draw", "away")):
        bins = [[] for _ in range(10)]
        for p, r in preds:
            bins[min(9, int(p[k] * 10))].append((p[k], 1.0 if r == k else 0.0))
        e = 0.0
        for items in bins:
            if not items:
                continue
            e += len(items) / n * abs(sum(x[0] for x in items) / len(items)
                                      - sum(x[1] for x in items) / len(items))
        ece[name] = e
    return {"n": n, "coverage": round(n / len(records), 6),
            "logloss": ll, "brier": br, "accuracy": acc, "ece": ece}


def weight_grid(cfg: dict) -> list[float]:
    """项目既有预定义 grid：0.0 → 1.0，步长 weight_grid_step（运行前固定）。"""
    step = float(cfg["backtest"]["weight_grid_step"])
    n = int(round(1.0 / step)) + 1
    return [round(i * step, 6) for i in range(n)]


def select_weight(records: list[dict], grid: list[float]) -> tuple[float, dict]:
    """在 development 记录上选择权重（LogLoss 优先，Brier→ECE 决胜）。

    返回 (best_w, table)；table 为每个权重的指标。
    """
    table = {}
    for w in grid:
        m = weight_metrics(records, w)
        table[w] = m

    def _key(w):
        m = table[w]
        ece = m.get("ece") or {}
        return (m["logloss"] if m["logloss"] is not None else float("inf"),
                m["brier"] if m["brier"] is not None else float("inf"),
                sum(ece.values()) if ece else float("inf"))

    best = min(table, key=_key)
    return best, table


def freeze_evaluate(records: list[dict], w_elo: float) -> dict:
    """validation 上冻结权重评价一次（不再调整）。"""
    return weight_metrics(records, w_elo)


# ── Elo / Poisson 互补性 ────────────────────────────────────

def complementarity(records: list[dict]) -> dict:
    """Elo vs Poisson 预测相关 + 每场 loss 相关（diversification 诊断）。"""
    pairs = [(r["p_elo"], r["p_poi"], r["result"]) for r in records
             if r["p_poi"] is not None]
    if len(pairs) < 3:
        return {"n": len(pairs), "note": "样本不足"}

    def _corr(xs, ys):
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else None

    class_corr = {}
    loss_elo = []
    loss_poi = []
    for p_elo, p_poi, r in pairs:
        loss_elo.append(_ll(p_elo, r))
        loss_poi.append(_ll(p_poi, r))
        for k, name in enumerate(("home", "draw", "away")):
            class_corr.setdefault(name, ([], []))
            class_corr[name][0].append(p_elo[k])
            class_corr[name][1].append(p_poi[k])

    def _rc(xs, ys):
        v = _corr(xs, ys)
        return round(v, 4) if v is not None else None

    return {
        "n": len(pairs),
        "p_class_corr": {k: _rc(x, y) for k, (x, y) in class_corr.items()},
        "loss_corr": _rc(loss_elo, loss_poi),
        "mean_loss_elo": round(sum(loss_elo) / len(loss_elo), 6),
        "mean_loss_poi": round(sum(loss_poi) / len(loss_poi), 6),
        "elo_better_share": round(
            sum(1 for a, b in zip(loss_elo, loss_poi) if a < b) / len(loss_elo), 4),
    }
