"""
Backtest — 无泄漏滚动回测 + weight_elo/weight_poisson 自动搜索

- 从头模拟：逐场按时间序更新 Elo rating 与 Poisson 滚动窗口，
  每场只用"当时已知信息"预测（严格无未来泄漏）
- 范围：默认最近 N 个完整赛季（之前赛季作热身，不输出预测记录）
- 指标：accuracy / Brier / log loss（1X2）
- 权重搜索：w_elo ∈ {0, 0.1, …, 1}，P_mix = w×P_elo + (1-w)×P_poisson，
  选 log loss 最优 w*（只在两种概率都齐全的场次上比较）

输出：output/<ts>/backtest.jsonl + backtest_summary.json
"""
import json
import logging
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

from .elo import EloModel
from .poisson import PoissonModel

logger = logging.getLogger(__name__)

_EPS = 1e-9


def _clip(p: float) -> float:
    return min(max(p, _EPS), 1.0 - _EPS)


def logloss(records: list[dict]) -> float:
    """records: [{p: (ph,pd,pa), result: 0/1/2}] → 平均 log loss。"""
    if not records:
        return float("nan")
    total = 0.0
    for r in records:
        total += -math.log(_clip(r["p"][r["result"]]))
    return total / len(records)


def accuracy(records: list[dict]) -> float:
    if not records:
        return float("nan")
    hits = sum(1 for r in records if r["p"].index(max(r["p"])) == r["result"])
    return hits / len(records)


def brier(records: list[dict]) -> float:
    if not records:
        return float("nan")
    total = 0.0
    for r in records:
        p = r["p"]
        total += sum((p[k] - (1.0 if r["result"] == k else 0.0)) ** 2 for k in range(3))
    return total / len(records)


def search_weight(elo_records: list[dict], poi_records: list[dict],
                  step: float = 0.1) -> dict:
    """
    权重搜索。两列表长度一致（同一批场次），每场 p_elo / p_poi 分别给出。
    返回 {w_elo: 最优, logloss_by_w: {w: logloss}, best_metrics: {...}}
    """
    best_w, best_ll = 0.0, float("inf")
    table: dict[str, float] = {}
    n = len(elo_records)
    for i in range(int(round(1.0 / step)) + 1):
        w = round(i * step, 2)
        mixed = []
        for j in range(n):
            p = (w * elo_records[j]["p"][k] + (1 - w) * poi_records[j]["p"][k]
                 for k in range(3))
            mixed.append({"p": tuple(_clip(x) for x in p), "result": elo_records[j]["result"]})
        ll = logloss(mixed)
        table[str(w)] = round(ll, 6)
        if ll < best_ll:
            best_ll, best_w = ll, w
    best_records = []
    for j in range(n):
        p = (best_w * elo_records[j]["p"][k] + (1 - best_w) * poi_records[j]["p"][k]
             for k in range(3))
        best_records.append({"p": tuple(_clip(x) for x in p),
                             "result": elo_records[j]["result"]})
    return {"w_elo": best_w, "logloss_by_w": table,
            "best": {"logloss": round(logloss(best_records), 6),
                     "accuracy": round(accuracy(best_records), 4),
                     "brier": round(brier(best_records), 6)}}


def run_backtest(cfg: dict, matches: list[dict], seasons: Optional[int] = None,
                 competitions: Optional[list[str]] = None) -> dict:
    """
    无泄漏滚动回测。

    matches：全部比赛（含热身），需已按 (time, match_key) 排序；
    competitions 非空 → 只回测这些联赛；
    最近 seasons 个完整赛季为回测窗口（其余为热身）。
    """
    seasons = seasons or int(cfg["backtest"]["seasons"])
    step = float(cfg["backtest"]["weight_grid_step"])
    # 窗口排除最新 N 个赛季（留给 validate 作 untouched holdout，防调参泄漏）
    holdout_n = int(cfg["backtest"].get("exclude_latest_seasons", 1))

    if not matches:
        raise ValueError("回测数据为空（请先运行 --prep 构建训练库）")

    if competitions is not None:
        comp_set = set(competitions)
        matches = [m for m in matches if m["competition_id"] in comp_set]

    # 按 competition 分组取窗口：每个联赛的最近 seasons 个完整赛季
    # （排除最新 holdout_n 个），避免"2025/2026 与 2024-2025"全局字符串混排
    by_comp: dict[str, set] = {}
    for m in matches:
        by_comp.setdefault(m["competition_id"], set()).add(m["season"])
    # 窗口元素为 (competition_id, season) 元组：不同联赛的同名字符串
    # （如都是 "2024/2025"）不是同一赛季，用组合键避免跨联赛串窗
    window: set[tuple[str, str]] = set()
    for cid, ss in by_comp.items():
        ordered = sorted(ss)
        if holdout_n:
            if len(ordered) <= holdout_n:
                continue  # 赛季不足：全部留给 holdout，无回测窗口
            keep = ordered[-(seasons + holdout_n):-holdout_n]
        else:
            keep = ordered[-seasons:]
        window |= {(cid, s) for s in keep}
    logger.info("回测窗口赛季: %s（排除最新 %d 赛季作 validation holdout）",
                {cid: sorted({s for (c, s) in window if c == cid}) for cid in by_comp},
                holdout_n)

    # 模型初始化与 Production/Validation 完全一致（统一 factory）：
    # draw_base=None → dynamic（draw_fixed=False，随真实赛果滚动学习）；
    # 绝不在 backtest 手工计算 numeric draw_base 后传入（会导致 fixed 行为）。
    # 热身期（窗口前比赛）仍通过下方 walk-forward 循环进入模型状态。
    from .model_factory import build_elo_model, build_poisson_model
    elo = build_elo_model(cfg)
    pois = build_poisson_model(cfg)

    elo_records: list[dict] = []   # 两种概率都齐全的场次（供权重搜索）
    poi_records: list[dict] = []
    all_records: list[dict] = []   # 全部预测记录
    by_comp: dict[str, dict] = {}

    for m in matches:
        p_elo = elo.predict(m["home_team_id"], m["away_team_id"], bool(m.get("is_neutral")))
        p_poi = None
        poi_probs = pois.probs(m["competition_id"], m["home_team_id"],
                               m["away_team_id"], bool(m.get("is_neutral")))
        if poi_probs is not None:
            p_poi = poi_probs["p_1x2"]

        # 只用窗口内场次出预测记录（热身场次只更新模型）
        if (m["competition_id"], m["season"]) in window:
            rec = {
                "time": m["time"], "season": m["season"],
                "competition_id": m["competition_id"],
                "home_team_id": m["home_team_id"], "away_team_id": m["away_team_id"],
                "result": m["result"], "home_score": m["home_score"],
                "away_score": m["away_score"],
                "p_elo": tuple(round(x, 6) for x in p_elo),
                "p_poi": tuple(round(x, 6) for x in p_poi) if p_poi else None,
                "sources": "both" if p_poi else "elo_only",
            }
            all_records.append(rec)
            if p_poi:
                elo_records.append({"p": p_elo, "result": m["result"]})
                poi_records.append({"p": p_poi, "result": m["result"]})
            by_comp.setdefault(m["competition_id"], []).append(rec)

        # 更新模型（用该场赛果）
        elo.update(m["home_team_id"], m["away_team_id"], m["result"],
                   m["time"], bool(m.get("is_neutral")))
        pois.fit([m])

    # 权重搜索
    weight_result = search_weight(elo_records, poi_records, step)

    # 汇总指标（Elo 永远可预测，每场都有 p_elo）
    def _metrics(records):
        if not records:
            return None
        normalized = [{"p": r["p_elo"], "result": r["result"]} for r in records]
        return {"n": len(normalized),
                "logloss": round(logloss(normalized), 6),
                "accuracy": round(accuracy(normalized), 4),
                "brier": round(brier(normalized), 6)}

    summary = {
        "w_elo_optimal": weight_result["w_elo"],
        "logloss_by_w": weight_result["logloss_by_w"],
        "mixed_best": weight_result["best"],
        "elo_only": _metrics([r for r in all_records if r["sources"] == "elo_only"]),
        "n_matches": len(all_records),
        "n_both": len(elo_records),
        "n_elo_only": sum(1 for r in all_records if r["sources"] == "elo_only"),
        "seasons_window": sorted({f"{c}:{s}" for (c, s) in window}),
        "by_competition": {cid: _metrics(recs) for cid, recs in by_comp.items()},
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return {"summary": summary, "records": all_records}


def save_backtest(result: dict, output_dir: str | Path) -> dict:
    """写 backtest.jsonl + backtest_summary.json，返回路径字典。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "backtest.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in result["records"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary_path = out / "backtest_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, ensure_ascii=False, indent=2)
    logger.info("回测输出: %s（%d 场预测记录）", out, len(result["records"]))
    return {"output_dir": str(out), "jsonl": str(jsonl_path),
            "summary": str(summary_path)}
