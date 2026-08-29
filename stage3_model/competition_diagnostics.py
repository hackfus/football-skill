"""
Competition Diagnostics — 赛事适用性与赛事簇验证（2026-08-16 第三阶段）

目标：TOP 联赛调出的 Champion 是否被无验证地部署到全部低级别赛事——
本模块不做模型重设计，只产出治理/诊断信息（不阻断 Candidate）：

A. 保持 Elo+Poisson 混合公式不变；只增加 model eligibility / competition
   diagnostics
B. 赛事簇（taxonomy）验证：Major top / Secondary / Low-tier / Women /
   Youth / Cup / Other——每簇 walk-forward 输出 sample size、logloss、
   Brier、accuracy、ECE、baseline 对比
C. 小样本 → INSUFFICIENT_SAMPLE（不误判 MODEL_BAD）
D. model_validation_status：
     VALIDATED          样本充足且 logloss 优于/不差于 baseline 参照
     WEAK_VALIDATION    样本充足但模型不优于 baseline（运行证据不足）
     INSUFFICIENT_SAMPLE 样本 < min_sample（不判定模型好坏）
     OUT_OF_DOMAIN      训练库无该赛事数据（如友谊赛/新建赛事）
   第一版只做治理与诊断（risk flag），不做 hard gate。

Taxonomy 关键词可配置（诊断分类，非阻断；按需扩充）。
"""
import json
import logging
import math
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# taxonomy 分类（优先级：cup → women → youth → secondary → low_tier → major_top）
CAT_CUP = "cup"
CAT_WOMEN = "women"
CAT_YOUTH = "youth"
CAT_SECONDARY = "secondary"
CAT_LOW_TIER = "low_tier"
CAT_MAJOR_TOP = "major_top"
CAT_OTHER = "other"

CATEGORY_ORDER = (CAT_CUP, CAT_WOMEN, CAT_YOUTH, CAT_SECONDARY,
                  CAT_LOW_TIER, CAT_MAJOR_TOP, CAT_OTHER)

# 可配置关键词（默认；taxonomy 配置可覆盖）
DEFAULT_TAXONOMY = {
    "women": ["女", "女子", "women", "ladies"],
    "youth": ["u19", "u21", "u23", "u18", "青年", "预备", "后备", "reserve",
              "youth"],
    "secondary": ["乙", "冠", "championship", "second"],
    "low_tier": ["丙", "丁", "业余", "third", "fourth", "amateur"],
    "major_top": ["超", "甲", "premier", "顶级"],
}


def classify_competition(competition_name: Optional[str], route: Optional[str],
                         taxonomy: Optional[dict] = None) -> str:
    """赛事簇分类（名称关键词 + route；诊断用，不阻断）。

    优先级：cup（route）→ women → youth → secondary → low_tier → major_top。
    关键词子串匹配为诊断语义（"乙"命中英乙/日职乙；"冠"命中英冠——
    欧冠等 cup 已被 route 先分流）。
    """
    name = str(competition_name or "").lower()
    if (route or "") == "cups":
        return CAT_CUP
    tax = taxonomy or DEFAULT_TAXONOMY
    for cat in (CAT_WOMEN, CAT_YOUTH, CAT_SECONDARY, CAT_LOW_TIER, CAT_MAJOR_TOP):
        for kw in tax.get(cat, []):
            if kw.lower() in name:
                return cat
    return CAT_OTHER


def _baseline_logloss(results: list[int]) -> float:
    """经验频率 baseline 的 logloss（模型参照，非可下注基准）。"""
    if not results:
        return float("nan")
    n = len(results)
    freq = [sum(1 for r in results if r == k) / n for k in range(3)]
    return -sum(math.log(max(freq[r], 1e-12)) for r in results) / n


def model_validation_status(n: int, model_ll: float, baseline_ll: float,
                            min_sample: int = 100,
                            weak_margin: float = 0.02) -> str:
    """赛事/簇验证状态：

      INSUFFICIENT_SAMPLE  n < min_sample（不判模型好坏）
      VALIDATED           model_ll ≤ baseline_ll + weak_margin（模型不劣于参照）
      WEAK_VALIDATION      模型比 baseline 差超过 weak_margin（运行证据不足）
    """
    if n < min_sample:
        return "INSUFFICIENT_SAMPLE"
    if model_ll <= baseline_ll + weak_margin:
        return "VALIDATED"
    return "WEAK_VALIDATION"


def validate_competitions(matches: list[dict], model_factory: Callable,
                          cfg: dict, min_sample: int = 100,
                          weak_margin: float = 0.02,
                          taxonomy: Optional[dict] = None) -> dict:
    """对比赛列表 walk-forward 并按赛事/赛事簇输出验证统计。

    model_factory：() -> 模型（fresh，walk-forward 从零训练）。
    matches：chronological 可乱序（内部排序，predict-before-update）。
    返回 {by_competition, by_category, summary}。
    """
    from .experiments.benchmark import walk_forward
    records = walk_forward(matches, model_factory())
    by_comp: dict[str, list[dict]] = {}
    for r in records:
        by_comp.setdefault(r["competition_id"], []).append(r)

    comp_out = {}
    for cid, recs in by_comp.items():
        preds = [r for r in recs if r["p_1x2"] is not None]
        n = len(preds)
        results = [r["result"] for r in preds]
        if n == 0:
            comp_out[cid] = {"n": 0, "status": "INSUFFICIENT_SAMPLE"}
            continue
        ll = -sum(math.log(max(p["p_1x2"][p["result"]], 1e-12))
                  for p in preds) / n
        br = sum(sum((p["p_1x2"][k] - (1 if k == p["result"] else 0)) ** 2
                     for k in range(3)) for p in preds) / n
        acc = sum(1 for p in preds
                  if max(range(3), key=lambda k: p["p_1x2"][k]) == p["result"]) / n
        base_ll = _baseline_logloss(results)
        comp_out[cid] = {
            "n": n,
            "logloss": round(ll, 6),
            "brier": round(br, 6),
            "accuracy": round(acc, 6),
            "baseline_logloss": round(base_ll, 6),
            "model_vs_baseline": round(ll - base_ll, 6),
            "status": model_validation_status(n, ll, base_ll, min_sample,
                                              weak_margin),
        }

    # 赛事簇聚合（taxonomy）
    cat_matches: dict[str, list[dict]] = {}
    for m in matches:
        cat = classify_competition(m.get("competition_name"), m.get("route"),
                                   taxonomy)
        cat_matches.setdefault(cat, []).append(m)
    cat_out = {}
    for cat in CATEGORY_ORDER:
        cat_recs = [r for r in records if r["competition_id"] in
                    {m["competition_id"] for m in cat_matches.get(cat, [])}]
        if not cat_recs:
            continue
        preds = [r for r in cat_recs if r["p_1x2"] is not None]
        n = len(preds)
        results = [r["result"] for r in preds]
        ll = -sum(math.log(max(p["p_1x2"][p["result"]], 1e-12))
                  for p in preds) / n if n else float("nan")
        br = sum(sum((p["p_1x2"][k] - (1 if k == p["result"] else 0)) ** 2
                     for k in range(3)) for p in preds) / n if n else float("nan")
        acc = sum(1 for p in preds
                  if max(range(3), key=lambda k: p["p_1x2"][k]) == p["result"]) / n \
            if n else 0.0
        base_ll = _baseline_logloss(results)
        cat_out[cat] = {
            "n": n,
            "competitions": len({r["competition_id"] for r in cat_recs}),
            "logloss": round(ll, 6),
            "brier": round(br, 6),
            "accuracy": round(acc, 6),
            "baseline_logloss": round(base_ll, 6),
            "model_vs_baseline": round(ll - base_ll, 6),
            "status": model_validation_status(n, ll, base_ll, min_sample,
                                              weak_margin),
        }
    return {
        "by_competition": comp_out,
        "by_category": cat_out,
        "summary": {
            "min_sample": min_sample,
            "weak_margin": weak_margin,
            "status_counts": dict(Counter(c["status"] for c in comp_out.values())),
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    }


def out_of_domain_check(training_matches: list[dict],
                        analysis_matches: list[dict]) -> dict:
    """训练库无数据的赛事 → OUT_OF_DOMAIN（如友谊赛/新建赛事）。"""
    trained = {str(m["competition_id"]) for m in training_matches}
    out = {}
    for m in analysis_matches:
        cid = str(m["competition_id"])
        if cid not in trained:
            out.setdefault(cid, {"competition_name": m.get("competition_name"),
                                 "status": "OUT_OF_DOMAIN"})
    return out


def save_diagnostics(result: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return p


def load_matches_from_db(training_db_path: str | Path) -> list[dict]:
    """训练库全量比赛（与 stage3 load_matches 同源字段）。"""
    from stage3_model.main import load_matches
    cfg = {"training_db_path": Path(training_db_path)}
    return load_matches(cfg)
