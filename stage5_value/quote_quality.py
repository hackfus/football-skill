"""
Quote Quality Gate（2026-08-16，第二阶段）— Stage 5 报价质量判定

目的：异常报价（孤高赔率/跨书商 outlier/未知低质平台）即使产生高 EV
也不能无条件进入正式候选。模型仍是最终决策主体——质量门只拦截"报价本身
不可信"，不干预模型概率。

A1. Bookmaker 质量分级（轻量配置驱动，不硬编码平台名）：
    tier 表在 stage5_value/bookmaker_tiers.json（tier1/2/3）；未列出 → unknown。
    匹配顺序：company_id 精确 → company_name 归一化精确（full→half width）。

A2. Cross-book Outlier（robust）：
    同一 (match, market, selection, line) 的报价价格（1x2=odds；AH/OU=water），
    用 median + MAD 判定：
      rel_dev = |price − median| / median
      z_mad   = |price − median| / max(MAD, 1e-9)
    outlier = rel_dev > rel_dev_threshold 且 (MAD==0 或 z_mad > mad_k)
    （MAD==0 时只用相对偏离；不采用简单均值——单家异常会拉偏均值）

A3. 孤立报价保护：
    同一合同有效报价数 support_n==1 且 bookmaker tier 为 unknown/tier3
    → isolated（不进入正式候选）；tier1/2 单家报价可信，允许。
"""
import json
import logging
import statistics
from pathlib import Path
from typing import Optional

import sys as _sys
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))
from project_config import (QUOTE_OUTLIER_REL_DEV, QUOTE_OUTLIER_MAD_K,  # noqa: E402
                            MIN_SUPPORT_FOR_UNKNOWN_TIER)

logger = logging.getLogger(__name__)

TIER1, TIER2, TIER3, TIER_UNKNOWN = 1, 2, 3, 4


def _norm_name(value: Optional[str]) -> str:
    if not value:
        return ""
    out = []
    for ch in str(value).strip():
        code = ord(ch)
        if code == 0x3000:
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out).strip()


class BookmakerTierResolver:
    """Bookmaker 质量分级（配置驱动：stage5_value/bookmaker_tiers.json）。"""

    def __init__(self, tiers_path: Optional[str | Path] = None):
        self._tiers: dict[str, set[str]] = {}
        self._load(tiers_path)

    def _load(self, tiers_path: Optional[str | Path]) -> None:
        path = Path(tiers_path) if tiers_path else \
            Path(__file__).resolve().parent / "bookmaker_tiers.json"
        if not path.exists():
            logger.warning("bookmaker_tiers.json 不存在（%s）→ 全部 unknown", path)
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("bookmaker_tiers.json 解析失败（%s）→ 全部 unknown", e)
            return
        for key, names in data.items():
            if key.startswith("tier"):
                self._tiers[key] = {_norm_name(n) for n in (names or []) if n}

    def tier_of(self, company_id: Optional[str],
                company_name: Optional[str]) -> int:
        """返回 1/2/3/4(unknown)。company_id 精确优先，其次名称归一化精确。"""
        cid = _norm_name(company_id)
        name = _norm_name(company_name)
        for tier, names in (("tier1", self._tiers.get("tier1", set())),
                            ("tier2", self._tiers.get("tier2", set())),
                            ("tier3", self._tiers.get("tier3", set()))):
            if cid and cid in names:
                return {"tier1": 1, "tier2": 2, "tier3": 3}[tier]
            if name and name in names:
                return {"tier1": 1, "tier2": 2, "tier3": 3}[tier]
        return TIER_UNKNOWN

    def tier_name(self, tier: int) -> str:
        return {1: "tier1", 2: "tier2", 3: "tier3", 4: "unknown"}[tier]


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def is_outlier(price: float, prices: list[float],
               rel_dev_threshold: float = QUOTE_OUTLIER_REL_DEV,
               mad_k: float = QUOTE_OUTLIER_MAD_K) -> bool:
    """Cross-book outlier（median + MAD，robust）。

    样本 <3 → 无法判定（孤立保护由 isolated 规则处理）→ False。
    """
    prices = [float(p) for p in prices if p and p > 0]
    if len(prices) < 3:
        return False
    med = _median(prices)
    if med <= 0:
        return False
    rel_dev = abs(float(price) - med) / med
    if rel_dev <= rel_dev_threshold:
        return False
    mad = _median([abs(float(p) - med) for p in prices])
    if mad <= 1e-9:
        return True            # 其余报价高度一致（MAD≈0）→ 相对偏离即异常
    return (abs(float(price) - med) / mad) > mad_k


def support_ok(tier: int, support_n: int,
               min_support: int = MIN_SUPPORT_FOR_UNKNOWN_TIER) -> bool:
    """孤立报价保护：tier1/2 单家可信；tier3/unknown 需 ≥min_support 家。"""
    if tier in (TIER1, TIER2):
        return True
    return support_n >= min_support
