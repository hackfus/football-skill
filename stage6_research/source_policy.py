"""
来源级别判定与合法性检查（本地规则，不依赖 LLM 自评）

Source Tier（2026-08-16）：
  TIER 1  官方：club / league / FA / competition organizer（官方域名注册表）
  TIER 2  国家级/地区级主流可靠媒体、成熟体育媒体
  TIER 3  专业跟队媒体、长期可靠记者、专业地方体育媒体
  TIER 4  聚合站 / 球迷站 / 论坛 / 社媒 / 低可信转载——可用于发现线索，
          但**不能单独支持高置信事实**

- source_type（LLM 填原值）与 source_level/tier（本地域名判定）分离
- source tier 只是来源等级，**绝不等于 fact verified**（evidence_verified
  需要独立证据链，当前工具链不具备 → 恒 False）
- 语言不影响可信度：评级依据来源机构、官方性、专业性，与中英文无关

Domain 匹配安全：
- URL → host（urlparse），去 www./m. 前缀
- public suffix 剥离后按 registered domain 匹配（co.jp / com.br 等多段后缀）
- 匹配规则：host 精确相等 或 host 以 ".{domain}" 结尾（子域归主域），
  **绝不使用子串匹配**——防止 fake-official-example.com 命中 example.com

诊断（rejection_reason）：
  UNKNOWN_SOURCE          域名未注册
  LOW_TIER_ONLY           TIER 4 来源（可识别但不单独支持事实）
  DOMAIN_MISMATCH         无法解析出 host / 域名不匹配
  UNSUPPORTED_SOURCE_TYPE 空来源或无法归类
"""
import json
import logging
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# 项目根（基于模块位置，非 cwd——cron/非项目根运行也可靠加载）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "data" / "source_registry.json"

TIER_LEVEL = {
    1: "official",
    2: "media",
    3: "media",
    4: "social",
}

# 官方来源中文描述（非域名，如"俱乐部官网"）——TIER 1 官方
_OFFICIAL_KEYWORDS = ("官网", "俱乐部官方", "足协官网", "联赛官网")
# 中文主流媒体关键词（非域名）——TIER 2（国家级/成熟体育媒体）
_MEDIA_KEYWORDS_T2 = ("虎扑", "懂球帝", "直播吧", "腾讯体育", "新浪体育",
                      "网易体育", "新京报", "体坛周报", "搜狐体育")
# 中文专业媒体关键词——TIER 3（专业地方/跟队媒体）
_MEDIA_KEYWORDS_T3 = ("懂球帝",)


class SourceRegistry:
    """配置化来源注册表（data/source_registry.json）→ tier 判定。"""

    def __init__(self, registry_path=None):
        self._official = []
        self._media_t2 = []
        self._media_t3 = []
        self._social = []
        self._suffixes = []
        self._load(registry_path)

    def _load(self, registry_path) -> None:
        if not registry_path:
            return
        p = Path(registry_path)
        if not p.exists():
            logger.warning("source registry 不存在（%s）——默认 unknown", p)
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("source registry 解析失败（%s）: %s", p, e)
            return
        self._suffixes = sorted(
            (str(s).lower() for s in data.get("public_suffixes", [])),
            key=len, reverse=True)
        for bucket, tier in (("official", self._official),
                             ("media_tier2", self._media_t2),
                             ("media_tier3", self._media_t3)):
            tier.extend(self._collect(data.get("global_sources", {}).get(bucket, [])))
            for country in data.get("country_sources", {}).values():
                tier.extend(country.get(bucket, []))
            for comp in data.get("competition_sources", {}).values():
                tier.extend(comp.get(bucket, []))
        self._social = [str(s).lower() for s in data.get("social", [])]
        for bucket in (self._official, self._media_t2, self._media_t3):
            seen = set()
            bucket[:] = [d for d in bucket
                         if not (d.lower() in seen or seen.add(d.lower()))]
        logger.info("source registry 已加载: official %d, tier2 %d, tier3 %d, social %d",
                    len(self._official), len(self._media_t2),
                    len(self._media_t3), len(self._social))

    @staticmethod
    def _collect(items) -> list:
        return [str(i).lower().strip() for i in items if str(i).strip()]

    # ── 域名解析 ────────────────────────────────────────────

    def _registered_domain(self, host: str) -> str:
        """registered domain：剥离 public suffix（co.jp/com.br 等多段后缀）。"""
        parts = host.split(".")
        for suffix in self._suffixes:
            s_parts = suffix.split(".")
            if len(parts) > len(s_parts) and parts[-len(s_parts):] == s_parts:
                return ".".join(parts[-(len(s_parts) + 1):])
        return ".".join(parts[-2:]) if len(parts) >= 2 else host

    def _matches(self, host: str, registered: str, domain: str) -> bool:
        """host 精确相等，或 host 以 .{domain} 结尾（子域归主域）。"""
        d = domain.lower().rstrip(".")
        return host == d or host.endswith("." + d) or registered == d

    def classify(self, source: str):
        """返回 (tier, level, rejection_reason)。"""
        source = (source or "").strip()
        if not source:
            return None, "unknown", "UNSUPPORTED_SOURCE_TYPE"
        # 中文官方描述（非域名）：TIER 1 官方（如"俱乐部官网"）
        if any(kw in source for kw in _OFFICIAL_KEYWORDS):
            return 1, "official", None
        # 中文主流媒体（非域名）：TIER 2/3
        if any(kw in source for kw in _MEDIA_KEYWORDS_T2):
            return 2, "media", None
        if any(kw in source for kw in _MEDIA_KEYWORDS_T3):
            return 3, "media", None
        parsed = urlparse(source if "://" in source else "//" + source)
        host = (parsed.hostname or "").lower().rstrip(".")
        if not host:
            return None, "unknown", "DOMAIN_MISMATCH"
        for prefix in ("www.", "m.", "mobile."):
            if host.startswith(prefix):
                host = host[len(prefix):]
        registered = self._registered_domain(host)
        for tier, bucket in ((1, self._official), (2, self._media_t2),
                             (3, self._media_t3)):
            if any(self._matches(host, registered, d) for d in bucket):
                return tier, TIER_LEVEL[tier], None
        if any(self._matches(host, registered, d) for d in self._social):
            return 4, "social", "LOW_TIER_ONLY"
        return None, "unknown", "UNKNOWN_SOURCE"


_default_registry = None


def get_registry(registry_path=None) -> SourceRegistry:
    global _default_registry
    if registry_path is not None:
        return SourceRegistry(registry_path)
    if _default_registry is None:
        _default_registry = SourceRegistry(DEFAULT_REGISTRY_PATH)
    return _default_registry


def judge_source_level(source: str, source_type: str,
                       registry=None):
    """
    本地判定来源级别与合法性（2026-08-16 tier 化）。

    返回 (source_level, recognized, detail)：
      - source_level：official / media / social / unknown
      - recognized：域名被注册表识别（attribution；TIER 4 也算可识别，
        但不可单独支持事实——由 ingest 的 has_intel 判定收紧）
      - detail：source_recognized / source_tier / source_type_valid /
        evidence_verified / verification / rejection_reason
    """
    reg = registry or get_registry()
    tier, level, reason = reg.classify(source)
    recognized = tier is not None
    if not recognized:
        type_valid = False
    else:
        claimed = (source_type or "").lower()
        type_valid = (claimed == level) or (claimed == "unknown")
    return level, recognized, {
        "source_recognized": recognized,
        "source_tier": tier,
        "source_type_valid": type_valid,
        "evidence_verified": False,
        "verification": "ATTRIBUTED" if recognized else "UNVERIFIED",
        "rejection_reason": reason,
    }
