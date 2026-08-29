"""
Ledger 性能回归测试：写入复杂度必须近似 O(N)，禁止回退到 O(N²)。

原理：O(N) 写入下 T(10k) ≈ 10 × T(1k)；O(N²) 下 T(10k) ≈ 100 × T(1k)。
阈值取 25（约 2.5 倍噪声余量）——旧实现（append 每次全文件扫描）在
10k 条时比值约 100，会被明确拦下；新实现实测约 10。

不设绝对耗时断言，只检测复杂度趋势，避免依赖机器性能。
"""
import time

from stage7_decision.ledger import Ledger

_SIZES = (1000, 5000, 10000)
# 线性期望比值 T(5k)/T(1k)≈5、T(10k)/T(1k)≈10；给 2~2.5 倍噪声余量
_RATIO_5K_MAX = 12
_RATIO_10K_MAX = 25


def _payload(i):
    """接近生产 record 的大小（含 reasons / quote_snapshot），避免小行掩盖 IO。"""
    return {
        "match_id": f"match-{i:06d}",
        "league_name": "测试联赛名称",
        "home_team": "主队名称", "away_team": "客队名称",
        "market_type": "1x2", "selection": "home",
        "decision": "CANDIDATE",
        "reasons": ["reason_a", "reason_b", "reason_c"],
        "ev": 0.15, "edge_pp": 5.0, "p_model": 0.55,
        "quote_snapshot": {"bookmaker": "36*", "odds": 2.2, "water": None,
                           "timestamp": "2026-08-15 12:00:00", "line": None},
        "research_gap": False, "key_risks": [],
    }


def _time(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def _assert_linear(name: str, times: list[float]) -> None:
    t1k = times[0]
    for size, t, cap in zip(_SIZES[1:], times[1:], (_RATIO_5K_MAX, _RATIO_10K_MAX)):
        ratio = t / t1k if t1k > 0 else float("inf")
        expected = size / _SIZES[0]
        assert ratio < cap, (
            f"{name}: T({size})/T({_SIZES[0]}) = {ratio:.1f}（线性期望 ≈{expected}，"
            f"上限 {cap}）→ 疑似 O(N²) 回退")


def test_append_many_scales_linearly(tmp_path):
    """批量写主路径：1000 / 5000 / 10000 条，耗时近似线性。"""
    times = []
    for n in _SIZES:
        path = tmp_path / f"many_{n}.jsonl"
        times.append(_time(lambda n=n: Ledger(path).append_many(
            [_payload(i) for i in range(n)])))
    _assert_linear("append_many", times)


def test_append_scales_linearly(tmp_path):
    """单条 append 兼容路径同样必须 O(N)——旧实现在此路径为 O(N²)。"""
    times = []
    for n in _SIZES:
        path = tmp_path / f"one_{n}.jsonl"
        ledger = Ledger(path)
        times.append(_time(lambda ledger=ledger, n=n: [
            ledger.append(_payload(i)) for i in range(n)]))
    _assert_linear("append", times)
