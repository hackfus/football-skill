"""Immutable Forward Ledger 测试：append-only、哈希链、篡改检测、批量写、并发安全。"""
import json
import threading

import pytest

from stage7_decision.ledger import Ledger, LedgerError, _line_hash


def _payload(**kw):
    return {"match_id": "1001", "market_type": "1x2", "selection": "home",
            "decision": "CANDIDATE", "reasons": [], "ev": 0.15, **kw}


def _write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_append_and_load(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    r1 = ledger.append(_payload())
    r2 = ledger.append(_payload(match_id="1002"))
    assert r1["seq"] == 1 and r2["seq"] == 2
    assert r1["prev_hash"] == "0" * 64
    assert r2["prev_hash"] == r1["hash"]
    assert r1["hash"] != r2["hash"]
    rows = ledger.load()
    assert [r["seq"] for r in rows] == [1, 2]


def test_verify_empty_and_valid(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    assert ledger.verify() == (True, None)
    ledger.append(_payload())
    ledger.append(_payload(match_id="1002"))
    assert ledger.verify() == (True, None)


def test_verify_detects_tamper(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(_payload())
    ledger.append(_payload(match_id="1002"))
    # 篡改第一行内容（不重算 hash）→ 链断裂
    rows = ledger.load()
    rows[0]["decision"] = "BETTABLE"
    with open(ledger.path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok, broken_at = ledger.verify()
    assert ok is False
    assert broken_at == 1


def test_verify_detects_tamper_middle_line(tmp_path):
    """篡改中间行 → 该行与其后所有行断裂。"""
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for i in range(4):
        ledger.append(_payload(match_id=f"10{i}"))
    rows = ledger.load()
    rows[2]["ev"] = 99.9  # 篡改第 3 行
    with open(ledger.path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok, broken_at = ledger.verify()
    assert ok is False
    assert broken_at == 3


def test_verify_detects_removed_line(tmp_path):
    """删除中间行 → 后续 prev_hash 断裂。"""
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for i in range(3):
        ledger.append(_payload(match_id=f"10{i}"))
    rows = ledger.load()
    del rows[1]  # 删除第 2 行
    with open(ledger.path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok, broken_at = ledger.verify()
    assert ok is False
    assert broken_at == 2


def test_hash_is_deterministic():
    h1 = _line_hash("0" * 64, {"a": 1, "b": "x"})
    h2 = _line_hash("0" * 64, {"b": "x", "a": 1})  # 键序无关
    assert h1 == h2


# ── B. 已有 ledger 后继续追加（新实例初始化只扫描一次） ──

def test_append_continues_existing_ledger(tmp_path):
    path = tmp_path / "ledger.jsonl"
    l1 = Ledger(path)
    r1 = l1.append(_payload(match_id="1"))
    r2 = l1.append(_payload(match_id="2"))

    # 新实例打开同一文件，必须从内存状态续写（不重扫文件定位尾部）
    l2 = Ledger(path)
    assert (l2.last_seq, l2.last_hash) == (2, r2["hash"])
    r3 = l2.append(_payload(match_id="3"))
    assert r3["seq"] == 3
    assert r3["prev_hash"] == r2["hash"]
    assert l2.verify() == (True, None)
    assert [r["seq"] for r in l2.load()] == [1, 2, 3]


def test_append_empty_ledger(tmp_path):
    """A. 空 ledger 写入：首条 seq=1、prev_hash=genesis。"""
    ledger = Ledger(tmp_path / "ledger.jsonl")
    assert (ledger.last_seq, ledger.last_hash) == (0, "0" * 64)
    r = ledger.append(_payload())
    assert r["seq"] == 1
    assert r["prev_hash"] == "0" * 64
    assert ledger.verify() == (True, None)


# ── C. append_many 批量写 ──────────────────────────────

def test_append_many_chain_and_seq(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    rows = ledger.append_many([_payload(match_id=f"m{i}") for i in range(5)])
    assert [r["seq"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["prev_hash"] == "0" * 64
    for prev, cur in zip(rows, rows[1:]):
        assert cur["prev_hash"] == prev["hash"]      # 批量内逐条连链
    assert ledger.last_seq == 5
    assert ledger.verify() == (True, None)
    # 批量写之后可继续单条 append 混合写入
    r = ledger.append(_payload(match_id="m5"))
    assert r["seq"] == 6
    assert r["prev_hash"] == rows[-1]["hash"]
    assert ledger.verify() == (True, None)


def test_append_many_empty_is_noop(tmp_path):
    path = tmp_path / "ledger.jsonl"
    assert Ledger(path).append_many([]) == []
    assert not path.exists()          # 空批量不创建文件


def test_append_many_multiple_batches(tmp_path):
    """多批 append_many + 尾部续写：seq/链始终连续。"""
    ledger = Ledger(tmp_path / "ledger.jsonl")
    b1 = ledger.append_many([_payload(match_id=f"a{i}") for i in range(3)])
    b2 = ledger.append_many([_payload(match_id=f"b{i}") for i in range(4)])
    assert b2[0]["seq"] == 4
    assert b2[0]["prev_hash"] == b1[-1]["hash"]
    ok, broken = ledger.verify()
    assert ok, f"链断裂于 {broken}"


def test_append_many_iterable_input(tmp_path):
    rows = Ledger(tmp_path / "ledger.jsonl").append_many(
        (_payload(match_id=f"g{i}") for i in range(3)))
    assert [r["seq"] for r in rows] == [1, 2, 3]


# ── verify 加强：H. duplicate seq / gap / 损坏 JSON / 截断 / 非法记录 ──

def test_verify_detects_duplicate_seq(tmp_path):
    """H. 两条同 seq 记录（各自 hash 正确）→ duplicate_seq。"""
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    r1 = ledger.append(_payload(match_id="a"))
    ledger.append(_payload(match_id="b"))
    dup = dict(r1)                                   # 复制 seq=1 的记录
    dup["decision_id"] = "x" * 12
    dup["hash"] = _line_hash(r1["prev_hash"], dup)   # 重算 hash，单独暴露 seq 重复
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dup, ensure_ascii=False) + "\n")
    report = ledger.verify_report()
    assert report["ok"] is False
    assert report["reason"] == "duplicate_seq"
    assert report["broken_at"] == 3


def test_verify_detects_seq_gap(tmp_path):
    """seq 跳号（1→3，缺 2）→ seq_gap。"""
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    r1 = ledger.append(_payload(match_id="a"))
    r2 = ledger.append(_payload(match_id="b"))
    row3 = dict(r2)
    row3["seq"] = 3
    row3["prev_hash"] = r1["hash"]
    row3["hash"] = _line_hash(r1["hash"], row3)      # 链正确，只暴露 gap
    _write_rows(path, [r1, row3])
    report = Ledger(path).verify_report()
    assert report["ok"] is False
    assert report["reason"] == "seq_gap"
    assert report["broken_at"] == 2


def test_verify_detects_seq_not_starting_at_1(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    r1 = ledger.append(_payload(match_id="a"))
    r2 = ledger.append(_payload(match_id="b"))
    row2 = dict(r2)
    row2["seq"] = 5
    row2["prev_hash"] = r1["hash"]
    row2["hash"] = _line_hash(r1["hash"], row2)
    _write_rows(path, [r1, row2])
    report = Ledger(path).verify_report()
    assert report["ok"] is False
    assert report["reason"] == "seq_gap"
    assert report["broken_at"] == 2


def test_verify_detects_corrupt_json(tmp_path):
    """I. 中间行 JSON 损坏 → corrupt_json。"""
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    r1 = ledger.append(_payload(match_id="a"))
    r2 = ledger.append(_payload(match_id="b"))
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"seq": 3, "broken" \n')
        f.write(json.dumps(r2, ensure_ascii=False) + "\n")
    report = ledger.verify_report()
    assert report["ok"] is False
    assert report["reason"] == "corrupt_json"
    assert report["broken_at"] == 3


def test_verify_detects_truncated_last_line(tmp_path):
    """最后一行被截断（无换行、JSON 不完整）→ truncated。"""
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    r1 = ledger.append(_payload(match_id="a"))
    r2 = ledger.append(_payload(match_id="b"))
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"seq": 3, "hash": "' + "0" * 64)   # 写到一半中断
    report = ledger.verify_report()
    assert report["ok"] is False
    assert report["reason"] == "truncated"
    assert report["broken_at"] == 3


def test_verify_detects_invalid_record(tmp_path):
    """非 dict / 缺 seq 的合法 JSON → invalid_record。"""
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    r1 = ledger.append(_payload(match_id="a"))
    r2 = ledger.append(_payload(match_id="b"))
    with open(path, "a", encoding="utf-8") as f:
        f.write('[1, 2, 3]\n')                        # 合法 JSON 但非记录
        f.write(json.dumps(r2, ensure_ascii=False) + "\n")
    report = ledger.verify_report()
    assert report["ok"] is False
    assert report["reason"] == "invalid_record"
    assert report["broken_at"] == 3


def test_verify_report_counts(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(_payload())
    ledger.append(_payload(match_id="2"))
    report = ledger.verify_report()
    assert report["ok"] is True
    assert report["records"] == 2
    assert report["lines"] == 2


# ── 损坏 ledger 拒绝追加（不静默扩展坏链） ──────────────

def test_append_refuses_corrupt_ledger(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    r1 = ledger.append(_payload(match_id="a"))
    r2 = ledger.append(_payload(match_id="b"))
    rows = ledger.load()
    rows[0]["decision"] = "BETTABLE"                  # 篡改第一行
    _write_rows(path, rows)
    l2 = Ledger(path)                                 # 初始化扫描发现损坏
    assert l2._corrupt is not None
    with pytest.raises(LedgerError):
        l2.append(_payload(match_id="c"))
    with pytest.raises(LedgerError):
        l2.append_many([_payload(match_id="d"), _payload(match_id="e")])


# ── 并发安全：多 writer 不重复取 seq、链不分叉 ──────────

def test_append_resyncs_after_external_writer(tmp_path):
    """实例 B 的本地状态过期时，append 前按文件尾部对齐，不重复 seq。"""
    path = tmp_path / "ledger.jsonl"
    a = Ledger(path)
    a.append(_payload(match_id="a1"))
    a.append(_payload(match_id="a2"))
    b = Ledger(path)                                  # B 状态停留在 seq=2
    a.append(_payload(match_id="a3"))                 # A 先追加 → seq=3
    r = b.append(_payload(match_id="b1"))             # B 必须对齐到 3 再写
    assert r["seq"] == 4
    rows = a.load()
    assert r["prev_hash"] == rows[-2]["hash"]         # 前一行即 seq=3（a 写的）
    assert Ledger(path).verify() == (True, None)


def test_concurrent_writers_no_duplicate_seq(tmp_path):
    """多线程多实例并发写同一 ledger：seq 恰好 1..N、哈希链完整。"""
    path = tmp_path / "ledger.jsonl"
    n_threads, per_thread = 4, 200
    errors: list[Exception] = []

    def worker(tid: int):
        try:
            l = Ledger(path)
            for i in range(per_thread):
                l.append(_payload(match_id=f"t{tid}-{i}"))
        except Exception as e:                        # noqa: BLE001 — 收集到断言
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    ok, broken = Ledger(path).verify()
    assert ok, f"并发写后链断裂于 {broken}"
    seqs = [r["seq"] for r in Ledger(path).load()]
    assert seqs == list(range(1, n_threads * per_thread + 1))
