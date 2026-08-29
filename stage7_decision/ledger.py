"""
Immutable Forward Ledger — append-only 决策账本（哈希链完整性）

- 只提供 append / append_many / verify / load，**无 update / delete API**
- 每行：{seq, decision_id, ..., prev_hash, hash, created_at}
- hash = sha256(prev_hash + canonical_json(行内容不含 prev_hash/hash))：
  任何历史行被篡改 → 后续链全部断裂 → verify 失败

性能（Stage 7 优化，2026-08-15）：
- 旧实现：append() 每次全文件扫描恢复 last_seq/last_hash → 写 N 条 O(N²)
- 新实现：__init__ 只全文件扫描一次恢复状态；append/append_many 基于内存
  状态 O(1) 追加（并发场景仅 O(1) 读文件尾部对齐）→ 写 N 条 O(N)
- append_many(records)：文件只打开一次、逐条连链、统一 flush、整批一次 fsync

并发安全：
- 跨进程：<ledger>.lock（filelock，OS 级文件锁）；__init__ 扫描 / append /
  append_many 均持锁；锁内以文件实际尾部为准重对齐，避免两个 writer 取得
  相同 seq 或哈希链分叉
- 同进程多线程：threading.Lock 串行化（不依赖 filelock 在同进程的互斥行为）
- 检测到外部改写 / 截断 / 分叉 / 损坏 → 抛 LedgerError，拒绝在坏链上追加

兼容性：
- 行内核心字段（seq / decision_id / prev_hash / hash / 原 decision 数据）
  与旧版本完全一致；旧 ledger 文件可被新版本 verify / load / 继续追加
"""
import hashlib
import json
import logging
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from filelock import FileLock

logger = logging.getLogger(__name__)

_GENESIS_HASH = "0" * 64
_TAIL_CHUNK = 8192        # 读文件尾部时的向后读取步长
_TAIL_LIMIT = 1 << 20     # 单行读取上限（防病态超长行撑爆内存）


class LedgerError(Exception):
    """ledger 文件损坏 / 链断裂 / 并发写入冲突。"""


def _canonical(payload: dict) -> str:
    """稳定序列化（不含 prev_hash/hash 字段）。"""
    clean = {k: v for k, v in payload.items() if k not in ("prev_hash", "hash")}
    return json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _line_hash(prev_hash: str, payload: dict) -> str:
    return hashlib.sha256((prev_hash + _canonical(payload)).encode("utf-8")).hexdigest()


class Ledger:
    """append-only 决策账本（O(N) 写入 + 并发安全 + 完整校验）。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file_lock = FileLock(str(self.path) + ".lock")
        self._thread_lock = threading.Lock()
        self._corrupt: Optional[tuple[int, str]] = None
        # 初始化：只扫描一次现有文件，恢复 (last_seq, last_hash)。
        # 锁内扫描，避免读到其他 writer 写入中的半行。
        if self.path.exists():
            with self._file_lock:
                self.last_seq, self.last_hash, self._corrupt = self._scan_existing()
        else:
            self.last_seq, self.last_hash = 0, _GENESIS_HASH
        if self._corrupt is not None:
            line_no, reason = self._corrupt
            logger.warning("ledger %s 存在损坏（第 %d 行 %s），新写入将被拒绝",
                           self.path, line_no, reason)

    # ── 状态恢复（仅初始化时全文件扫描一次） ──────────────

    @staticmethod
    def _row_problem(row, expected_seq: int, prev_hash: str) -> Optional[str]:
        """校验单行（seq 连续 / prev_hash 链 / hash 重算）。通过 → None，否则返回原因。"""
        if not isinstance(row, dict):
            return "invalid_record"
        seq = row.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool):
            return "invalid_record"
        if seq <= expected_seq - 1:
            return "duplicate_seq"
        if seq != expected_seq:
            return "seq_gap"
        if row.get("prev_hash") != prev_hash:
            return "prev_hash_mismatch"
        if row.get("hash") != _line_hash(prev_hash, row):
            return "hash_mismatch"
        return None

    def _scan_existing(self) -> tuple[int, str, Optional[tuple[int, str]]]:
        """全文件扫描一次，恢复 (last_seq, last_hash, 首个损坏点)。须持锁调用。"""
        prev_seq, prev_hash = 0, _GENESIS_HASH
        corrupt = None
        with open(self.path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if corrupt is None:
                        corrupt = (line_no, "corrupt_json")
                    continue
                reason = self._row_problem(row, prev_seq + 1, prev_hash)
                if reason is not None:
                    if corrupt is None:
                        corrupt = (line_no, reason)
                    continue
                prev_seq = int(row["seq"])
                prev_hash = row["hash"]
        return prev_seq, prev_hash, corrupt

    # ── 写入（O(1) / 批量，均基于内存状态，不重扫全文件） ──

    def append(self, payload: dict) -> dict:
        """追加一条决策记录（O(1)，不再全文件扫描）。返回完整行。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, self._file_lock:
            self._guard_corrupt()
            self._resync_tail()
            row = self._build_row(payload)
            self._write_lines([row], fsync=False)
            return row

    def append_many(self, payloads: Iterable[dict], fsync: bool = True) -> list[dict]:
        """批量追加：文件只打开一次、hash chain 逐条连接、写完统一 flush。

        fsync=True（默认）时整批只 fsync 一次（不逐条 fsync）。返回完整行列表。
        """
        payloads = list(payloads)
        if not payloads:
            return []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, self._file_lock:
            self._guard_corrupt()
            self._resync_tail()
            rows = [self._build_row(p) for p in payloads]
            self._write_lines(rows, fsync=fsync)
            return rows

    def _guard_corrupt(self) -> None:
        if self._corrupt is not None:
            line_no, reason = self._corrupt
            raise LedgerError(
                f"ledger {self.path} 第 {line_no} 行损坏（{reason}），拒绝在坏链上追加；"
                "若已修复文件，请重新创建 Ledger 实例")

    def _resync_tail(self) -> None:
        """与其他 writer 对齐（须持锁调用）：以文件实际尾部为准，
        防止两个 writer 取得相同 seq / 哈希链分叉。

        本地状态等于文件尾部 → O(1) 直接返回。
        本地状态落后（其他 writer 已追加）→ 只读取新增段
        （文件尾部向前 last_seq+1..tail_seq 行，O(新增行数)），逐行验证
        prev_hash / hash / seq 链连接后对齐；新增段损坏 → 拒绝追加。
        """
        tail_seq, tail_hash = self._tail_state()
        if tail_seq == self.last_seq and tail_hash == self.last_hash:
            return
        if tail_seq < self.last_seq or (tail_seq == self.last_seq and tail_hash != self.last_hash):
            raise LedgerError(
                f"ledger {self.path} 尾部与本地状态不一致（外部改写/截断？seq={tail_seq}）")
        n_new = tail_seq - self.last_seq
        lines = self._last_lines(n_new)
        if len(lines) < n_new:
            # 极端情况：新增段过大超出尾部缓冲 → 全文件重扫对齐（仅此一次，O(N)）
            last_seq, last_hash, corrupt = self._scan_existing()
            if corrupt is not None:
                line_no, reason = corrupt
                raise LedgerError(
                    f"ledger {self.path} 第 {line_no} 行损坏（{reason}），拒绝在坏链上追加")
            self.last_seq, self.last_hash = last_seq, last_hash
            logger.info("检测到其他 writer 已追加（超出尾部缓冲），全量重扫对齐到 seq=%d",
                        last_seq)
            return
        prev_hash = self.last_hash
        expected = self.last_seq + 1
        try:
            for raw in lines:
                row = json.loads(raw)
                if row.get("seq") != expected or row.get("prev_hash") != prev_hash:
                    raise LedgerError(
                        f"ledger {self.path} 新增段链断裂（期望 seq={expected}），拒绝追加")
                if row.get("hash") != _line_hash(prev_hash, row):
                    raise LedgerError(
                        f"ledger {self.path} 新增段 hash 不一致（seq={expected}），拒绝追加")
                prev_hash = row["hash"]
                expected += 1
        except json.JSONDecodeError:
            raise LedgerError(f"ledger {self.path} 新增段 JSON 损坏，拒绝追加")
        if expected - 1 != tail_seq:
            raise LedgerError(
                f"ledger {self.path} 新增段与尾部状态不符（期望 seq={expected}，实际={tail_seq}）")
        self.last_seq, self.last_hash = tail_seq, tail_hash
        logger.info("检测到其他 writer 已追加 %d 条（至 seq=%d），本地状态已对齐",
                    n_new, tail_seq)

    def _build_row(self, payload: dict) -> dict:
        """构造下一行并推进内存状态（seq/hash 逐条递增，供批量连链）。"""
        seq = self.last_seq + 1
        row = {
            "seq": seq,
            "decision_id": uuid.uuid4().hex[:12],
            **payload,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        row["hash"] = _line_hash(self.last_hash, row)
        row["prev_hash"] = self.last_hash
        self.last_seq = seq
        self.last_hash = row["hash"]
        return row

    def _write_lines(self, rows: list[dict], fsync: bool) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if fsync:
                os.fsync(f.fileno())

    # ── 尾部读取（O(1)，不扫描全文件） ────────────────────

    def _tail_line(self) -> Optional[str]:
        """读取文件最后一条非空行（O(最后一行长度)）。空文件/不存在 → None。"""
        if not self.path.exists():
            return None
        with open(self.path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return None
            pos = size
            buf = b""
            while b"\n" not in buf:
                if pos <= 0 or len(buf) >= _TAIL_LIMIT:
                    break
                n = min(_TAIL_CHUNK, pos)
                pos -= n
                f.seek(pos)
                buf = f.read(n) + buf
            for raw in reversed(buf.splitlines()):
                line = raw.strip()
                if line:
                    try:
                        return line.decode("utf-8")
                    except UnicodeDecodeError:
                        raise LedgerError(f"ledger {self.path} 尾部编码损坏")
        return None

    def _tail_state(self) -> tuple[int, str]:
        """O(1) 读文件尾部恢复 (seq, hash)。尾部损坏 → LedgerError。"""
        tail = self._tail_line()
        if tail is None:
            return 0, _GENESIS_HASH
        try:
            row = json.loads(tail)
        except json.JSONDecodeError:
            raise LedgerError(f"ledger {self.path} 尾部记录损坏/被截断，拒绝追加")
        seq, h = row.get("seq"), row.get("hash")
        if (not isinstance(seq, int) or isinstance(seq, bool)
                or not isinstance(h, str) or len(h) != 64):
            raise LedgerError(
                f"ledger {self.path} 尾部记录非法（seq/hash 缺失或格式错误）")
        return seq, h

    def _last_lines(self, n: int) -> list[str]:
        """读文件最后 n 条非空行（返回顺序：旧→新），O(n·行长度)，不扫描全文件。

        文件行数不足 n 时返回全部；单行超过 _TAIL_LIMIT 时可能返回更少。
        """
        if not self.path.exists():
            return []
        with open(self.path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            pos = size
            buf = b""
            found: list[bytes] = []          # 逆序收集（尾部行在前）
            while len(found) < n and pos > 0 and len(buf) < _TAIL_LIMIT:
                n_chunk = min(_TAIL_CHUNK, pos)
                pos -= n_chunk
                f.seek(pos)
                buf = f.read(n_chunk) + buf
                # 从 buf 右端切出完整行
                while len(found) < n:
                    idx = buf.rfind(b"\n")
                    if idx < 0:
                        break
                    raw = buf[idx + 1:].strip()
                    buf = buf[:idx]
                    if raw:
                        found.append(raw)
            # 已读到文件头：把 buf 剩余部分逐行切出
            while len(found) < n:
                idx = buf.rfind(b"\n")
                if idx < 0:
                    if buf.strip():
                        found.append(buf.strip())
                    break
                raw = buf[idx + 1:].strip()
                buf = buf[:idx]
                if raw:
                    found.append(raw)
            found.reverse()
            try:
                return [ln.decode("utf-8") for ln in found]
            except UnicodeDecodeError:
                raise LedgerError(f"ledger {self.path} 尾部编码损坏")

    # ── 校验与读取 ────────────────────────────────────────

    def verify(self) -> tuple[bool, Optional[int]]:
        """校验整链完整性。返回 (ok, 断裂位置行号)；空链 → (True, None)。

        与旧接口完全兼容；详细原因见 verify_report()。
        """
        report = self.verify_report()
        return report["ok"], report["broken_at"]

    def verify_report(self) -> dict:
        """完整性检查：hash 链 + seq 连续递增 + 重复/gap + JSON 损坏/截断/非法记录。

        返回 dict：
          ok        - 是否完整
          broken_at - 首个问题行的行号（1-based）；无问题 → None
          reason    - corrupt_json | truncated | invalid_record | duplicate_seq
                      | seq_gap | prev_hash_mismatch | hash_mismatch
          lines     - 物理行数（含空行）
          records   - 通过校验的记录数
        """
        if not self.path.exists():
            return {"ok": True, "broken_at": None, "reason": None,
                    "lines": 0, "records": 0}
        prev_seq, prev_hash = 0, _GENESIS_HASH
        records = 0
        lines = 0
        with open(self.path, encoding="utf-8") as f:
            it = enumerate(f, start=1)
            for line_no, line in it:
                lines = line_no
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # 解析失败且无后续行 → 大概率是崩溃中断的截断记录
                    _, nxt = next(it, (None, None))
                    reason = "truncated" if nxt is None else "corrupt_json"
                    return {"ok": False, "broken_at": line_no, "reason": reason,
                            "lines": lines, "records": records}
                reason = self._row_problem(row, prev_seq + 1, prev_hash)
                if reason is not None:
                    return {"ok": False, "broken_at": line_no, "reason": reason,
                            "lines": lines, "records": records}
                prev_seq = int(row["seq"])
                prev_hash = row["hash"]
                records += 1
        return {"ok": True, "broken_at": None, "reason": None,
                "lines": lines, "records": records}

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
