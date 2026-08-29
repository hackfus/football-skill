"""
阶段 7：Decision / Risk

对应架构.md 步骤六（第一版极简）：
- 只产生 CANDIDATE / WAIT / SKIP（不做复杂 confidence gate）
- Decision 产生后立即写入 Immutable Forward Ledger（append-only + 哈希链）

决策规则定稿于 stage5_value/README.md「阶段 7 决策规则草案」，
本阶段落地为代码（rules.py）。
"""
