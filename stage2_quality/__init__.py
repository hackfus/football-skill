"""
阶段 2：质量判断（Quality Gate）

读取爬虫阶段写入的临时库 data/football.db 与历史数据库/ 目录，
对每场比赛执行多维度质量检查，输出多级判定（PASS / CONDITIONAL / FAIL），
将具备分析资格的比赛以 jsonl 形式传给阶段 3（核心分析引擎）。

架构原则遵守：
- 配置独立于源码（config.json + 环境变量覆盖）
- 步骤间数据传递使用 jsonl
- 本阶段不建模型、不做任何预测
"""
