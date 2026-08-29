"""
阶段 6：Web Research 情报系统

对应架构.md 步骤五：
- 搜索请求不告诉 LLM 模型判断（防 confirmation bias）
- LLM 只负责找到证据；本地决定来源级别；系统判断来源是否合法；LLM 不能改概率
- 联网情报结构化回填，传入阶段 7

工作流（总控 skill 调用）：
  1. --tasks   生成搜索任务清单（只含比赛标识 + 客观问题，数据流隔离）
  2. agent 加载 SKILL.md → 联网搜索 → 按 schema 填写 JSON
  3. --ingest  校验（拒绝概率字段）→ 来源级别标注 → research.jsonl
"""
