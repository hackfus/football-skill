"""
阶段 5：Value Engine

核心规则（架构.md 步骤四）：
- 不比较 P_market 和自己：EV = P_model 与真实 quote 对比产生
- P_market（去水共识）只作 benchmark / market state（edge 信息字段）
- Value 必须绑定 price + bookmaker + timestamp + line
- Reference Market 和 Executable Quote 必须显式区分

模型概率只来自阶段 4 的 analysis.jsonl（冻结快照），本阶段不读模型文件、
不重新训练、不修改任何赔率数据。
"""
