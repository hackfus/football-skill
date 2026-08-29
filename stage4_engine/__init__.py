"""
阶段 4：核心分析引擎（Context / Model / Market 三引擎完全隔离）

对应架构.md 步骤三：
- Context Engine：联赛基线、主场优势、攻防强度、风格向量（只读 training.db，赛果）
- Model Engine：Elo/Poisson → λ、比分矩阵、1X2/OU/BTTS/AH settlement（只读模型文件，永不接触赔率）
- Market Engine：P_market 与六组市场特征（只读 football.db，永不修改 P_model）

三个引擎模块之间禁止互相 import；由 pipeline.py 统一编排。
输出 analysis.jsonl 传给阶段 5（Value Engine）。
"""
