"""
阶段 3：离线模型（Elo + Poisson + Backtest + Validation + Model Registry）

对应架构.md 离线链路：
    Historical Data → Data Preparation → Elo Incremental + Poisson Refit
    → Backtest → Validation → Model Registry → Champion Model

模型只消费比赛赛果，不接触赔率（防 Market Leakage）。
模型本体存文件（models/），注册表库存元数据（data/model_registry.db）。
"""
