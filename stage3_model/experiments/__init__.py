"""模型实验包（2026-08-16）——严禁触碰 production 模型/配置。

- poisson_rolling：实验版 Poisson（rolling/decayed league baseline）
- benchmark：固定 walk-forward A/B 评价框架（复用已修复的
  predict-before-update / (time, match_key) 时间序语义）
- run_experiment：CLI，产出 baseline + experimental 对比报告
"""
