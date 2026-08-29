# 阶段 8：HTML 渲染 — Football Intelligence Terminal

对应架构.md 步骤七：**不做任何预测及修改，只根据产物生成 html 页面**。
架构原则：**Renderer 没有任何业务逻辑**——不计算分析数值、不读数据库、不 import 引擎。

## 产品定义

页面从"分析报告"重构为 **Football Intelligence Terminal（足球量化决策工作台）**：
深色专业界面，信息架构遵循 **Answer → Evidence → Raw Data**。

用户打开后快速回答：这场比赛值不值得看？模型和市场哪里分歧？有没有 Edge？有没有正 EV？风险是什么？最终 Decision？

## 首页 = Daily Match Intelligence Radar

1. **KPI Dashboard**（差异化视觉权重）：CANDIDATE 大号主数字（绿），
   WAIT / SKIP / Positive EV / High Risk / 比赛总数次级
2. **Filter Bar**：搜索（球队/联赛）+ 筛选 chips（All / Candidate / Wait / Skip /
   Positive EV / High Edge / High Risk），纯 JS 即时过滤 + 计数
3. **Intelligence Cards**（响应式 2-3 列网格）：
   - Decision 徽章（CANDIDATE/WAIT/SKIP + 自然语言辅助）
   - **Model vs Market 双条组件**（Edge Language）：每行 HOME/DRAW/AWAY 显示
     模型条（蓝）与市场条（灰）概率宽度 + 右侧 Edge 差值（正绿负红）
   - EV 标记（Best EV / No positive EV）、Risk Chips（人类可读）

## 详情页 = Decision Narrative

- **第一屏**：球队/联赛/时间 + Decision 徽章 + 自然语言（值得进一步关注/等待更多信息/
  当前没有参与价值）+ **EV Spotlight**（Best Selection / Market Price / Fair Odds / EV%，
  无则显示 No actionable positive EV）+ **Risk Stack**（人类可读 chips，tooltip 显示原始 code）
- **Signal**：Model vs Market 三向对比组件（页面最强数据组件）
- **Evidence（Card Drawers）**：
  - 默认展开：MODEL INTELLIGENCE / MARKET INTELLIGENCE / EV CALCULATION / DECISION REASONING
  - 默认收起：CONTEXT / RESEARCH（Progressive Disclosure）
  - 自定义 drawer 样式（非浏览器默认 details），支持 全部展开/收起
- 原始数据用专业 Dark Data Table（sticky header / hover / 数字右对齐 / tabular-nums）

## 设计系统

- **Design Tokens**：CSS Variables（背景层级/边框/文字/语义色/圆角/间距/阴影/过渡）
- 字体层级：Display → Title → Section → Metric → Label → Metadata → Caption + 等宽数字
- 克制交互：Card hover、Drawer 展开、Filter active、Search focus、Back to top、轻微过渡
- 无外部依赖（无 CDN/无框架/无图标库），纯 Vanilla CSS + JS，离线可打开
- 响应式：桌面 2-3 列 → 移动 1 列（KPI/详情页均重新排版）

## 无业务逻辑保证（测试断言）

- renderer.py 纯渲染：不含 sqlite3、不 import 任何阶段模块（源码断言）
- 所有数值**原样呈现**（str 展示，不重算）；KPI/过滤为视图统计（count/取最大）
- 所有文本经 `html.escape` 转义（注入测试）
- Risk 机器字段映射为人类可读标签（原始 code 保留在 tooltip）：
  model_market_conflict→模型/市场冲突、no_history→历史样本不足、
  cup_distortion→杯赛扰动、stale_quote→报价过旧、lineup_imminent→阵容待确认、
  key_risk_unconfirmed→关键伤情未确认 等

## 运行与验证

```bash
python stage8_render/main.py --render          # 重新生成全部页面
python -m pytest stage8_render/tests -v        # 18 个用例
python tools/verify_artifacts.py                # 产物验证（含 stage8 组件检查）
```

## 冒烟结果

159 场 → index.html + 159 个详情页；KPI（候选/等待/跳过）、Filter chips 7 个、
单列卡片（左侧 1X2/让球/大小球/BTTS 四行 + 右侧面板：最可能比分 Top3 /
情报调研摘要 / 风险）；详情页 4 个默认展开 drawer + 2 个收起；全部核心组件存在。

## 变更记录

- **v5（2026-08-12）**：**EV 展示合理性审查**——发现 EV 30%+ 候选大量存在（机制：
  低市场概率方向（如客胜 13%）的高赔率把 5-10pp 的模型误差放大成 30-50% EV，
  数学正确但作为价值信号不可信）。修复：best_ev 上限 50%→**30%**；EV Spotlight
  新增「模型 X% vs 市场 Y% · 差距 ±Zpp」行（用户可直接看到 EV 来源）；
  1X2 行格式统一（「模型 主胜 69% / 平局 13% / 客胜 18% · 市场 主胜 68% / 平局 19% / 客胜 13%」，
  市场概率与模型格式一致均带方向名）
- **v4（2026-08-12）**：字体调大（body 15px/队名 17px）；卡片右侧新增信息面板
  （最可能比分 Top3 chips + 情报调研事实摘要 + 风险）；KPI 六框统一尺寸；
  排序「已联网搜索优先 → 候选优先 → EV/差距信心降序」；卡片显示比赛ID；
  修复 EV +793% bug（best_ev 只取 CANDIDATE/WAIT 候选）
- **v3（2026-08-12）**：深色终端重构（KPI/Filter/Intelligence Cards/Model vs Market/
  EV Spotlight/Risk 人类可读/Card Drawers），8 项优化
- **v2（2026-08-12）**：单列卡片、内嵌抽屉、汉化、公司分歧可读化、推荐与 Top 比分
