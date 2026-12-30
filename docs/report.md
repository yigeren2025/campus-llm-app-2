# 面向校园社群的大模型推荐与内容审核平台设计与优化

**人工智能课程综合项目报告**

- 团队：Ren（GitHub `yigeren2025`）、ganyi（GitHub `13435352361`）
- 代码仓库：<https://github.com/yigeren2025/campus-llm-app-2>
- 数据与结果：本仓库 `data/`、`reports/`、`docs/` 当前版本

本报告完成课程项目的系统设计、数据审计、算法与超参数实验、推荐与冷启动分析、大模型审核与证据回溯、性能与四视图界面、测试和分工说明。除非特别注明，数值均来自提交单元 45 的 [report_appendix.md](report_appendix.md) 或其索引的 `reports/` 输出；本报告不重新运行、不手改实验数字。

<!-- PAGEBREAK -->

## 摘要

本项目基于课程提供的离线工程，构建了一个面向校园社群的“推荐与内容审核”平台：前端提供身份、发布、推荐、审核记录四个视图，后端通过 FastAPI 暴露登录、发布审核、推荐、批量推荐、清缓存、审核记录和统计接口，算法层包含四类文本分类、K-Means、Popularity/ItemKNN/MF/SocialMF 推荐和基于 mock/云端/本地大模型的内容审核客户端。系统以合成数据 D1—D4 为固定实验对象，默认 LLM 为 mock/rule-mock，所有实验不联网、不使用测试集训练。

在系统层面，数据由 320 名用户、60 条内容、5290 条交互、900 条文本和 971 条社交边构成；数据审计的 34 项检查全部通过。启动阶段完成 ItemKNN 拟合与全量分数预计算，请求阶段复用结果缓存和解释缓存，并用批量接口减少重复开销。界面以四视图和加载、空态、错误、权限提示覆盖主路径，发布成功后刷新审核记录；前端权限提示与后端鉴权被明确区分。

主要实验结论如下：

- **有监督分类**：主实验为 720/180 留出、5 折、31 个候选配置；验证最高组为 0.9152（17 组，LR 16 个加 NB），选中测试 Macro-F1 为 LR/NB/树均 0.8823、KNN 0.8748，选中测试 Accuracy 为 0.8944 与 0.8889。NB 以更低训练耗时成为推荐方案，但该结论限定在本课程数据与协议内。
- **聚类**：70 次多种子网格显示，当前默认 row L2、k=2 的 5-seed 均值为 0.143307，seed=42 为 0.143228；raw R 的 5-seed 均值为 0.262478。任务书参考值 0.2712 未在同一网格中精确复现，报告保留当前默认实现并建议采用多种子均值。
- **推荐与冷启动**：固定协议下 ItemKNN 的 P@10 0.2153 高于 SocialMF 的 0.1959 和 MF 的 0.1781；SocialMF 冷启动从旧实现的 0.01 修复到当前 0.04，但 0.04 仍不是已解决冷启动。后续搜索的最佳冷启动 0.045，混合策略 0.05（整体 P@10 0.2019、R@10 0.6660）只作为固定 holdout 诊断值。
- **大模型审核**：严格 schema、原文证据 span、解析失败重试与网络降级已经落地。旧 evidence_in_text 为 96/200；按预测/金标分层的新口径为预测非 normal 证据可回溯 96/96、预测 normal 证据为空 104/104、金标非 normal 证据可回溯 89/107。
- **性能与界面**：100 用户 FastAPI API 的 cold/warm P95 为 12.1777/7.9984 ms，启动阶段单独列出；legacy/current 的 Python 直调对照与 API 表分开。四视图、错误态和发布后刷新审计记录可现场走通；测试套件 154 项全部通过。
- **局限**：实验基于固定合成数据、固定 seed、单次 holdout 与离线 mock LLM；不把课程实验结论外推为生产效果，不把前端流程提示当成服务端鉴权。

**关键词**：推荐系统；社交正则；冷启动；内容审核；大模型结构化输出；证据可回溯；性能基准

<!-- PAGEBREAK -->

## 目录

| 内容 | 页码 |
|---|---:|
| 摘要 | 2 |
| 1 需求与系统设计 | 4 |
| 2 模块边界与数据流 | 7 |
| 3 数据、标注与特征 | 9 |
| 4 有监督学习与超参数选择 | 11 |
| 5 聚类与无监督分析 | 15 |
| 6 推荐与冷启动 | 16 |
| 7 大模型审核与证据 | 18 |
| 8 性能、界面与测试 | 20 |
| 9 结论、局限与分工 | 22 |
| 参考文献 | 25 |
| 附录 A 数字索引摘要 | 26 |
| 附录 B 图表清单与生成说明 | 27 |
| 附录 C 复现命令 | 28 |

<!-- PAGEBREAK -->

## 1 需求与系统设计

### 1.1 项目目标与约束

课程项目要求在给定基线上完成一条可演示的“数据—算法—大模型—应用—评估”链路 [1]。本项目关注五个问题：内容审核如何安全地进入业务；推荐如何在不同算法间公平比较；冷启动为什么困难；大模型输出如何被程序消费并回溯证据；系统性能和界面能否支撑完整闭环。与这些问题对应的数据边界、实验协议和验收证据由 [report_outline.md](report_outline.md)、[report_appendix.md](report_appendix.md) 和本报告统一说明。

约束直接影响设计：

- **离线与可复现**：数据为 `scripts/gen_data.py` 合成的 D1—D4，不替换真实校园数据；默认 LLM 为 `mock/rule-mock`，不联网。
- **固定协议**：推荐使用 8:2 用户留出、`seed=42`、候选池 `Rtr==0`；有监督主实验为 720/180、5 折、`seed=2026/42`；不能按结果更换划分或挑 seed。
- **边界透明**：前端“请先登录”是流程提示，不是服务端鉴权；mock 审核不等于真实大模型效果；任务书参考旧值不能改写成本项目当前结果。
- **证据优先**：每个实验数字要能回到脚本、命令、seed 和输出；测试不能靠改代码或改报告数字来通过。

### 1.2 总体架构

![系统总体架构与数据流](report_assets/system_flow.png)

**图 1 系统总体架构与数据流。** 来源：根据 [architecture.md](architecture.md)、[app/main.py](../app/main.py) 与当前目录结构重绘；数据来源为仓库代码与 `docs/`。

系统分为四层：

1. **浏览器层**：`app/static/index.html` 提供身份、发布、推荐、审核记录四个视图；所有动态文本用 `textContent`/DOM 节点构建，不使用动态 `innerHTML`。
2. **API 层**：`app/main.py` 负责路由、输入校验、错误码、启动预热、结果缓存、解释缓存和审核记录。
3. **算法层**：`ml/data.py`、`ml/recommend.py`、`ml/llm_client.py`、`ml/supervised.py`、`ml/cluster.py`、`ml/metrics.py` 提供数据、模型、审核和指标。
4. **实验与验证层**：`scripts/exp_*.py` 只读 `data/`、`ml/` 并写 `reports/`；`tests/` 覆盖算法、接口、缓存、LLM、UI、性能和报告契约。

启动阶段拟合 `ItemKNN(topk=30)` 并预计算全量 `score(R)`，把 items 和 user_ids 映射放入 `ENGINE`；请求阶段只取当前用户的候选并排序、过滤、解释。这样既保留了固定数据上的可控复现，也把一次性的拟合成本从单次请求 P95 中分离出来。

### 1.3 模块职责

**表 1 主要模块与职责。** 来源：[architecture.md](architecture.md)、[app/main.py](../app/main.py)。

| 模块 | 主要职责 | 关键入口 |
|---|---|---|
| `app/static/index.html` | 四视图、加载/空态/错误/权限提示、证据与推荐卡片 | 浏览器调用 `/api/*` |
| `app/main.py` | FastAPI 路由、启动预热、结果/解释缓存、错误语义 | `recommend`、`recommend_batch`、`publish` |
| `ml/data.py` | 读取 CSV、构建交互矩阵 `R`、分层 holdout/k-fold | `load_all`、`build_matrix`、`stratified_*` |
| `ml/recommend.py` | Popularity/ItemKNN/MF/SocialMF、P@K/R@K、冷启动开关 | `ItemKNN.fit`、`SocialMF.fit` |
| `ml/llm_client.py` | 多后端客户端、schema 校验、证据 span、parse/network 重试与降级 | `LLMClient.moderate`、`chat` |
| `ml/supervised.py` | 逻辑回归、KNN、朴素贝叶斯、决策树 | `LogisticRegression.fit` 等 |
| `ml/cluster.py` | K-Means 与轮廓系数 | `kmeans`、`choose_k` |
| `ml/metrics.py` | Accuracy/Macro-F1、纯度/NMI、均值/方差 | `classification_metrics` |

### 1.4 设计取舍

- **预计算与缓存**：启动时一次拟合和打分，请求阶段复用；代价是数据和模型静态，不支持在线更新。
- **mock 优先**：课程环境优先保证离线可演示；真实模型接入保留在客户端协议层，但报告不把 mock 结果包装成真实大模型效果。
- **固定 holdout**：所有模型同用一套数据划分，便于比较模型和策略；代价是不能证明跨数据集泛化。
- **安全 DOM**：用户输入、审核文本、证据、原因和 item_id 都作为文本节点插入；不使用动态 HTML，减少前端注入风险。
- **前端流程提示而非鉴权**：`currentUser` 只存在于当前页面，权限提示用于演示流程；服务端当前没有会话/鉴权模型，报告不声称已有生产鉴权。

## 2 模块边界与数据流

### 2.1 分层与契约

浏览器只通过 HTTP API 访问后端，不直接调用 `ml/`；`app/main.py` 只依赖 `ml/` 的稳定入口；`scripts/` 可以读数据、调用模型并写报告，但 `app/` 不依赖实验脚本；`ml/` 只依赖标准库与 NumPy。这一边界使应用演示和离线实验既能共享模型，又不会互相污染。

**表 2 API 契约与失败语义。** 来源：[architecture.md](architecture.md)、[app/main.py](../app/main.py)、[test_api_smoke.py](../tests/test_api_smoke.py)、[test_api_cache.py](../tests/test_api_cache.py)。所有接口默认 mock，不联网。

| 接口 | 输入 | 成功返回 | 失败/降级 |
|---|---|---|---|
| `POST /api/login` | `{user_id}` | `{user_id, name}` | 未知/空 uid → 404 |
| `POST /api/publish` | `{text}` | `{audit, published}`，audit 含 label/confidence/evidence/evidence_span/source/degraded/retries | 文本过短 → 400；LLM 失败 → 200 + degraded |
| `GET /api/recommend` | `user_id`, `k` | Top-K 列表，每项含 item_id/title/category/score/reason | 未知用户 → 404；过滤训练已交互物品 |
| `POST /api/recommend_batch` | `{user_ids, k}` | `{k, results}` | 非列表/k 非法 → 400；未知用户 → 404 |
| `POST /api/cache/clear` | 无 | `{cleared, cache_size, explain_cache_size}` | 重复清空仍为 200 |
| `GET /api/audit` | `limit` | 最近审核记录列表 | 空记录为 `[]` |
| `GET /api/stats` | 无 | users/items/interactions、模型、scores_ready、缓存大小 | 正常 200 |

### 2.2 发布、推荐与缓存数据流

**发布审核**：`POST /api/publish` 先做长度校验，再调用 `ENGINE["llm"].moderate(text)`，把 `text` 和审核结果一起追加到 `ENGINE["audit"]`，返回 audit 与 `published`。审核结果包含 label、confidence、evidence、evidence_span、source、degraded、retries、attempts；LLM 失败时仍走 200，由 audit 的 `degraded` 标明降级。

**推荐**：启动时已完成 `score(R)`；`_recommend_for_user` 从预计算分数排序并按 `R[i,j]==0` 过滤，随后逐候选复用解释缓存。结果缓存命中时直接返回；同一用户不同 k 时复用 explain cache，不重复调用 LLM。batch 只是对多个用户调用同一函数并汇总，因此与单用户结果逐项一致。

**缓存**：`POST /api/cache/clear` 同时清 result cache 和 explain cache；清后下一次请求重新计算并恢复。`GET /api/stats` 暴露两种缓存大小和 `scores_ready`，便于测试和基准观察。

### 2.3 错误、降级与权限边界

- **输入错误**：短文本、空的 uid、非法 batch 参数返回 400；未知用户返回 404；接口测试断言这些不是空白 500。
- **LLM 失败**：5xx/超时按网络重试策略退避，重试耗尽或 4xx 不重试后降级到 mock，返回 200；audit 保留 `degraded=True`、`source='mock'`、证据和 evidence_span。
- **解析错误**：非法 JSON、非法 label/confidence 在 `parse_retries` 内重试并附带纠错提示；仍失败回退 `normal/0.0/""`，不抛异常。
- **前端权限**：发布和推荐未登录时显示“请先登录”，登录后恢复；这是前端流程提示，不是服务端鉴权。`docs/contributions.md` 与前端代码都不把它写成后端安全控制。

### 2.4 四视图闭环

前端从纵向四个 section 改为四个可切换视图：

1. **身份**：输入 uid、进入社群、显示当前用户；空 uid、404、网络错误都在页内显示，不使用 `alert`。
2. **发布**：输入、提交、审核结果；空文本/过短提示、加载中、失败保留输入，成功后清输入并刷新审核记录。
3. **推荐**：k 选择、刷新、卡片、推荐理由和 item_id；未登录提示、加载中、暂无推荐、404/网络错误分开展示。
4. **审核记录**：加载中、暂无审核记录、接口错误、记录表格；空状态隐藏表格，避免空白表。

视图切换只改变显示状态，不重新训练模型、不新增后端接口；页面仍从 `/api/login`、`/api/publish`、`/api/recommend`、`/api/audit` 等原有接口读写。`tests/test_ui_static.py` 对四视图、加载/空态/错误/权限标记、无动态 `innerHTML`、证据 span、来源/降级和发布后刷新审核记录做静态校验。

## 3 数据、标注与特征

### 3.1 数据来源与规模

数据由 `scripts/gen_data.py` 合成，随机种子 `20260101`；没有外部真实校园数据。D1 交互、D2 文本、D3 社交和 D4 情境字段构成固定实验基础。

**表 3 数据规模与结构。** 来源：[data.md](data.md)、[reports/data_audit.md](../reports/data_audit.md)、`python scripts/check_data.py`。

| 数据/文件 | 规模 | 说明 |
|---|---:|---|
| 用户 `data/users.csv` | 320 | 年龄、院系、设备、group_id、signup_day |
| 内容 `data/items.csv` | 60 | 五类内容，每类 12 条 |
| 交互 `data/interactions.csv` | 5290 | 隐式反馈，含 action、dwell、is_noise |
| 文本 `data/texts.csv` | 900 | normal/ad/abuse/privacy 四类 |
| 社交 `data/social.csv` | 971 | 带权无向边 |
| 情境 `data/context.csv` | 5290 | 与交互逐行对齐，含 is_evening |

### 3.2 数据质量、标注与噪声

**表 4 数据质量、标注和特征关键数字。** 来源：[reports/data_audit.md](../reports/data_audit.md)、[reports/label_noise.md](../reports/label_noise.md)、[reports/feature_compare.md](../reports/feature_compare.md)、`scripts/check_data.py`、`scripts/exp_label_noise.py`、`scripts/exp_features.py`。

| 项目 | 数值 | 口径/输出 |
|---|---:|---|
| 文本标签分布 | normal 400 / ad 190 / abuse 170 / privacy 140 | 900 条 texts；`reports/data_audit.md` |
| 第二标注组 | groupA 824 / groupB 76（8.44%） | `label_source`；`reports/label_noise.md` |
| 交互误点噪声 | 264 / 5290（4.99%） | `is_noise`；`reports/data_audit.md` |
| 晚间交互 | 1333 / 5290（25.20%） | `is_evening`；`reports/data_audit.md` |
| 数据审计 | 34 项全部 PASS | `python scripts/check_data.py` |
| unigram / unigram+bigram | 153 / 453 维 | `seed=7`；`reports/feature_compare.*` |
| 特征实验划分 | 训练 675 / 测试 225 | `seed=7`；与有监督主实验不同 |
| NB unigram / +bigram | Accuracy 0.9111 / Macro-F1 0.8999（两种相同） | `reports/feature_compare.*` |
| KNN k=5 两特征 | Accuracy 0.9022 / Macro-F1 0.8903（两种相同） | 同上 |

数据审计的 34 项检查覆盖用户/内容/交互/文本/社交/情境的行数、唯一性、范围和一致性；失败项不会被报告隐藏。第二标注组的 76 条（8.44%）是 label_source 的独立子集，说明 900 条文本并非全部来自同一标注来源。交互中的 264 条（4.99%）误点噪声和 1333 条（25.20%）晚间交互用于讨论数据噪声、时序和分布偏移，未自动从模型中删除。

### 3.3 特征工程

在固定 `seed=7`、675/225 划分下，unigram 与 unigram+bigram 的对照覆盖 NB 和 KNN k=5。结果上，NB 与 KNN 在两种特征下指标相同；bigram 将特征数从 153 扩到 453，但没有带来可观察提升。该结论只覆盖这一固定划分，不能推广为“bigram 普遍无用”，也不能用这份 675/225 结果替代第 4 章 720/180、5 折主实验。

### 3.4 数据边界

- 所有数据均合成，不能当作真实校园统计；abuse/privacy 文本不对应真实个人。
- 900 条文本足够课程实验，但不足以代表真实平台的内容分布。
- 噪声标记和标注来源只用于审计/对照，不在本报告中声称它们已被生产级清洗。
- 特征对比的划分与主实验不同，报告分表展示，不混用数字。

## 4 有监督学习与超参数选择

### 4.1 实验问题与协议

课程要求比较逻辑回归、KNN、朴素贝叶斯和决策树在四类文本上的表现，并从搜索日志中选择可解释的方案 [1]。本项目主实验不是 `python ml/train.py --supervised` 的 675/225 旧基线，而是：

- 第一次留出：720/180，`seed=2026`；
- 训练集内 5 折：`seed=42`；
- 候选 31 个：LR 24、KNN 3、树 3、NB 1；
- 选择规则：验证 Macro-F1 最高的并列组，结合测试指标、模型复杂度和训练耗时做保守选择；不挑单次最高 seed。

### 4.2 搜索与结果

**表 5 有监督主实验关键结果。** 来源：[reports/experiments/supervised/summary.md](../reports/experiments/supervised/summary.md)、[models_search.md](../reports/experiments/supervised/models_search.md)、`scripts/exp_supervised_summary.py`；协议 720/180、seed=2026/42；输出 `reports/experiments/supervised/*` 与 `reports/supervised.*`。

| 项目 | 结果 | 说明 |
|---|---:|---|
| 候选配置数 | 31（LR 24、KNN 3、树 3、NB 1） | 5 折搜索 120 + 35 行 |
| 验证最高组 | 0.9152（17 组：LR 16 + NB） | 并列最高，不挑单个 seed |
| LR 最高记录 | 0.91524（5 位） | 验证 Macro-F1 |
| NB 记录 | 0.9152（4 位） | 与最高组同属 0.9152 |
| 选中测试 Macro-F1 | LR / NB / 树 depth=10 均 0.8823；KNN k=5 为 0.8748 | 选中测试，不是验证 |
| 选中测试 Accuracy | LR / NB / 树均 0.8944；KNN 为 0.8889 | 选中测试 |
| 5 折平均训练耗时 | NB 0.002527s；LR 0.074308s；树 1.444489s；KNN 0.057644s | 同一协议 |

![LR 训练损失曲线](report_assets/lr_train_loss.png)

**图 2 LR 训练损失（seed=7，200 epoch，4 个配置）。** 来源：[reports/figures/lr_train_loss.svg](../reports/figures/lr_train_loss.svg)、`reports/experiments/logreg_curves.json`、`scripts/plot_supervised.py`；图为重绘 PNG。曲线反映不同 lr/l2 下的训练目标变化，训练损失下降不等于测试泛化提升。

![LR 测试损失曲线](report_assets/lr_test_loss.png)

**图 3 LR 测试损失（seed=7，200 epoch，4 个配置）。** 来源：[reports/figures/lr_test_loss.svg](../reports/figures/lr_test_loss.svg)、`reports/experiments/logreg_curves.json`、`scripts/plot_supervised.py`。

![LR 5 折验证热力图](report_assets/lr_grid_heatmap.png)

**图 4 LR 5 折验证 mean Macro-F1 热力图（holdout seed=2026，CV seed=42）。** 来源：[reports/figures/lr_grid_heatmap.svg](../reports/figures/lr_grid_heatmap.svg)、`reports/experiments/supervised/*`、`scripts/plot_supervised.py`。热力图显示多个 lr/l2 组合落在同一验证值附近，且高 l2 端指标骤降。

![KNN k 曲线](report_assets/knn_k_curve.png)

**图 5 KNN k 与 5 折验证 mean Macro-F1（holdout seed=2026，CV seed=42）。** 来源：[reports/figures/knn_k_curve.svg](../reports/figures/knn_k_curve.svg)、`reports/experiments/supervised/*`、`scripts/plot_supervised.py`。k=3 到 5 上升，k=5 与 k=9 在同一水平。

![决策树深度曲线](report_assets/tree_depth_curve.png)

**图 6 决策树 max_depth 与 5 折验证 mean Macro-F1（holdout seed=2026，CV seed=42）。** 来源：[reports/figures/tree_depth_curve.svg](../reports/figures/tree_depth_curve.svg)、`reports/experiments/supervised/*`、`scripts/plot_supervised.py`。曲线用于检查深度增加是否改善验证，而不是按测试结果反向调参。

### 4.3 模型选择与解释

LR 的 24 个配置在验证上大量并列，热力图显示网格的区分度不足；NB 在最高组内与 LR 持平，但 5 折平均训练耗时仅 0.002527s，远低于 LR 的 0.074308s、树的 1.444489s 和 KNN 的 0.057644s。因此本项目推荐 **NB** 作为课程环境的默认审核分类器：它进入最高验证组，测试 Macro-F1 为 0.8823、Accuracy 0.8944，并且训练与解释成本低。这个选择不是“NB 统计上显著优于 LR”，而是在本协议下选择更简单、训练更快的代表模型。

任务书参考的 0.9055（KNN k=3 旧基线）不能直接改写为本项目主实验的最终结果：当前主实验采用 720/180、5 折和 31 个候选，KNN 选中测试 Macro-F1 为 0.8748，NB/LR/树为 0.8823；协议、seed、候选选择和测试范围均不同。报告使用当前 #20—#24 的主实验数字，并在第 9 章进一步列出任务书参考值的差异。

### 4.4 局限

- 固定合成数据、固定划分和固定 seed，结论不外推到真实校园审核数据。
- 31 个候选覆盖有限，LR 网格的验证指标并列说明超参数选择仍有不稳定因素。
- 测试集只作最终报告，不参与挑选；但不等于完成了独立外部验证。
- 数据规模较小，模型很快收敛，训练耗时差异不能代表大规模系统成本。

## 5 聚类与无监督分析

### 5.1 实验问题与协议

K-Means 的问题不是“簇数越多越好”，而是 k 的选择、特征尺度和初始化稳定性是否可重复。本项目在 2 种特征（raw R 与 row L2 归一化）上搜索 k=2—8 和 5 个 seed（0/1/2/7/42），共 70 次；使用 silhouette 作为主要无监督指标，并记录每种配置的稳定性。聚类结果用于用户/行为结构分析，不用于审核标签判定。

**表 6 聚类多种子网格结果。** 来源：[reports/cluster_search.md](../reports/cluster_search.md)、`scripts/exp_cluster_search.py`；种子 0/1/2/7/42，k=2—8，2 特征，共 70 次；输出 `reports/cluster_search.json` / `.md`、`reports/cluster.json` / `.md`。

| 口径 | k | silhouette | 说明 |
|---|---:|---:|---|
| raw R、5-seed 均值 | 2 | 0.262478 | 特征未做 row L2 |
| row L2、5-seed 均值 | 2 | 0.143307 | 当前默认特征；建议报告口径 |
| row L2、seed=42 | 2 | 0.143228 | 与仓库基线 0.1432 复现 |
| 仓库基线 | 2 | 0.1432 | `python ml/train.py --cluster` |
| 任务书参考 | 2 | 0.2712 | 特征/seed 口径未注明，不可在当前 70 次中精确复现 |

### 5.2 结果解释

当前代码默认 row L2、k=2、seed=42，复现仓库基线 0.1432；5-seed 均值 0.143307，说明单 seed 与均值接近。raw R 的 0.262478 明显更高，说明特征尺度是差异的重要来源，但仍未精确复现任务书 0.2712。70 次运行中没有把“单次最高 seed”当作最终结论；报告建议使用 5-seed 均值与稳定性，而不是挑种子。

任务书的 0.2712 与当前默认 0.1432 不能直接说成“模型退步”：任务书未注明特征归一化和 seed，当前仓库的 row L2/seed=42 能复现 0.1432，raw R 的均值又接近但不等于 0.2712。合理的结论是：特征/种子口径不同，当前保留默认实现，报告建议多种子报告。

### 5.3 局限

- 合成数据的簇结构由生成器决定，聚类稳定性不证明真实用户分群。
- silhouette 只衡量几何分离，不保证业务解释性。
- raw R 更高不等于应改默认：缺少任务书的特征/seed 口径，不能据此调整实现。
- 聚类不用于审核标签，不参与分类器的监督选择。

## 6 推荐与冷启动

### 6.1 固定协议与四算法对照

推荐实验固定 320×60 矩阵、8:2 用户留出、`seed=42`、训练 4320/测试 970；候选池只排除训练交互（`Rtr==0`），共 14880 个候选；冷启动定义为训练交互数 `<3`，共 20 名用户。所有模型只在训练集上拟合，测试集不参与训练或候选生成。

**表 7 四算法推荐结果（固定协议）。** 来源：[reports/experiments/recommend/compare.md](../reports/experiments/recommend/compare.md)、[protocol.md](../reports/experiments/recommend/protocol.md)；seed=42；输出 `compare.json` / `.md`、`protocol.json` / `.md`。

| 模型 | P@10 | R@10 | 冷启动 P@10 |
|---|---:|---:|---:|
| Popularity | 0.1278 | 0.4216 | 0.03 |
| ItemKNN | 0.2153 | 0.7103 | 0.045 |
| MF | 0.1781 | 0.5876 | 0.02 |
| SocialMF 当前默认 | 0.1959 | 0.6464 | 0.04 |

ItemKNN 在整体 P@10/R@10 上最高，但本项目的重点是 SocialMF 的社交正则修复与冷启动解释；不能因此把所有用户都改成 ItemKNN。SocialMF 当前默认的 P@10/R@10 为 0.1959/0.6464，高于 MF 的 0.1781/0.5876，但冷启动仍只有 0.04。

### 6.2 旧符号、修复、搜索和混合的边界

**表 8 冷启动阶段对照（不同阶段、不同口径，不能相加成同一模型连续调参）。** 来源：[socialmf_baseline.md](../reports/experiments/recommend/socialmf_baseline.md)、[socialmf_search.md](../reports/experiments/recommend/socialmf_search.md)、[coldstart_fallback.md](../reports/experiments/recommend/coldstart_fallback.md)、`compare.md`；seed=42；输出对应 JSON/MD。

| 阶段 | 冷启动 P@10 | 整体 P@10 | 说明 |
|---|---:|---:|---|
| 旧实现（`e1d7734` 旧代码，当前协议复现） | 0.01 | — | 社交更新用了加号，把邻居推远 |
| 当前默认（修复符号并显式 `social_factor=2.0`） | 0.04 | 0.1959 | 默认实现；不是“已解决” |
| #27 最佳冷启动（`a0.3_k32_n0`） | 0.045 | 0.2016 | alpha/k/normalize 搜索 |
| #29 最佳混合（`search_best_cold` + ItemKNN，beta=0.75） | 0.05 | 0.2019 | 额外模型；R@10 0.6660；固定 holdout 诊断 |

旧实现 `e1d7734` 的社交更新为 `P_i += lr*alpha*diff`；当前代码使用 `P_i -= lr*alpha*social_factor*diff`（`social_factor=2.0`）。旧符号把 P 推离邻居，当前修复把 P 拉向邻居；旧冷启动 0.01 是符号错误，当前 0.04 是有限平滑收益，不能把两者写成同一模型“连续调参”或“从 0.01 一路优化到 0.05”。

搜索共 36 组（6 alpha × 3 k × 2 normalize）：最佳整体 P@10 为 0.2037（`a0.6_k32_n0`），最佳冷启动为 0.045（`a0.3_k32_n0`）；`normalize_social` 冷启动 0.02，folding 冷启动 0.035，均未超过默认 0.04。第 29 个提交的混合策略只对冷启动用户混合，普通用户不改变；它把冷启动提高到 0.05，整体 P@10 0.2019、R@10 0.6660，但这是当前固定 holdout 的混合诊断，不是跨数据集结论。

### 6.3 为什么 0.04 仍然低

1. **冷启动用户训练交互少**：20 名冷启动用户的训练交互数定义为 `<3`，与整体数据相比，模型可学习的交互信号非常有限。
2. **邻居向量不是可靠偏好**：当前 SocialMF 把 P 拉向社交邻居，但邻居向量本身也来自有限训练数据；平滑不能创造用户自己的新交互。
3. **社交项只做 L-P 平滑**：MF 无社交项时冷启动为 0.02，当前 SocialMF 为 0.04，提升来自平滑而非新信息；旧符号甚至把结果降到 0.01。
4. **更强社交正则可能过平滑**：第 27 个提交的搜索显示更强 alpha 并不持续改善整体/冷启动；normalize/folding 也没有超过默认。
5. **额外模型才有有限增量**：第 29 个提交的 ItemKNN 混合将冷启动提高到 0.05，但代价是额外模型和 beta 参数，且仍是固定 holdout 诊断。

因此本报告把结论写成：**修复符号把冷启动从 0.01 提到 0.04，但 0.04 不是已解决冷启动；0.05 也不是最终解。**

### 6.4 任务书参考值 0.1528 的差异

任务书的 SocialMF 参考 P@10 0.1528 是旧基线口径。当前仓库固定协议下 SocialMF 为 0.1959；旧实现冷启动为 0.01，当前修复为 0.04。两者不是同一协议/同一符号版本/同一 epoch 的同一模型：任务书没有给出与 #25 一致的 epoch、数据划分和实现版本，不能把 0.1528 与 0.1959 当成连续优化关系。报告使用当前 #25 的 0.1959、旧实现 0.01 和当前 0.04，并把 #29 的 0.05 作为额外混合策略的独立阶段记录。

### 6.5 局限

- 固定数据、固定 seed、单次 holdout；组合策略在其他数据上的泛化未验证。
- 冷启动 P@10 本身是小的离散指标，0.01/0.04/0.045/0.05 的差别不足以单独证明上线收益。
- 混合策略的 beta 在固定 holdout 上比较，报告不把它当成独立验证通过的生产结论。
- 没有在线学习，也没有把新增发布内容实时加入推荐矩阵。

## 7 大模型审核与证据

### 7.1 结构与证据修复

审核客户端 `LLMClient.moderate` 要求四个 label、0—1 confidence、evidence 字符串、normal 空证据、非 normal 证据为原文子串。`evidence_span` 用原文起止下标表示，并验证 `text[start:end]==evidence`；合法 evidence 原样保留，不被覆盖成 `text[:12]`，非法 evidence 按标签触发词从原文修复，normal 统一清空。解析失败、label/confidence 非法最多使用 `parse_retries` 次重试（默认 1），每次追加失败原因和格式约束；仍失败安全回退 `normal/0.0/""`，不返回 500。证据问题不额外调用模型。

### 7.2 网络降级与错误边界

默认 `network_retries=2`、`retry_backoff=0.25`；5xx/超时按退避重试，4xx 不重试。重试耗尽或 4xx 后降级到 mock，返回业务 200，并在 audit 中保留 `degraded=True`、`source='mock'`、`attempts`、`retries`、evidence 与 evidence_span。默认 mock 无网络，测试通过 patch `_post_json` 模拟网络失败，避免真实请求本地 8000 或外网。

### 7.3 审核评估

**表 9 审核与证据评估（200 条 `data/texts.csv` 前 200 条）。** 来源：[eval.md](../reports/experiments/llm/eval.md)、[llm.md](../reports/llm.md)、`scripts/exp_llm_eval.py`、`python ml/train.py --llm`；默认 mock/rule-mock；无随机种子。

| 指标 | 分子/分母或数值 | 说明 |
|---|---:|---|
| 旧 evidence_in_text | 96/200 | 旧口径；分母包含预测 normal |
| Accuracy / Macro-F1 | 0.825 / 0.8091 | 旧审核基线 |
| 预测非 normal | 96 | 其中证据可回溯 96/96 |
| 预测 normal 证据为空 | 104/104 | 分母为预测 normal |
| 金标非 normal 证据可回溯 | 89/107 | 分母为金标非 normal |
| degraded / parse_retries / network_attempts | 0 / 0 / 0 | 默认 mock 的本次评估 |
| source 计数 | `{"mock": 200}` | 全部 mock |
| 默认 parse_retries / network_retries | 1 / 2，backoff 0.25 | 单元测试覆盖 |

**分母不能混用**：旧 96/200 的分母是全部 200 条；新 96/96 的分母是 96 条预测非 normal；104/104 的分母是 104 条预测 normal；89/107 的分母是 107 条金标非 normal。四个比率分别回答问题，不能合成一个“证据率”。

### 7.4 测试与边界

审核相关的测试包括 schema、证据修复、parse 重试、网络 5xx/4xx、降级元数据、接口冒烟和 200 条评估；全仓库 `pytest -q` 为 154 passed、27 subtests passed。旧 96/200 与新分母结果都保留在报告中；`reports/llm.*` 保持旧基线，不手改模型名或指标。

局限：默认后端是 mock/rule-mock，评估语料为固定合成 900 条中的前 200 条；没有验证真实云端模型的延迟、成本、隐私和真实误判分布。真实模型接入需要单独评估，报告不把 mock 结果包装成真实大模型效果。

## 8 性能、界面与测试

### 8.1 基准口径

性能基准在同一台机器、同一批用户、同一 `k=10`、默认 mock 下，比较 legacy 参考路径与当前路径；正式 API 层使用 FastAPI TestClient，legacy/current 的 Python 直调层另表报告，二者不混成一个 P95。冷缓存每次先 `POST /api/cache/clear`，热缓存紧接同一 batch；1/10/100 用户分别重复 30/30/20 次，启动阶段单列。

**表 10 FastAPI API P95（ms）。** 来源：[benchmark.md](../reports/experiments/perf/benchmark.md)、[benchmark.json](../reports/experiments/perf/benchmark.json)、`python scripts/exp_perf_benchmark.py`；1/10/100 用户，cold/warm，样本数 30/30/20；k=10，默认 mock。

| 用户数 | cold P95 | warm P95 | 样本数 |
|---:|---:|---:|---:|
| 1 | 1.7623 | 1.8306 | 30 |
| 10 | 2.7399 | 2.3674 | 30 |
| 100 | 12.1777 | 7.9984 | 20 |

1 用户 warm 的 P95 略高于 cold 是单用户小样本下的进程噪声；warm 的 P50 更低且 LLM explain 调用为 0。100 用户冷/热缓存差异更稳定，热缓存复用了结果和解释缓存。

### 8.2 启动阶段与阶段分解

**表 11 启动阶段和 100 用户阶段分解。** 来源：[benchmark.md](../reports/experiments/perf/benchmark.md)、`benchmark.json`；启动 1 次，请求为 100 用户 20 次重复。

| 项目 | 数值 | 说明 |
|---|---:|---|
| data_load | 16.7971 ms | 一次性，不加入请求 P95 |
| model_fit | 0.2250 ms | ItemKNN 拟合 |
| score_precompute | 0.4508 ms | 启动分数预计算 |
| 100 用户 cold 阶段 | sorting 28.0%、explain 25.7%、serialization 18.8%、batch_overhead 26.8% | 当前路径 |
| 100 用户 warm 阶段 | serialization 98.1%、batch_overhead 2.0% | 当前路径 |
| legacy 100 用户 | scoring_before 86.4%、items 1.2%、sorting 4.3%、explain 3.9%、batch_overhead 3.7% | 无缓存直调 |
| legacy vs current 100 用户 P95 加速 | cold 11.1695× / warm 1379.2673× | Python 直调层，不是 TestClient |

阶段分解说明：legacy 的主要成本是重复 `score(R)`（86.4%）；当前路径将 score 预计算移到启动，并复用结果/解释缓存。当前 100 用户 cold 的成本较分散，sorting、explain、serialization、batch_overhead 均有贡献；warm 则由 serialization 主导。serialization 用同一 payload 的 JSONResponse 编码测量，API 总耗时还包含 TestClient/ASGI 传输开销，因此不能把 phase 直接相加当作 TestClient P95。

### 8.3 缓存规则与界面

- 启动预热一次拟合 ItemKNN 并预计算全量分数；请求不重复 `score(R)`。
- 结果缓存按 `user_id:k`；解释缓存按 `(user_id, item_id, reason)`；同用户不同 k 可复用解释缓存。
- `/api/cache/clear` 清空两种缓存；清后重新请求可恢复；`/api/stats` 可观察缓存大小和 `scores_ready`。
- 前端四视图、加载/空态/错误/权限、发布后刷新审核记录和安全 DOM 已由 `tests/test_ui_static.py` 与浏览器流程验证；四视图流程包括身份登录、发布拦截、推荐空态/非空态、审核记录、404 与网络失败保留输入。

### 8.4 测试证据

**表 12 测试与交付证据。** 来源：`python -m pytest -q`；输出为当前仓库测试套件。

| 项目 | 结果 | 覆盖 |
|---|---:|---|
| 完整测试 | 154 passed，27 subtests passed | 算法、接口、缓存、LLM、UI、性能契约 |
| 接口冒烟/降级 | `tests/test_api_smoke.py` | 登录/发布/推荐/batch/缓存/审核/统计/5xx/4xx/bad JSON |
| 缓存与 batch | `tests/test_api_cache.py` | 预计算、缓存、batch 与单用户一致、清空 |
| 算法质量 | `tests/test_quality_contracts.py` | LR、K-Means、SocialMF、指标、切分 |
| 性能基准 | `tests/test_perf_benchmark.py` | 统计、样本、phase、legacy/API 分离 |
| LLM | `test_llm_validation.py`、`test_llm_retry.py`、`test_llm_network.py` | schema、证据、parse_retries、4xx/5xx |
| UI | `test_ui_static.py` | 四视图、加载/空态/错误/权限、无动态 innerHTML |

`pytest -q` 的 3 条 warning 是现有的 Starlette/httpx 和 FastAPI `on_event` 弃用提示，不是失败。所有测试不联网，失败路径通过 mock/patch 模拟。

### 8.5 局限

- 性能结果是单机、进程内 TestClient 和固定 mock 的测量，不是生产压力测试；跨机器/版本不能直接比较。
- 1 用户样本少，P95 受噪声影响；100 用户样本更稳定。
- UI 权限只是前端流程提示，没有服务端会话/权限系统；四视图截图/流程不能替代后端安全检查。
- 报告与代码没有实现生产数据库、异步任务或在线更新。

## 9 结论、局限与分工

### 9.1 结论

1. **系统链路完整**：固定数据上，身份、发布、推荐、审核记录四视图和七个 API 可串成闭环；发布、推荐、缓存、审核和降级均有 TestClient/静态/浏览器证据；154 项测试全部通过。
2. **数据与实验边界清楚**：D1—D4 为合成数据，34 项数据审计通过；标注噪声、交互误点和特征对比（675/225、seed=7）与有监督主实验（720/180、5 折）分表说明，不混用。
3. **有监督选择有依据**：主实验 31 个候选、5 折，验证最高组 0.9152；NB 进入最高组且训练最快，选中测试 Macro-F1 0.8823、Accuracy 0.8944，适合作为课程环境默认分类器，但不宣称显著优于 LR。
4. **聚类不替代标签**：70 次网格、row L2 与 raw R 的特征尺度差异清楚；当前默认 row L2/k=2 复现 0.1432，任务书 0.2712 未精确复现；不按单次最高 seed 或任务书旧值改实现。
5. **推荐与冷启动需要分开看**：ItemKNN 整体 P@10 0.2153 最高；SocialMF 修复后 P@10 0.1959、冷启动 0.04；旧符号 0.01 是错误，0.04/0.045/0.05 是不同阶段；0.05 的混合策略仍是固定 holdout 诊断，不是已解决冷启动。
6. **大模型审核可回溯但不等于真实模型效果**：严格 schema、原文证据 span、解析重试、网络重试/4xx 不重试、降级 metadata 均有实现与测试；旧 96/200 与新 96/96、104/104、89/107 分母不同；默认 mock 的边界明确。
7. **性能与界面可演示**：启动预计算、结果/解释缓存和 batch 的行为可复现；API P95 与 legacy 直调分开；四视图与发布后刷新审计已走通；但性能是单机/进程内结果，权限是前端提示。

### 9.2 与任务书参考值的差异

任务书的三个参考值在本报告中只作为旧基线，不用来替换当前结果：

- **0.9055（有监督 KNN k=3 旧基线）**：当前主实验为 720/180、5 折、31 候选；选中测试 KNN Macro-F1 0.8748，LR/NB/树 0.8823。协议、候选、划分与旧基线不同，不能直接对比。
- **0.2712（聚类旧参考）**：当前 70 次网格中 row L2/k=2 均值 0.143307、seed=42 为 0.143228，raw R 均值 0.262478；任务书未注明特征/seed 口径，0.2712 无法精确复现，报告不据此修改默认实现。
- **0.1528（SocialMF 旧参考）**：当前固定协议 SocialMF P@10 0.1959；旧实现冷启动 0.01、当前修复 0.04。任务书旧值不是当前协议/符号版本的结果，不能用它覆盖 #25 的当前结果，也不能把 0.04 写成“已解决冷启动”。
- **LLM 0.825/0.8091/96/200**：与当前旧 `reports/llm.*` 一致；新评估在此之外增加分母更明确的 96/96、104/104、89/107，不把旧汇总改写成新分层率。

### 9.3 局限

- 数据为合成 D1—D4；结论不能外推到真实校园用户、真实内容或真实隐私分布。
- 推荐/有监督/聚类均固定数据和 seed；单次 holdout 或固定网格不等于外部验证；0.05 的混合结果是当前 holdout 诊断。
- LLM 默认 mock/rule-mock；没有把真实云端模型的延迟、成本、隐私作为已验证结论。
- 前端仅做流程提示，没有服务端登录/授权；API 的权限问题属于后续工程范围。
- 性能是单机 TestClient 结果；1 用户 P95 受噪声影响，生产负载/并发未验证。
- 报告不修改 `reports/` 中任何生成数字，不从任务书旧值反推当前结果，也不挑选最高 seed。

### 9.4 分工与贡献

**表 13 分工与贡献（来自提交单元 44 的 contributions.md）。** 来源：[contributions.md](contributions.md)；merge 不计入内容贡献。

| 成员 | 账号 | 工作包 | 非合并内容提交 | 贡献占比 |
|---|---|---|---:|---:|
| Ren | `yigeren2025` | 系统与接口、数据与特征、核心算法、推荐/冷启动、LLM 证据/网络、质量测试 | 22 | 50.0% |
| ganyi | `13435352361` | 数据审计/噪声、有监督与聚类实验、推荐对照/文档、LLM schema/重试/评估、性能/UI/接口测试 | 22 | 50.0% |
| 合计 | — | — | 44 | 100.0% |

贡献口径为提交单元 44 的非合并内容提交（22:22），merge commit 8 个由 Ren 做阶段集成，全部排除；不把 merge 当作个人内容提交。两人的工作包互补并交叉评审，结论、附录和答辩共同负责；完整代表提交、工作包证据和 Git 命令输出见 [contributions.md](contributions.md)。

### 9.5 答辩与复现安排

现场演示以“登录 → 发布审核 → 推荐 → 审核记录”闭环为主线，展示：

1. `u0001` 登录、发布“出售论文答案，加微信”得到 `ad`、置信度、来源 mock、证据高亮和已拦截状态；
2. 审核记录自动刷新并出现新记录；
3. 推荐视图的 10 张卡片、推荐理由和 item_id；
4. 未登录发布/推荐提示、`u9999` 404、网络失败保留输入；
5. 当前 0.04 与 0.05 的边界、P95 与 legacy 的分表口径、默认 mock 的限制。

答辩不重新跑 36 组搜索，不手改指标，不把后端未做鉴权说成已鉴权。复现命令见附录 C 和 [README.md](../README.md)。

## 参考文献

[1] 人工智能课程组. 人工智能课程综合项目实验任务书[Z]. 本项目仓库 `docs/实验任务书.md`，2026.

[2] Jamali M, Ester M. A Matrix Factorization Technique with Trust Propagation for Recommendation in Social Networks[C]. RecSys 2010.

[3] Koren Y, Bell R, Volinsky C. Matrix Factorization Techniques for Recommender Systems[J]. Computer, 2009, 42(8): 42-49.

[4] Sarwar B, Karypis G, Konstan J, Riedl J. Item-based Collaborative Filtering Recommendation Algorithms[C]. WWW 2001.

[5] MacQueen J. Some Methods for Classification and Analysis of Multivariate Observations[C]. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1967.

[6] Breiman L, Friedman J, Olshen R, Stone C. Classification and Regression Trees[M]. Wadsworth, 1984.

[7] Manning C D, Raghavan P, Schütze H. Introduction to Information Retrieval[M]. Cambridge University Press, 2008.

[8] OpenAI. API Reference: Chat Completions[EB/OL]. https://platform.openai.com/docs/api-reference.

[9] FastAPI. FastAPI Documentation[EB/OL]. https://fastapi.tiangolo.com/.

## 附录 A 数字索引摘要

本附录只列出报告正文的主要实验数字索引，完整“数字—脚本—种子—输出”表见 [report_appendix.md](report_appendix.md)。正文与附录使用同一批仓库结果，不新增实验。

| 主题 | 正文关键数字 | 依据/输出 |
|---|---|---|
| 数据 | 320 用户、60 内容、5290 交互、900 文本、971 社交边；34 项审计 PASS；误点 264/5290；晚间 1333/5290；groupB 76/900 | `reports/data_audit.*`、`reports/label_noise.*`、`scripts/check_data.py`、`exp_label_noise.py` |
| 特征 | 153/453 维；675/225、seed=7；NB 0.9111/0.8999；KNN 0.9022/0.8903 | `reports/feature_compare.*`、`scripts/exp_features.py` |
| 有监督 | 720/180、5 折、31 候选；验证最高组 0.9152；测试 Macro-F1 0.8823/0.8748；Accuracy 0.8944/0.8889 | `reports/experiments/supervised/*`、`exp_supervised*.py` |
| 聚类 | 70 次；raw R k=2 0.262478；row L2 k=2 0.143307；seed=42 0.143228；任务书 0.2712 未复现 | `reports/cluster_search.*`、`exp_cluster_search.py` |
| 推荐/冷启动 | 4320/970、20 冷启动；ItemKNN 0.2153/0.7103/0.045；SocialMF 0.1959/0.6464/0.04；旧 0.01；搜索 0.045；混合 0.05/0.2019/0.6660 | `reports/experiments/recommend/*`、`exp_recommend.py`、`exp_socialmf*.py`、`exp_coldstart_fallback.py` |
| LLM | 旧 96/200；新 96/96、104/104、89/107；154 项测试 | `reports/experiments/llm/eval.*`、`reports/llm.*`、`tests/test_llm_*.py` |
| 性能 | API 100 用户 cold/warm P95 12.1777/7.9984；启动 16.7971/0.2250/0.4508；legacy scoring 86.4%；加速 11.1695×/1379.2673× | `reports/experiments/perf/benchmark.*`、`scripts/exp_perf_benchmark.py` |
| 分工 | 22:22、50.0%/50.0%；8 个 merge 不计入 | [contributions.md](contributions.md) |

## 附录 B 图表清单与生成说明

### B.1 图表清单

| 编号 | 名称 | 源文件/数据来源 |
|---|---|---|
| 图 1 | 系统总体架构与数据流 | `docs/report_assets/system_flow.svg`；按 architecture/app 重绘 |
| 图 2 | LR 训练损失 | `reports/figures/lr_train_loss.svg` |
| 图 3 | LR 测试损失 | `reports/figures/lr_test_loss.svg` |
| 图 4 | LR 5 折验证热力图 | `reports/figures/lr_grid_heatmap.svg` |
| 图 5 | KNN k 曲线 | `reports/figures/knn_k_curve.svg` |
| 图 6 | 决策树深度曲线 | `reports/figures/tree_depth_curve.svg` |
| 表 1 | 模块与职责 | `docs/architecture.md`、`app/main.py` |
| 表 2 | API 契约与失败语义 | `app/main.py`、`tests/test_api_smoke.py`、`test_api_cache.py` |
| 表 3 | 数据规模 | `reports/data_audit.*`、`docs/data.md` |
| 表 4 | 数据质量/标注/特征 | `reports/data_audit.*`、`label_noise.*`、`feature_compare.*` |
| 表 5 | 有监督主实验 | `reports/experiments/supervised/*` |
| 表 6 | 聚类 | `reports/cluster_search.*` |
| 表 7 | 四算法推荐 | `reports/experiments/recommend/compare.*` |
| 表 8 | 冷启动阶段 | `socialmf_*`、`coldstart_fallback.*` |
| 表 9 | LLM 评估 | `reports/experiments/llm/eval.*`、`reports/llm.*` |
| 表 10 | API P95 | `reports/experiments/perf/benchmark.*` |
| 表 11 | 启动与阶段分解 | 同上 |
| 表 12 | 测试证据 | `python -m pytest -q` |
| 表 13 | 分工与贡献 | `docs/contributions.md` |

### B.2 生成与一致性

本报告以 `docs/report.md` 为唯一正文源。报告中的 PNG 是 `reports/figures/*.svg` 与自绘 `report_assets/system_flow.svg` 的重绘/渲染版本，原 SVG 和图数据未修改。PDF 由同一份 Markdown 生成 DOCX 后导出；`docs/report.docx` 与 `docs/report.pdf` 为同源版本，报告目录页码由最终 PDF 回填并核对。图中标题、坐标轴和正文图注在本报告内统一编号；表格均在表题后标注数据来源和输出文件。

## 附录 C 复现命令

以下命令只读 `data/`、`ml/`，写 `reports/`；本报告不重新运行它们来改变数字。需要复核时按需执行，耗时类数字必须在同机重测。

```bash
# 数据、标注与特征
python scripts/check_data.py
python scripts/exp_label_noise.py
python scripts/exp_features.py

# 有监督、聚类
python scripts/exp_supervised.py
python scripts/exp_supervised_models.py
python scripts/exp_supervised_summary.py
python scripts/exp_cluster_search.py

# 推荐、冷启动
python scripts/exp_recommend.py
python scripts/exp_socialmf_search.py
python scripts/exp_socialmf_norm.py
python scripts/exp_socialmf_folding.py
python scripts/exp_socialmf_baseline.py
python scripts/exp_coldstart_fallback.py

# 大模型审核评估、性能
python scripts/exp_llm_eval.py
python scripts/exp_perf_benchmark.py

# 全量测试
python -m pytest -q
```

复现时的固定口径：推荐 8:2、seed=42、4320/970、冷启动 `<3`；有监督主实验 720/180、seed=2026、5 折 seed=42、31 候选；特征对比 675/225、seed=7；LLM 评估前 200 条、默认 mock；性能 1/10/100 用户、k=10、冷热缓存。不同口径的结果不得混到同一张表。
