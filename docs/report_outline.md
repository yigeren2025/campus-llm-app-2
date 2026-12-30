# 课程项目报告提纲

> 提交单元 44：报告提纲、分工表与贡献占比。
> **本文只是提纲，不是成品报告。** 最终正文、目录页码、PDF 留到提交单元 46；所有实验数值留到提交单元 45 的对照附录和 46 的正文，不在本提纲预写。
> 评分依据：[实验任务书](实验任务书.md) 的六个维度。

## 0. 摘要与目录占位

### 摘要（#46 填写）

- 待写：研究背景与问题、数据与系统、主要方法、实验设计、主要结果、局限与结论。
- 不在此处抄写最终指标；摘要中的数字必须来自 #45 的对照附录。
- 关键词占位：推荐系统；社交正则；冷启动；内容审核；大模型结构化输出；可解释性；性能基准。

### 目录（#46 生成）

1. 系统设计与总体目标
2. 模块边界与接口契约
3. 数据与标注质量
4. 有监督学习与超参数选择
5. 聚类与无监督分析
6. 推荐算法与冷启动
7. 大模型审核、证据与降级
8. 性能、缓存、界面与测试
9. 结论、局限与分工
10. 参考文献
11. 附录

## 1. 评分表对齐总览

| 评分维度 | 分值 | 章节 | 仓库证据入口 |
|---|---:|---|---|
| 需求与系统设计 | 10 | 第 1、2 章 | [architecture.md](architecture.md)、[app/main.py](../app/main.py) |
| 数据与特征工程 | 15 | 第 3 章 | [data.md](data.md)、[data_audit.md](../reports/data_audit.md)、[label_noise.md](../reports/label_noise.md)、[feature_compare.md](../reports/feature_compare.md) |
| 算法与超参数实验 | 25 | 第 4、5、6 章 | [supervised.md](supervised.md)、[recommend.md](recommend.md)、[reports/experiments/supervised](../reports/experiments/supervised)、[reports/experiments/recommend](../reports/experiments/recommend) |
| 大模型与可解释性 | 15 | 第 7 章 | [ml/llm_client.py](../ml/llm_client.py)、[eval.md](../reports/experiments/llm/eval.md)、[llm.md](../reports/llm.md) |
| 系统性能与完成度 | 15 | 第 8 章 | [benchmark.md](../reports/experiments/perf/benchmark.md)、[app/static/index.html](../app/static/index.html)、[tests/test_api_smoke.py](../tests/test_api_smoke.py) |
| 报告与答辩 | 20 | 第 9 章、附录、分工与答辩 | [contributions.md](contributions.md)、[README.md](../README.md)、[tests](../tests) |

评分表中的“数值结果”不在提纲中展开。每一章只写研究问题、方法口径、实验/证据入口和提纲级结论；具体表格、对照数值、复现命令的讲解由 #45 和 #46 完成。

## 2. 正文提纲

### 第 1 章 系统设计与总体目标

**对应评分点**：需求与系统设计（10，与第 2 章共同承担）。

- **研究问题**：系统如何把校园社群的数据、内容审核、推荐、可解释性和审核反馈串成一条可演示的链路？
- **方法与实验**：模块图、请求/数据流、启动与请求边界、固定数据集和离线演示约束；说明“为什么把模型拟合与打分预计算放在启动阶段、把请求层保持薄”的设计选择。
- **仓库证据**：[architecture.md](architecture.md)、[app/main.py](../app/main.py)、[README.md](../README.md)。
- **提纲级结论**：浏览器、FastAPI、`ml/` 和 `scripts/` 分层；审核与推荐共享固定数据结构；系统以离线可复现为首要边界。
- **局限**：固定合成数据；不包含生产级数据库、鉴权或在线学习；第 8 章的缓存与 UI 论证会继承这些边界。
- **#46 待写**：项目目标、需求拆解、模块图和设计取舍，不放最终实验数值。

### 第 2 章 模块边界与接口契约

**对应评分点**：需求与系统设计（10，与第 1 章共同承担）。

- **研究问题**：接口如何暴露主路径、错误状态、降级状态、缓存与批处理，而前端如何保持可解释且不越权？
- **方法与实验**：登录、发布审核、单用户推荐、batch、清缓存、审核记录、统计接口的请求/响应契约；400/404/降级 200 的语义；四视图和错误/空态/权限提示；前端只做流程提示这一边界。
- **仓库证据**：[architecture.md](architecture.md)、[app/main.py](../app/main.py)、[app/static/index.html](../app/static/index.html)、[test_api_smoke.py](../tests/test_api_smoke.py)、[test_ui_static.py](../tests/test_ui_static.py)。
- **提纲级结论**：接口契约可被 TestClient 覆盖；批量接口与单用户结果一致；降级通过 200 + `degraded` 表达，不是 500；前端权限不等于服务端鉴权。
- **局限**：没有持久化审计库、登录会话或服务端鉴权；默认 mock 是离线演示路径，真实供应商未在报告中当作已验证结果。
- **#46 待写**：接口表、错误码表、视图边界和测试入口。

### 第 3 章 数据与标注质量

**对应评分点**：数据与特征工程（15）。

- **研究问题**：D1—D4 的数据质量、标注来源与噪声如何影响后续有监督、聚类和推荐实验？
- **方法与实验**：数据说明书与字段字典；数据质量审计；`label_source` 第一/第二标注组的对齐与噪声比较；交互中的噪声标记；unigram/bigram 特征对比和可重复生成约束。
- **仓库证据**：[data.md](data.md)、[data_audit.md](../reports/data_audit.md)、[label_noise.md](../reports/label_noise.md)、[feature_compare.md](../reports/feature_compare.md)、[scripts/check_data.py](../scripts/check_data.py)、[scripts/exp_label_noise.py](../scripts/exp_label_noise.py)。
- **提纲级结论**：数据是合成、可复现的课程数据，不能当作真实校园统计；标注噪声和特征选择会改变下游结论，因此需要在结果解释中保留数据边界。
- **局限**：没有真实隐私数据、真实标注者；数据清洗/保留策略的影响需在 #45 的对照中量化。
- **#46 待写**：数据表、噪声对比、特征工程取舍及“哪些结论不能外推到真实数据”。

### 第 4 章 有监督学习与超参数选择

**对应评分点**：算法与超参数实验（25，与第 5、6 章共同承担）。

- **研究问题**：四类审核文本如何选择模型、特征和超参数，搜索过程如何避免只报一个“好听”的结果？
- **方法与实验**：候选模型/参数网格；分层 5 折；并列最高组的处理；朴素贝叶斯、逻辑回归、KNN、决策树的对照；训练收敛历史与可视化；与基线结果的对照入口。
- **仓库证据**：[supervised.md](supervised.md)、[supervised.md](../reports/supervised.md)、[models_search.md](../reports/experiments/supervised/models_search.md)、[summary.md](../reports/experiments/supervised/summary.md)、[scripts/exp_supervised.py](../scripts/exp_supervised.py)、[scripts/exp_supervised_models.py](../scripts/exp_supervised_models.py)。
- **提纲级结论**：完整搜索日志、5 折结果和选择规则共同支撑推荐方案；逻辑回归等模型的搜索区分度、泛化差异和结论边界需要在正文解释。
- **局限**：固定合成数据、固定切分和课程规模；不足以证明真实审核场景的泛化能力。
- **#46 待写**：候选网格、模型选择理由、评价指标和失败候选的解释；最终数值从 #45 取。

### 第 5 章 聚类与无监督分析

**对应评分点**：算法与超参数实验（25，与第 4、6 章共同承担）。

- **研究问题**：K-Means 的簇数 k、特征归一化和初始化稳定性如何选择？无监督结果能支持哪些结论，不能替代什么？
- **方法与实验**：多种子网格、silhouette、簇稳定性、纯度/NMI；对比“未归一化/归一化”和不同簇数；明确聚类不用于审核标签判定。
- **仓库证据**：[cluster_search.md](../reports/cluster_search.md)、[cluster.md](../reports/cluster.md)、[ml/cluster.py](../ml/cluster.py)、[tests/test_kmeans.py](../tests/test_kmeans.py)、[scripts/exp_cluster_search.py](../scripts/exp_cluster_search.py)。
- **提纲级结论**：聚类结果用于用户/行为结构分析；k 与特征预处理的选择必须有搜索证据；无监督不能替代有监督标签。
- **局限**：合成数据的簇结构是人为生成的；聚类稳定性不证明真实用户分群。
- **#46 待写**：k 选择、归一化对照、与有监督/推荐章节的关系，以及“无监督不用于标签判定”的边界。

### 第 6 章 推荐算法与冷启动

**对应评分点**：算法与超参数实验（25，与第 4、5 章共同承担）。

- **研究问题**：在固定留出协议和候选池下，Popularity、ItemKNN、MF、SocialMF 如何比较？SocialMF 的冷启动为何仍然困难，旧实现为何出现异常低值？
- **方法与实验**：
  - 固定 8:2 协议、候选池只排除训练交互、P@10/R@10 与冷启动定义；
  - 四模型对照；
  - 旧实现的符号错误复现、当前修复、社交项平滑与 dispersion 分析；
  - alpha/k/normalize 搜索、folding、邻居分数、热门兜底与混合策略；
  - 明确所有策略只用训练集拟合，结果属于固定 holdout 诊断。
- **仓库证据**：[recommend.md](recommend.md)、[protocol.md](../reports/experiments/recommend/protocol.md)、[compare.md](../reports/experiments/recommend/compare.md)、[socialmf_search.md](../reports/experiments/recommend/socialmf_search.md)、[socialmf_baseline.md](../reports/experiments/recommend/socialmf_baseline.md)、[coldstart_fallback.md](../reports/experiments/recommend/coldstart_fallback.md)、[scripts/exp_recommend.py](../scripts/exp_recommend.py)、[scripts/exp_socialmf_baseline.py](../scripts/exp_socialmf_baseline.py)、[scripts/exp_coldstart_fallback.py](../scripts/exp_coldstart_fallback.py)。
- **提纲级结论**：ItemKNN 的整体表现较强；SocialMF 在低交互冷启动上仍受信息不足限制；旧符号修复和后续搜索/混合只给出有限改善，不能写成“已解决冷启动”。
- **局限**：固定数据、固定 seed、单次 holdout；混合策略对其他数据集、冷启动规模和独立验证的泛化未验证；#29 的混合结果是诊断值，不是线上结论。
- **#46 待写**：协议、对照表、错误复现与原因分层；最终数字只从 #45 的推荐/冷启动附录引用。

### 第 7 章 大模型审核、证据与降级

**对应评分点**：大模型与可解释性（15）。

- **研究问题**：如何让结构化审核既能被程序消费，又能把每条判断回溯到原文，并在模型/网络失败时不拖垮业务？
- **方法与实验**：
  - label/confidence/evidence 的严格 schema；合法结果保留、normal 清空证据、非 normal 证据从原文修复；
  - `evidence_span` 的连续子串/高亮校验；
  - 解析失败最多重试一次、追加失败原因纠错提示、`retries` 统计与安全回退；
  - 网络重试/指数退避、4xx 不重试、失败降级到 mock 并保留 `source/degraded/attempts`；
  - 固定审核评估集的旧/新口径与按预测/金标分层；
  - 相关接口测试与降级测试。
- **仓库证据**：[ml/llm_client.py](../ml/llm_client.py)、[docs/architecture.md](architecture.md)、[eval.md](../reports/experiments/llm/eval.md)、[eval.json](../reports/experiments/llm/eval.json)、[llm.md](../reports/llm.md)、[test_llm_validation.py](../tests/test_llm_validation.py)、[test_llm_retry.py](../tests/test_llm_retry.py)、[test_llm_network.py](../tests/test_llm_network.py)。
- **提纲级结论**：严格输出、证据回溯和降级元数据都已落到接口和测试；评估应同时保留旧汇总口径与新的分层口径，避免把不同分母混成同一个“证据率”。
- **局限**：默认后端是 mock/rule-mock；评估文本是固定的合成语料；没有把真实云端模型的延迟/成本/隐私作为已完成结论。真实模型接入的外推需明确标注。
- **#46 待写**：schema/状态机、证据修复流程图、降级链路、评估口径与真实/模拟边界；数值从 #45 取。

### 第 8 章 性能、缓存、界面与测试

**对应评分点**：系统性能与完成度（15）。

- **研究问题**：预计算、结果缓存、解释缓存和 batch 对请求耗时有什么影响？界面如何把审核证据、推荐解释和失败状态呈现成可操作的闭环？
- **方法与实验**：
  - 同一机器、同一用户集合、同一 k、默认 mock 下的 legacy 参考 vs 当前路径；
  - API 层 P50/P95/P99（FastAPI TestClient）与 Python 直调层分开报告；
  - 启动阶段 data_load/model_fit/score_precompute 单列；
  - 请求阶段 sorting/explain/serialization/batch_overhead 分解；
  - 冷缓存清 result+explain cache、热缓存紧接同 batch 的语义；
  - 四个视图（身份/发布/推荐/审核记录）、加载/空态/错误/权限提示、发布后自动刷新审计；
  - 接口冒烟、缓存、batch、降级和 UI 静态安全测试。
- **仓库证据**：[benchmark.md](../reports/experiments/perf/benchmark.md)、[benchmark.json](../reports/experiments/perf/benchmark.json)、[app/static/index.html](../app/static/index.html)、[test_perf_benchmark.py](../tests/test_perf_benchmark.py)、[test_api_smoke.py](../tests/test_api_smoke.py)、[test_ui_static.py](../tests/test_ui_static.py)、[test_api_cache.py](../tests/test_api_cache.py)。
- **提纲级结论**：当前路径把重复 score 和重复 explain 从请求热路径移走，缓存/批处理行为可被测试覆盖；UI 四视图和错误状态形成可操作的闭环。API P95 与 legacy 参考层不能混写。
- **局限**：单机、进程内 TestClient、固定 mock、固定数据；不是生产压力测试；前端“请先登录”只是流程提示，不是服务端鉴权。
- **#46 待写**：性能表、阶段占比、缓存失效规则、四视图截图/流程、测试覆盖；最终数值从 #45 取。

### 第 9 章 结论、局限与分工

**对应评分点**：报告与答辩（20，含附录、分工与现场演示）。

- **研究问题**：哪些结论有仓库证据支持，哪些只能作为固定数据/固定协议下的课程实验结论？两人的实际分工如何用 Git 记录复核？
- **方法与实验**：汇总各章证据；统一口径差异；列出不能外推的边界；按非合并提交与工作包核对分工；准备现场复现和代码走查入口。
- **仓库证据**：[contributions.md](contributions.md)、[README.md](../README.md)、[test_api_smoke.py](../tests/test_api_smoke.py)、[scripts/run_all.sh](../scripts/run_all.sh)、各章报告入口。
- **提纲级结论**：系统链路、算法对照、LLM 证据/降级、缓存/界面和测试均有可定位证据；结论限于固定合成数据、固定 seed、单次 holdout 和课程环境。
- **局限**：跨数据集、真实生产鉴权、在线学习、真实大模型成本/隐私和大规模并发未验证；不能把课程实验写成生产结论。
- **分工**：[contributions.md](contributions.md) 记录账号、工作包、代表提交和计算口径；merge 是集成动作，不混入内容贡献。
- **答辩**：以“登录 → 发布审核 → 推荐 → 审核记录”闭环和错误/降级状态为主线，展示可复现证据，不重新手改指标。
- **#46 待写**：最终结论、答辩脚本、附录编号、页码和 PDF。

## 3. 参考文献（占位）

正式参考文献在 #46 按学校/课程格式补齐，提纲只列来源类型：

- [实验任务书](实验任务书.md) 与课程要求。
- 仓库内设计/数据/算法文档和实验报告（本提纲各章已给出入口）。
- SocialMF 的原始论文与推荐系统评价指标资料（#46 补全作者、年份、出处）。
- K-Means、逻辑回归、朴素贝叶斯、KNN、决策树等课程算法资料。
- 大模型结构化输出、OpenAI 兼容接口、失败重试/降级相关的官方文档（#46 补链接/版本）。
- 数据来源说明：本项目使用 [scripts/gen_data.py](../scripts/gen_data.py) 合成的课程数据，不引用外部真实数据集。

## 4. 附录（占位）

| 附录 | 内容 | 主要入口 |
|---|---|---|
| A | 数据质量审计、标注噪声与特征对比 | [data_audit.md](../reports/data_audit.md)、[label_noise.md](../reports/label_noise.md)、[feature_compare.md](../reports/feature_compare.md) |
| B | 有监督候选网格、5 折与选择日志 | [reports/experiments/supervised](../reports/experiments/supervised) |
| C | 聚类 k、归一化与稳定性搜索 | [cluster_search.md](../reports/cluster_search.md) |
| D | 推荐协议、冷启动与失败/混合策略 | [reports/experiments/recommend](../reports/experiments/recommend) |
| E | 审核评估、证据可回溯与降级验证 | [eval.md](../reports/experiments/llm/eval.md)、[llm.md](../reports/llm.md) |
| F | P95 基准、启动/请求阶段分解与 UI 流程 | [benchmark.md](../reports/experiments/perf/benchmark.md)、[app/static/index.html](../app/static/index.html)、[test_ui_static.py](../tests/test_ui_static.py) |
| G | 分工、贡献占比与 Git 记录说明 | [contributions.md](contributions.md) |
| H | 复现命令、环境与测试清单 | [README.md](../README.md)、[pytest.ini](../pytest.ini)、[tests](../tests) |

> 附录中的最终数值表由 #45 产出；本提纲不提前复制数值。数字—脚本—种子—输出对照见 [report_appendix.md](report_appendix.md)。UI 过程截图/流程记录可由当前页面复现，终稿中是否放入正文或附录由 #46 决定。

## 5. 提交单元 46 收尾清单

- [ ] 将本提纲扩写为正式正文，保持“问题→方法/实验→证据→结论/局限”的章节逻辑。
- [ ] 用 #45 的对照附录填入最终数值，并逐项写出分子/分母、seed、协议和统计口径。
- [ ] 生成目录、页码、参考文献编号和 PDF。
- [ ] 复核每章的证据链接可打开，图表与 JSON/CSV 在固定协议下可复算。
- [ ] 完成答辩脚本：登录、发布、推荐、审核记录及错误/降级演示。
- [ ] 在报告中明确模拟/真实、前端提示/服务端鉴权、固定数据/外部泛化四组边界。
- [ ] 不把 merge commit 算 personal 内容贡献；分工以 [contributions.md](contributions.md) 为准。
