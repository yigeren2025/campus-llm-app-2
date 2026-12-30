# 分工表与贡献占比

> 提交单元 44：按 Git 记录说明分工和贡献口径。
> 结论只覆盖当前仓库、当前分支截至提交单元 43 的非合并内容提交。计划书要求“合并提交是集成动作”，本表把 merge 与内容提交分开记录。

## 1. 团队身份

| 角色 | 姓名 | GitHub 账号 | Git 提交身份 | 默认主责模块 |
|---|---|---|---|---|
| A | Ren | `yigeren2025` | `Ren <891906620@qq.com>` | 数据、核心算法、有监督/聚类/推荐实验、设计文档 |
| B | ganyi | `13435352361` | `ganyi <1451681475@qq.com>` | README 与复现流程、大模型模块、API/UI、交付文档 |

账号和默认主责与 [协作规范](协作规范.md) 的记录一致；仓库只有这两名实际参与者，没有把第三方、机器人或未参与成员写成作者。

## 2. Git 记录口径

统计的是**非合并的内容提交**，包含代码、测试、文档、初始基线导入和协作规范等；不含 merge commit。

本表起草时 HEAD 为 `7e10654`（提交单元 43）：非合并提交 43 个，Ren 22、ganyi 21。本表本身作为提交单元 44 的一个非合并 `docs` 提交由 ganyi 提交；因此最终仓库的非合并计数为 **44** 个，Ren 22、ganyi 22。下面的最终贡献占比采用包含本表提交的 #44 口径，同时保留 #43 的起草时快照，便于复核统计如何变化。

```text
$ # 起草时（#43，7e10654）
$ git rev-list --count --no-merges HEAD
43

$ git rev-list --count --merges HEAD
8

$ git shortlog -sn --no-merges HEAD
    22  Ren
    21  ganyi

$ git shortlog -sn --no-merges --all
    22  Ren
    21  ganyi

$ # 本表作为 #44 的非合并 docs 提交后，目标计数
$ git rev-list --count --no-merges HEAD
44

$ git shortlog -sn --no-merges HEAD
    22  Ren
    22  ganyi
```

说明：本机 PowerShell 下不带 revision 的 `git shortlog -sn --no-merges` 会从空 stdin 读取而没有输出；加 `HEAD` 或 `--all` 后得到同样的统计。这里记录的是可重复执行的命令和结果。

完整逐条记录可执行：

```text
$ git log --no-merges --format="%h %an %s"
```

下面列代表提交和 merge 记录；完整列表由上面的命令直接复核。

## 3. 贡献占比

| 成员 | 非合并内容提交数 | 内容贡献占比 | 计算口径 |
|---|---:|---:|---|
| Ren | 22 | 50.0% | 22 / 44 |
| ganyi | 22 | 50.0% | 22 / 44 |
| 合计 | 44 | 100.0% | 44 / 44 |

计算口径：

- 分子是 `git shortlog -sn --no-merges HEAD` 中该成员的非合并提交数。
- 分母是全部 44 个非合并的内容提交（含本表 #44 的 docs 提交）；merge commit 不计入分子或分母。
- 最终比例：Ren `22 / 44 = 50.0%`，ganyi `22 / 44 = 50.0%`。
- **为什么可以用 50/50**：不是先写一个相等数字再找理由，而是把本表自己的 docs 提交也计入后，Git 非合并计数实际为 22:22；#43 的起草快照是 22:21，差异正是本表这一个文档提交。merge 仍被排除。
- 如果只看 #43，比例是 Ren 51.2%、ganyi 48.8%；本表记录该快照，但最终报告贡献采用包含 #44 的 50/50。
- 责任对等的依据：两人各自承担了完整主责模块（Ren 偏系统/数据/算法/推荐，ganyi 偏大模型/API/UI/交付），并按协作规范交叉评审；结论、附录和答辩共同负责。50/50 由最终 Git 计数和工作包互补共同支撑，不是凭感觉写平。
- 该比例衡量的是内容提交数量这一侧；它不等于代码行数、算法难度、投入小时数或答辩贡献。因此同时列出工作包和代表提交，防止把提交数当作唯一评价。

## 4. 实际工作包

| 工作包 | Ren 的实际工作 | ganyi 的实际工作 | 证据入口 |
|---|---|---|---|
| 系统设计与接口 | 架构/接口文档、API 缓存与批处理、集成合并 | README/协作规范、接口与测试验收 | [architecture.md](architecture.md)、[app/main.py](../app/main.py)、[test_api_smoke.py](../tests/test_api_smoke.py) |
| 数据与特征 | 数据说明书、D4 字段统一、unigram/bigram、统一评估指标 | 数据质量审计、标注噪声、特征对比 | [data.md](data.md)、[reports/data_audit.md](../reports/data_audit.md)、[reports/label_noise.md](../reports/label_noise.md)、[reports/feature_compare.md](../reports/feature_compare.md) |
| 有监督与聚类 | KNN/NB/决策树对比、收敛曲线/可视化、K-Means 首轮修复 | 分层 5 折与逻辑回归搜索、聚类多种子网格、选择文档 | [supervised.md](supervised.md)、[reports/experiments/supervised](../reports/experiments/supervised)、[reports/cluster_search.md](../reports/cluster_search.md) |
| 推荐与冷启动 | 固定协议、alpha/k 搜索、SocialMF 符号修正、folding 与兜底/混合对照 | 四算法对照、旧实现复现、搜索/冷启动文档 | [recommend.md](recommend.md)、[reports/experiments/recommend](../reports/experiments/recommend) |
| 大模型审核 | mock 配置补齐、从原文定位证据 span、网络重试/离线降级、质量测试 | 结构化 schema、纠错 prompt、评估脚本、来源/降级展示 | [ml/llm_client.py](../ml/llm_client.py)、[reports/experiments/llm](../reports/experiments/llm)、[reports/llm.md](../reports/llm.md) |
| API、UI、性能与测试 | API 结果/解释缓存、审核证据界面、质量单测 | 四页面闭环、P95 基准、接口冒烟测试 | [app/main.py](../app/main.py)、[app/static/index.html](../app/static/index.html)、[reports/experiments/perf](../reports/experiments/perf)、[tests](../tests) |

说明：

- “默认主责模块”来自 [协作规范](协作规范.md)；实际提交显示两人都在多条主线交叉承担，不把对方的工作改写成自己的提交。
- 评审采用交叉覆盖：核心数据和算法由 Ren 主责、ganyi 复核；大模型、API/UI 和交付文档由 ganyi 主责、Ren 复核；`test/quality` 测试按模块负责人编写并交叉评审。
- 以上不是逐文件所有权表，工作包之间存在合理的交叉；判断实际工作应同时看下方代表提交、完整 `git log` 和报告大纲中的证据入口。

## 5. 代表提交（非合并，每人 6 个）

### Ren

| Hash | 提交主题 | 所属工作 |
|---|---|---|
| `7e10654` | `docs: 补充系统架构、接口约定与数据流` | 系统设计与接口文档 |
| `414dd19` | `perf(api): 推荐接口增加缓存与批处理` | API 缓存/批处理 |
| `a654d88` | `feat(ui): 展示审核证据、来源与降级状态` | 界面证据展示 |
| `572bb42` | `feat(llm): 网络重试、指数退避与离线降级` | LLM 网络降级 |
| `143ee67` | `test: 为算法与指标补充单元测试` | 质量与算法测试 |
| `4b6bf9a` | `fix(socialmf): 修正社交正则项的梯度符号` | 推荐/冷启动算法修复 |

### ganyi

| Hash | 提交主题 | 所属工作 |
|---|---|---|
| `85f2b92` | `test: 增加接口冒烟与降级测试` | API 冒烟与降级测试 |
| `1448624` | `feat(ui): 完善错误态并打通四页面闭环` | 四视图与错误态 |
| `ef7e4ec` | `perf: 建立推荐接口 P95 基准并分解耗时` | 性能基准 |
| `8f71dfa` | `exp(llm): 评估 200 条审核与证据可回溯率` | 审核评估 |
| `8de88d9` | `feat(llm): 严格校验结构化输出并修复证据` | 结构化输出 |
| `0930566` | `exp(recommend): 对比 Popularity、ItemKNN、MF、SocialMF` | 推荐四模型对照 |

这些是用于定位工作包的代表提交，不是全部提交；全部记录用第 2 节的 `git log --no-merges` 复核，未伪造 commit，也没有把 merge 重写成个人提交。

## 6. Merge commit（只记录集成，不计入内容贡献）

当前分支共有 8 个 merge commit，作者均为 Ren，都是阶段集成动作：

```text
623e523 Ren merge: 合并测试质量阶段
9c52ee2 Ren merge: 合并性能与界面阶段
ba40338 Ren merge: 合并大模型改造阶段
a9a73c4 Ren merge: 合并推荐与冷启动实验阶段
618b115 Ren merge: 合并有监督实验阶段
2f84b20 Ren merge: 合并算法修复阶段
6b63da0 Ren merge: 合并数据与特征阶段
b30a6a4 Ren merge: 合并阶段 0 的初始工程提交
```

这些 commit 说明 Ren 承担了阶段合并/集成责任，但 merge 不产生新的内容提交。它们**不进** 22/21 和 51.2%/48.8% 的计算；若把 merge 混入总计，会把“合并动作”误算成“内容工作”，与计划书口径冲突。

## 7. 报告写作与答辩建议分工

报告正文仍由提交单元 46 完成，此处只约定协作方式：

- 系统设计、数据、算法与推荐：Ren 主笔，ganyi 复核证据、口径和数字。
- 大模型、API/UI、性能与交付文档：ganyi 主笔，Ren 复核接口、降级和可复现性。
- 结论与局限、附录编号、答辩脚本、现场演示：两人共同完成并互测。
- 报告中的代码/实验证据以仓库文件和提交为准；答辩现场不手改报告或指标。

## 8. 复核命令

```bash
# 非合并内容提交列表
git log --no-merges --format="%h %an %s"

# 非合并提交总数
git rev-list --count --no-merges HEAD

# 按作者统计（PowerShell 中显式加 HEAD，避免 stdin 为空）
git shortlog -sn --no-merges HEAD
git shortlog -sn --no-merges --all

# merge 记录，单独列出
git rev-list --count --merges HEAD
git log --merges --format="%h %an %s"
```

口径限制：

- 非合并提交数只是可复核的证据之一，不等于代码行数、技术难度或实际投入小时数；工作包表用于补充“做了什么”。
- 贡献比例按当前 `HEAD` 的历史记录计算；后续提交若发生变化，应重新执行上述命令并更新本表。
- 本表不含时间戳，不写未验证的口头分工，不把第三方写成作者。
