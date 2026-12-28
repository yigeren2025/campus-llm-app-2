# 有监督模型：超参数选择与泛化差异

本文解释提交单元 20、21、22 已经生成的搜索日志，以及提交单元 23 的 5 张图；不新增训练、不重跑测试集、不引入日志之外的新数字。所有结论都只适用于当前固定数据、固定特征与固定切分协议。

## 1. 协议

- 数据：`data/texts.csv` 共 900 条，字符 unigram 特征 153 维。
- 第一次留出：按类别分层 80/20，`seed=2026`；训练 720 条、测试 180 条，测试集保留到最后。
- 训练集内验证：分层 5 折，`seed=42`；每折 576 条训练、144 条验证，每折四类齐全。
- 候选总数 31：
  - LogisticRegression：4 个 `lr` × 6 个 `l2` = 24 组；`epochs=400`，使用 mean 梯度。
  - KNN：`k=3/5/9`，共 3 组。
  - DecisionTree：`max_depth=3/6/10`，共 3 组。
  - GaussianNB：无超参数，1 组。
- 指标：5 折验证的 accuracy 与 Macro-F1；每个模型内部按验证 mean Macro-F1 选配置。
- 测试集：只在每个模型的选中配置确定后评估一次，只作事后对照，不参与配置选择、排名或提前停止。
- 低分项：保留全部 31 个候选，包括 LR `l2=0.5`、`l2=1.0` 与 DecisionTree `max_depth=3` 等低分组合，没有只保留前 10 行。

测试集 180 条的类别分布为 abuse 34、ad 38、normal 80、privacy 28。它是单次 holdout，不是交叉验证的测试均值。

来源：[summary.json](../reports/experiments/supervised/summary.json)、[summary.csv](../reports/experiments/supervised/summary.csv)、[summary.md](../reports/experiments/supervised/summary.md)。

## 2. 总体结果

### 2.1 五个关键问题的直接回答

| 问题 | 结论 |
|---|---|
| 为什么最终推荐 NB | 验证最高组按 4 位小数是 0.9152，包含 16 组 LR 与 GaussianNB，共 17 组。NB 在并列最高组中耗时最低、无超参数、实现最简单；最终测试不差于 KNN，并与 LR/树持平。 |
| 为什么不能只选最高分 | LR 的 24 组中有 16 组验证 mean Macro-F1 完全相同（原始 0.91524，std 0.013852）；上游 LR 只比 NB 多 0.00004，按 4 位展示同处 0.9152。这个差异远小于折间标准差，也没有唯一优势。 |
| 验证稳定性 | LR 最高组与 NB 的 std 都是 0.013852；KNN k=5 为 0.012730；树 depth=10 为 0.017552。KNN k=5 的 std 略低，但验证均值也更低；树 depth=3 的 std 只有 0.005266，却对应很低的验证均值 0.5749。 |
| 耗时与复杂度 | NB 0.002527s，LR 选中 0.074308s，树 depth=10 1.444489s，KNN k=5 0.057644s。NB 没有超参数，维护成本最低。 |
| 泛化差异 | 四个已测试的选中配置，测试 Macro-F1 都比验证均值低约 0.0275–0.0350。单次 holdout、样本规模和只测选中配置限制了结论，测试集不用于选参。 |

### 2.2 模型级验证与事后测试

| 模型 | 验证 mean Macro-F1 | 测试 Macro-F1 | 测试 Accuracy | mean sec |
|---|---:|---:|---:|---:|
| LogisticRegression（选中） | 0.91524 | 0.8823 | 0.8944 | 0.074308 |
| GaussianNB | 0.9152 | 0.8823 | 0.8944 | 0.002527 |
| DecisionTree depth=10 | 0.9098 | 0.8823 | 0.8944 | 1.444489 |
| KNN k=5 | 0.9098 | 0.8748 | 0.8889 | 0.057644 |

说明：

- `mean sec` 是上游日志中 5 折的 fit+predict 平均耗时；它依赖机器与运行环境，不能单独作为质量指标。
- LR 与 NB 的验证记录精度不同：LR 源记录是 `0.91524`，NB 源记录是 `0.9152`。本文不补造 NB 的第五位，也不把两者写成完全相等；按上游记录 LR 多 `0.00004`，按 4 位展示同处 `0.9152`。
- 测试列只填写上游已有且模型内选中的配置。KNN k=9、DecisionTree depth=3/6 等未在测试集上评估，不能用测试结果评价它们。
- 测试结果只作事后对照，不是选择依据。

验证稳定性（5 折的 Macro-F1 标准差）需要和均值一起读：

| 模型 | 验证 std Macro-F1 | 与均值的关系 |
|---|---:|---|
| LR 最高组（16 组） | 0.013852 | 均值 0.9152，各组相同 |
| GaussianNB | 0.013852 | 均值 0.9152 |
| KNN k=5 | 0.012730 | 均值 0.9098，略低但更集中 |
| DecisionTree depth=10 | 0.017552 | 均值 0.9098 |
| KNN k=3 | 0.014788 | 均值 0.9047 |
| KNN k=9 | 0.012730 | 均值 0.9098 |
| DecisionTree depth=3 | 0.005266 | 均值 0.5749，稳定但明显欠拟合 |
| DecisionTree depth=6 | 0.035663 | 均值 0.8893，波动最大 |

因此 NB 的优势不是“方差更小”：它与 LR 最高组的 std 相同。NB 的优势是并列最高验证均值下的低耗时、无超参数和低复杂度。

### 2.3 泛化差距与完整榜单

把验证 mean Macro-F1 与事后测试 Macro-F1 相减，四个选中配置的降幅为：

| 模型 | 验证 - 测试 Macro-F1 |
|---|---:|
| LogisticRegression（选中） | 0.03294 |
| GaussianNB | 0.0329 |
| DecisionTree depth=10 | 0.0275 |
| KNN k=5 | 0.0350 |

这些是单次 180 条 holdout 的描述性差距，不是置信区间。四个模型都出现了验证到测试的下降；KNN k=5 的降幅最大，树 depth=10 的降幅最小，但树也最慢。测试集只测一次，不能据此判断哪个模型在别的随机划分上一定更好。

完整 31 行排行榜、低分组合与精确的来源行号见 [summary.csv](../reports/experiments/supervised/summary.csv) 和 [summary.json](../reports/experiments/supervised/summary.json)。`summary.csv` 有 31 行数据，包含：

- LR `l2=0.5` 的 4 组：验证 mean Macro-F1 为 0.75878、0.75470、0.75074、0.75074；
- LR `l2=1.0` 的 4 组：0.39242、0.38640、0.38640、0.38376；
- DecisionTree depth=3：0.5749。

## 3. LR 网格：只能区分过于宽松和过于严格，不能给顶部 16 组排序

LR 网格为 `lr ∈ {0.05, 0.1, 0.2, 0.5}` × `l2 ∈ {0, 0.001, 0.01, 0.1, 0.5, 1.0}`，共 24 组。验证 mean Macro-F1 如下（保留源文件中的 5 位小数）：

| l2 | lr=0.05 | lr=0.1 | lr=0.2 | lr=0.5 |
|---:|---:|---:|---:|---:|
| 0.0 | 0.91524 | 0.91524 | 0.91524 | 0.91524 |
| 0.001 | 0.91524 | 0.91524 | 0.91524 | 0.91524 |
| 0.01 | 0.91524 | 0.91524 | 0.91524 | 0.91524 |
| 0.1 | 0.91524 | 0.91524 | 0.91524 | 0.91524 |
| 0.5 | 0.75878 | 0.75470 | 0.75074 | 0.75074 |
| 1.0 | 0.39242 | 0.38376 | 0.38640 | 0.38640 |

结论必须明确：

- 在 `l2 <= 0.1` 的 16 组中，4 个学习率的验证 mean Macro-F1 全部是 0.91524（按 4 位展示为 0.9152），std 都是 0.013852。这 16 组在当前网格中**没有可分辨的质量排序**。
- 网格只能区分“l2 过大造成明显退化”：`l2=0.5` 降到约 0.75，`l2=1.0` 降到 0.38–0.39。也就是说，它只能说明强 L2 正则导致欠拟合，不能说明 l2≤0.1 的哪个 lr/l2 更好。
- [summary.csv](../reports/experiments/supervised/summary.csv) 中这 16 组之间按 `mean_sec` 等规则产生的先后顺序，是并列后的定序，不是验证性能上的真实差距；不能用一个 LR 配置在 16 组内部的名次宣称它优于 NB 或其他 LR 配置。
- 当前选中的 LR 配置 `lr_0.05_l2_0.0` 只是这 16 个并列验证最高的配置之一。LR 的测试结果 0.8823/0.8944 与 NB、树 depth=10 相同，不支持“LR 唯一更优”的说法。

来源：[lr_search_summary.csv](../reports/experiments/supervised/lr_search_summary.csv)、[lr_grid_heatmap.svg](../reports/figures/lr_grid_heatmap.svg)、[summary.json](../reports/experiments/supervised/summary.json)。

### 3.1 LR loss 图与 5 折网格不是同一套实验

`reports/figures/lr_train_loss.svg` 和 `lr_test_loss.svg` 来自第 12 个提交的 `logreg_curves`，协议与第 20 个提交的 5 折搜索不同：

| 项目 | `logreg_curves` 曲线 | 第 20 个提交的 LR 5 折网格 |
|---|---|---|
| 划分 | 75/25 随机划分，seed=7，675/225 | 分层 80/20 holdout，seed=2026，720/180；训练集内 5 折 seed=42 |
| 配置数 | 4 组 | 24 组 |
| 配置 | `lr=0.05/l2=0.001`、`lr=0.5/l2=0.001`、`lr=0.5/l2=0.01`、`lr=0.5/l2=0.1` | 4 个 lr × 6 个 l2 |
| epochs | 200 | 400 |
| 用途 | 观察训练/测试损失曲线 | 验证集选参 |

因此，损失图只能作为第 12 个提交那一组独立运行的优化诊断，不能把它的曲线末端、测试准确率或损失值当作第 20 个提交 24 组网格的证据，也不能用它给 16 个并列 LR 配置排序。当前 5 折网格对应的图是 [lr_grid_heatmap.svg](../reports/figures/lr_grid_heatmap.svg)，不是两个 loss 图。

来源：[logreg_curves.csv](../reports/experiments/logreg_curves.csv)、[logreg_curves.json](../reports/experiments/logreg_curves.json)、[lr_train_loss.svg](../reports/figures/lr_train_loss.svg)、[lr_test_loss.svg](../reports/figures/lr_test_loss.svg)。

## 4. KNN、决策树与 GaussianNB

| 模型 | 配置 | 验证 mean Macro-F1 | 验证 std | 验证 mean Accuracy | mean sec | 测试 Macro-F1 | 测试 Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| KNN | k=3 | 0.9047 | 0.014788 | 0.9111 | 0.057098 | — | — |
| KNN | k=5 | 0.9098 | 0.012730 | 0.9153 | 0.057644 | 0.8748 | 0.8889 |
| KNN | k=9 | 0.9098 | 0.012730 | 0.9153 | 0.058510 | — | — |
| DecisionTree | depth=3 | 0.5749 | 0.005266 | 0.6694 | 0.230799 | — | — |
| DecisionTree | depth=6 | 0.8893 | 0.035663 | 0.9014 | 0.830181 | — | — |
| DecisionTree | depth=10 | 0.9098 | 0.017552 | 0.9167 | 1.444489 | 0.8823 | 0.8944 |
| GaussianNB | baseline | 0.9152 | 0.013852 | 0.9208 | 0.002527 | 0.8823 | 0.8944 |

注：测试列只对上游已评估的模型内选中配置给出；“—”表示上游没有该配置的最终测试结果，不是测试分数为 0，也不能为了比较而重跑。

### 4.1 KNN

- `k=3` 的验证均值 0.9047 低于 `k=5/9` 的 0.9098，说明更小的邻域没有带来更好验证表现；其 std 也更大（0.014788 对 0.012730）。
- `k=5` 与 `k=9` 的验证均值、std 完全相同；上游选中 k=5，k=9 没有测试结果，因此不能宣称 k=9 泛化更好或更差。
- KNN k=5 的测试 Macro-F1 为 0.8748，低于 NB/LR/树的 0.8823；其验证到测试降幅 0.0350 是四个选中模型中最高的。
- 三个 KNN 配置的耗时在 0.0571–0.0585s 量级，明显快于 LR/树，但仍远慢于 NB。

图：[knn_k_curve.svg](../reports/figures/knn_k_curve.svg)。来源：[models_search_summary.csv](../reports/experiments/supervised/models_search_summary.csv)。

### 4.2 决策树

- `depth=3` 验证均值只有 0.5749，是明确的欠拟合信号；它的 std 虽小（0.005266），但低波动对应的是持续低分，不能把“std 小”当成好模型。
- `depth=6` 的验证均值升到 0.8893，但 std 0.035663 为表中最高，波动较大；上游没有它的测试结果。
- `depth=10` 的验证均值 0.9098 为树网格最高，测试 Macro-F1 0.8823、Accuracy 0.8944，与 NB/LR 持平；但 mean sec 1.444489s，远高于 NB，也高于 LR。加深树带来验证提升的同时也带来明显时间成本。
- 树 depth=10 的验证到测试降幅为 0.0275，是四个选中模型中最小；但这是单次 holdout 的描述，不能据此证明它在测试集上“最稳”，更不能忽略它的耗时和复杂度。
- 没有 depth=3/6 的测试分数，也没有训练集指标，因而不能对这三个深度的过拟合/欠拟合作超出日志的强判断；能确认的是 depth=3 明显欠拟合，depth=10 比 depth=6 验证更高但耗时更大。

图：[tree_depth_curve.svg](../reports/figures/tree_depth_curve.svg)。来源：[models_search_summary.csv](../reports/experiments/supervised/models_search_summary.csv)。

### 4.3 GaussianNB

- 验证 mean Macro-F1 为 0.9152，与 LR 最高组同处 0.9152 的 4 位展示口径；std 0.013852 与 LR 最高组相同。
- 测试 Macro-F1 0.8823、Accuracy 0.8944，与 LR 选中配置、树 depth=10 相同，高于 KNN k=5 的 0.8748/0.8889。
- mean sec 0.002527s，是表中最低；没有超参数，不需要额外网格或维护。
- NB 的优势不是比 LR 更低的方差，也不是“唯一最高验证分”，而是并列最高验证表现下的最低耗时、零超参数与最低实现复杂度。

来源：[models_search_summary.csv](../reports/experiments/supervised/models_search_summary.csv)、[models_search.md](../reports/experiments/supervised/models_search.md)。

## 5. 选择结论：为什么不选“唯一最高分”

### 5.1 直接回答

**未选“唯一最高分”的原因**：按上游记录，LR 最高组为 `0.91524`，NB 为 `0.9152`；LR 只多 `0.00004`，按 4 位小数展示两者同处 `0.9152`。更重要的是，LR 的 24 组中有 16 组验证 mean Macro-F1 完全相同（原始 `0.91524`，std `0.013852`），这个网格在 16 组之间没有有效区分度。`0.00004` 远小于 5 折 std `0.013852`，也远小于单次 holdout 的约 `0.03` 验证-测试降幅；因此不能把最高分差 `0.00004` 或 16 组内部按耗时产生的排序当作“LR 优于 NB”的证据。

推荐 GaussianNB 不是因为它是唯一最高分，而是因为：

1. 它进入同一 0.9152 验证最高组（按上游记录 NB `0.9152`，LR `0.91524`，4 位展示同处 `0.9152`；最高组共 17 组：LR 16 组 + NB）；
2. 已报告的最终测试中，NB 的 Macro-F1/Accuracy 为 `0.8823/0.8944`，与 LR 选中配置、DecisionTree depth=10 持平，不低于 KNN k=5 的 `0.8748/0.8889`；
3. NB 的 mean_sec 为 `0.002527`，远低于 LR 选中配置 `0.074308` 和树 depth=10 的 `1.444489`；
4. NB 没有超参数，不需要网格搜索，实现和维护最简单。

测试集不参与选参，只作事后对照。因此“测试不更差”只说明它在这次独立留出上没有明显退化，不是把它选为推荐模型的理由；真正的选择依据是验证最高组并列、耗时、复杂度和实现成本。

### 5.2 为什么不是 LR、树或 KNN

- **不选 LR 作为唯一最佳**：LR 的 16 组顶部配置验证指标完全相同，选中的 `lr_0.05_l2_0.0` 只是其中一个；它与 NB 测试相同，但耗时约为 NB 的 29 倍，且需要选择 lr/l2。LR 网格只能证明强 L2 会退化，不能证明这 16 组中哪一个更优。
- **不选 DecisionTree depth=10**：测试与 NB/LR 持平，但验证均值低于最高组（0.9098 对 0.9152），mean sec 1.444489s，复杂度和耗时都高。
- **不选 KNN k=5**：验证均值 0.9098 低于最高组，测试 0.8748 也低于 NB/LR/树；虽然 std 0.012730 略低，但更低的均值、更低的测试和更高耗时不足以支持选择。
- **不选 KNN k=9**：验证与 k=5 并列，但上游没有其测试结果，不能补造或重跑；在无法区分时，保留上游已选中且更省时的 k=5 更合适。

### 5.3 关于 LR loss 图和最高分差

- LR `0.91524` 与 NB `0.9152` 的 `0.00004` 差距在当前证据下不具备可解释的稳定性：16 组 LR 完全相同，折间 std 为 `0.013852`，而且只有一次 holdout 测试。
- 第 12 个提交的两个 loss 图是独立的 4 配置、seed=7、200 epoch、75/25 划分曲线，不能拿来解释或抬高原第 20 个提交的 24 组 5 折结果。
- 第 24 个提交不新增实验；上述判断都基于 [summary.csv](../reports/experiments/supervised/summary.csv)、[summary.json](../reports/experiments/supervised/summary.json) 与 [summary.md](../reports/experiments/supervised/summary.md)。

## 6. 局限与可复现

### 6.1 局限

- 测试集只有 180 条、一次分层 holdout，没有重复随机划分，也没有跨数据集验证；测试分数可能随留出样本变化。
- 测试集只评估了 4 个模型内选中配置；未选中的 LR 配置、KNN k=3/9、树 depth=3/6 没有最终测试结果。不能拿“没有测”当作“测试不差”。
- 5 折 std 是验证折间波动，不是测试集不确定性的置信区间；`0.013852` 和 `0.00004` 的量级差只能说明最高分差很小，不能给出统计显著性。
- LR 顶部 16 组完全并列说明当前网格分辨率不足，不能区分 lr/l2 的细微作用；低分只证明 `l2` 过大导致明显退化。
- KNN k=5/k=9、树 depth=3/6/10 的部分测试结果缺失；没有训练集指标，无法进一步确认过拟合程度。
- 树 depth=3 的低 std（0.005266）与低均值（0.5749）同时出现，说明标准差必须与均值一起解释。
- 所有计时来自当前环境/日志的 fit+predict 运行，耗时会受机器与实现影响；选择 NB 的成本优势是当前日志中的量级优势。
- 测试集类别不平衡（180 条中 normal 80 条），Macro-F1 对少数类更敏感；结论不适用于类别分布完全不同的新数据。
- 特征固定为 153 维 unigram，不含语义、上下文或更多特征；这些结论不能外推到其他特征表示。

### 6.2 复现与来源

已有日志可用以下命令重新生成；本次 `docs/supervised.md` 提交没有重新训练或重跑测试：

```bash
python scripts/exp_supervised.py
python scripts/exp_supervised_models.py
python scripts/exp_supervised_summary.py
python scripts/plot_supervised.py
```

第 12 个提交的独立 loss 曲线来自 `python scripts/exp_logreg_curve.py`，不与上述 5 折网格混用。

| 来源 | 内容 |
|---|---|
| [summary.csv](../reports/experiments/supervised/summary.csv) | 31 个候选总表、来源行号、模型内选中与已有测试指标 |
| [summary.json](../reports/experiments/supervised/summary.json) | 协议、最高组 17 组、推荐结论与测试指标来源 |
| [summary.md](../reports/experiments/supervised/summary.md) | 完整排行榜、低分组合和推荐结论 |
| [lr_search_summary.csv](../reports/experiments/supervised/lr_search_summary.csv) | LR 24 组验证汇总 |
| [lr_search_folds.csv](../reports/experiments/supervised/lr_search_folds.csv) | LR 24 组 × 5 折明细 |
| [lr_search.json](../reports/experiments/supervised/lr_search.json) | LR 网格协议、逐折、汇总与最终测试 |
| [models_search_summary.csv](../reports/experiments/supervised/models_search_summary.csv) | KNN、决策树、NB 7 组验证汇总 |
| [models_search_folds.csv](../reports/experiments/supervised/models_search_folds.csv) | KNN、决策树、NB 7 组 × 5 折明细 |
| [models_search.json](../reports/experiments/supervised/models_search.json) | KNN、决策树、NB 协议、逐折和最终测试 |
| [models_search.md](../reports/experiments/supervised/models_search.md) | KNN、决策树、NB 的最终测试说明 |
| [logreg_curves.csv](../reports/experiments/logreg_curves.csv) | 第 12 个提交的 4 配置、200 轮独立曲线 |
| [logreg_curves.json](../reports/experiments/logreg_curves.json) | 独立曲线的协议与汇总 |
| [lr_train_loss.svg](../reports/figures/lr_train_loss.svg) | 第 12 个提交的训练损失曲线 |
| [lr_test_loss.svg](../reports/figures/lr_test_loss.svg) | 第 12 个提交的测试损失曲线 |
| [lr_grid_heatmap.svg](../reports/figures/lr_grid_heatmap.svg) | 第 20 个提交的 24 组 5 折验证热图 |
| [knn_k_curve.svg](../reports/figures/knn_k_curve.svg) | KNN k=3/5/9 的 5 折验证曲线 |
| [tree_depth_curve.svg](../reports/figures/tree_depth_curve.svg) | 决策树 depth=3/6/10 的 5 折验证曲线 |

本文推荐 NB 的依据是验证最高组并列、耗时、复杂度和实现成本；测试集不参与选参，只作一次性事后对照。NB 不是唯一最高分，LR 的 16 组也没有被网格区分开。
