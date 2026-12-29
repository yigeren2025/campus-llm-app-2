# 社交正则为何未能解决冷启动：从 0.01 到 0.05 的证据链

本文只解释提交单元 25—29 已有日志和当前 `SocialMF` 实现，不新增训练、不修改代码或报告。所有结论都限定在当前固定 holdout、固定候选池和固定冷启动定义下。

先给出两层结论：

1. **旧实现的 0.01 是符号错误**：`P_i += lr*alpha*diff` 把邻居推远，旧符号下 `social_dispersion` 为 4.569329。
2. **修复后的 0.04 是平滑带来的有限收益，不是冷启动已解决**：当前实现把邻居拉近，`social_dispersion` 为 0.016065，但冷启动用户只有 1.45 条训练交互均值；社交项只做 L-P 平滑，不新增交互。后续 normalize、folding、热门兜底和 alpha/k 搜索都没有提供突破；第 29 个提交的 ItemKNN 混合把冷启动提高到 0.05，仍是有限、需要独立验证的改进。

## 1. 目标函数与梯度

### 1.1 当前代码的目标

当前 `SocialMF` 的目标函数（见 [ml/recommend.py](../ml/recommend.py) 的 `SocialMF`）为：

```text
min ||R - P Q^T||^2
    + lam * (||P||^2 + ||Q||^2)
    + alpha * sum_ij W_ij * ||P_i - P_j||^2
```

其中：

- `R` 是用户—内容交互矩阵；
- `P`、`Q` 是用户和内容的隐向量；
- `W` 是社交关系矩阵，`W_ij` 是用户 i 与 j 的社交权重；
- `alpha` 控制社交正则强度；
- 第三项是 L-P 社交平滑项，让相连用户的 `P_i`、`P_j` 靠近。

对 `P_i` 的社交项梯度是：

```text
2 * alpha * sum_j W_ij * (P_i - P_j)
```

因此代码中的更新方向必须是减号。当前实现的局部代码等价于：

```python
D = W.sum(axis=1)
diff = (W[i][:, None] * (P[i] - P)).sum(axis=0)
if normalize_social:
    diff = diff / (D[i] + 1e-9)
P[i] -= lr * alpha * social_factor * diff
```

当前 `social_factor=2.0`，所以它正是 `2 * alpha` 梯度系数的显式表达。对非零社交度用户执行；`D_i=0` 时不更新社交项。代码位置是 `SocialMF.fit`，当前文件为 [ml/recommend.py](../ml/recommend.py)。

### 1.2 旧版本的符号错误

旧实现从 Git 历史 `e1d7734:ml/recommend.py` 动态读取，来源和文件哈希在 [socialmf_baseline.json](../reports/experiments/recommend/socialmf_baseline.json) 中：

- commit：`e1d7734`
- Git blob SHA1：`aff2429b490595585416c4f4136709b08ffa46dc`
- SHA256：`e2a66acd23b5a5bd594184b508dc3808296358d14f810660e394154b2828191a`

旧代码没有 `social_factor`、`normalize_social` 或 `folding_in`，社交更新为：

```text
P_i += lr * alpha * diff
```

符号反向后，社交项变成把 `P_i` 推离邻居。`social_dispersion` 从初始 0.319514 上升至 4.569329；当前修正后为 0.016065。旧/新复现实验的冷启动 P@10 分别是 0.01 和 0.04，整体 P@10 分别是 0.1422 和 0.1959（两者都使用 #25 的 40 epoch 协议）。历史 e1d7734 报告中的总体 0.1569/0.5175 与 40 epoch 重跑的 0.1422/0.4691 不同；#28 的诊断表明历史总体值对应旧代码的 15 epoch，而冷启动 0.01 在 15/40 epoch 下都成立。详见 [socialmf_baseline.md](../reports/experiments/recommend/socialmf_baseline.md)。

### 1.3 `normalize_social`

`normalize_social=True` 时：

```text
diff_i = [sum_j W_ij (P_i - P_j)] / (D_i + 1e-9)
P_i -= lr * alpha * social_factor * diff_i
```

它只是把社交步长按用户加权度 `D_i = W.sum(axis=1)` 缩放，避免高社交度用户被邻居数量放大步长。它**不把 W 归一化成转移概率，不改变 alpha，也不改变目标函数中的交互信息**。固定协议下 `normalize_social=True` 的冷启动 P@10 为 0.02，低于默认 0.04；整体 P@10 从 0.1959 降到 0.1906。证据见 [socialmf_normalize.json](../reports/socialmf_normalize.json) 和 [socialmf_normalize.md](../reports/socialmf_normalize.md)。

### 1.4 `folding_in`

`folding_in=True` 时，训练完成后只对训练交互数 `<3` 的冷启动用户，把最终 `P_i` 替换为社交邻居最终 `P` 的加权平均：

```text
P_i = sum_j W_ij P_j / (D_i + 1e-9)
```

它不改变训练过程的交互项或社交目标，不增加测试交互，也不是新的训练数据；只是用邻居最终向量做冷启动初始化/替换。固定协议下 `folding_in=True` 的冷启动 P@10 为 0.035，也低于默认 0.04。证据见 [socialmf_folding.json](../reports/socialmf_folding.json) 和 [socialmf_folding.md](../reports/socialmf_folding.md)。

## 2. 冷启动结构

### 2.1 20 个冷启动用户只有约 1.45 条训练交互

当前协议：按用户 8:2 留出、seed=42、训练交互 4320 条、测试交互 970 条；冷启动定义只看训练集，`<3` 为冷启动。冷启动用户共 20 人：

| 指标 | 值 |
|---|---:|
| 冷启动用户数 | 20 |
| 冷启动训练交互 0/1/2 条人数 | 1 / 9 / 10 |
| 冷启动均值 | 1.45 |
| 普通用户数 | 300 |
| 普通用户均值 | 14.3033 |
| 普冷均值差 | 12.8533 |
| 普通/冷启动均值比 | 9.8644 |

冷启动用户只有普通用户约 `1/9.8644` 的交互量。矩阵分解需要交互项学习 `P_i`，而这里可学习的交互信号本身就不足。证据：[socialmf_baseline.json](../reports/experiments/recommend/socialmf_baseline.json)、[protocol.json](../reports/experiments/recommend/protocol.json)。

### 2.2 邻居向量不是可靠的冷启动偏好

20 个冷启动用户的平均加权社交度为 4.1456，并非没有邻居；但他们自身的 `P_i` 从随机初始化开始，且只有 0—2 条训练交互。第 28 个提交量化了最终 `P_i` 与邻居均值、随机初始化的距离：

| 版本 | 到邻居均值平均距离 | 到随机初始化平均距离 | 距离比 | 到邻居均值平均余弦 |
|---|---:|---:|---:|---:|
| 旧符号 | 1.991128 | 1.044885 | 2.092451 | -0.344930 |
| 当前修复 | 0.149585 | 0.680427 | 0.229580 | 0.986662 |

旧符号下 P 被推离邻居均值；当前修复下 P 很接近邻居均值。这个结果说明修复后的社交项确实在做 L-P 平滑，但**邻居向量本身也是从有限训练信息得到的**，不能当成真实冷启动偏好。把 `P_i` 拉近邻居均值只说明向量被平滑，不说明邻居偏好足以替代用户自身交互。证据：[socialmf_baseline.md](../reports/experiments/recommend/socialmf_baseline.md)。

### 2.3 社交项只混合已有向量，不新增交互信息

社交项只改变 `P_i` 与邻居的相对位置，没有新增内容信息或交互记录。第 26 个提交的对照给出：

| 模型 | 冷启动 P@10 |
|---|---:|
| MF（无社交项） | 0.02 |
| SocialMF 默认（修复符号） | 0.04 |
| 旧符号 SocialMF | 0.01 |

当前 SocialMF 比 MF 高 0.02，说明修复后的平滑有有限收益；但 0.04 仍低，不能据此说冷启动已解决。旧 SocialMF 反而比 MF 低 0.01，进一步说明符号错误会把社交项变成有害的推远项。证据：[compare.json](../reports/experiments/recommend/compare.json)、[socialmf_baseline.json](../reports/experiments/recommend/socialmf_baseline.json)。

## 3. 证据链：0.01 → 0.04 → 0.045 → 0.05

| 阶段 | 证据 | 冷启动 P@10 | 整体 P@10 | 整体 R@10 | 关键变化 |
|---|---|---:|---:|---:|---|
| 旧符号 | #28、`e1d7734` 旧代码 | 0.01 | 0.1422（当前 40 epoch 重跑） | 0.4691 | `P_i += lr*alpha*diff`，推远邻居 |
| 修复默认 | #15 后当前实现、#28 复核 | 0.04 | 0.1959 | 0.6464 | 改为减号并显式 `social_factor=2.0` |
| #27 最佳冷启动 | `socialmf_search.json` 的 `best_by_cold` | 0.045 | 0.2016 | 0.6649 | alpha=0.3、k=32、normalize=False |
| #29 最佳冷启动 | `coldstart_fallback.json` 的 `best` | 0.05 | 0.2019 | 0.6660 | `search_best_cold` + ItemKNN 混合，beta=0.75 |

这条链上的数字必须分别从它们的日志取出，不能把历史报告或不同选择的数字拼成一个：

- 历史 e1d7734 报告的旧 SocialMF 是 `0.1569/0.5175/0.01`；当前 #25 的 40 epoch 旧代码重跑是 `0.1422/0.4691/0.01`。冷启动 `0.01` 一致，整体差异来自 epoch（15 vs 40）；#28 已单独记录。
- 修复后当前默认是 `0.1959/0.6464/0.04`，与当前 `reports/recommend.json` 一致。
- #27 的最佳冷启动是 `a0.3_k32_n0` 的 `0.045`；它的整体 P@10 是 `0.2016`。同一网格中最佳整体 P@10 是 `a0.6_k32_n0` 的 `0.2037`，但该配置冷启动是 `0.04`。这两个“最佳”按不同目标选出，不能混用。
- #29 的最佳冷启动是 `search_best_cold + hybrid_itemknn`，beta=0.75：冷启动 `0.05`、整体 P@10 `0.2019`、R@10 `0.6660`。它只对冷启动用户混合，普通用户不变；不是把所有用户改成 ItemKNN。
- 这条链是**针对冷启动指标的分阶段改善**，不是把同一个模型连续调参得到单调曲线；每一步改变的对象不同：符号、步长、邻居初始化、搜索、候选分数混合。

整体 P@10 从默认 `0.1959` 提到 #29 的 `0.2019`（R@10 `0.6464 → 0.6660`），提升有限但方向一致；冷启动 `0.01 → 0.04 → 0.045 → 0.05` 仍然不是已解决状态。

## 4. 为什么 0.04 仍然低

### 4.1 训练交互少

冷启动均值 1.45 对普通用户 14.3033，相差 9.86 倍。矩阵分解的交互项只能从极少量交互中学习，`P_i` 的主要信号来自随机初始化和社交平滑，不是冷启动用户自己的偏好。这是第一层瓶颈。

### 4.2 邻居向量与随机初始化

第 28 个提交的距离比显示，当前修复把冷启动 P 向邻居均值拉近（距离比 0.229580），但这只是把已有邻居向量平均；邻居向量不是可靠偏好。folding_in 直接在最终向量上做同样的邻居加权，冷启动只到 0.035，没有超过默认 0.04。证据：[socialmf_baseline.json](../reports/experiments/recommend/socialmf_baseline.json)、[socialmf_folding.json](../reports/socialmf_folding.json)。

### 4.3 L-P 平滑的信息边界

社交项只混合已有 `P_i`，不新增交互或内容信息。MF 无社交项时冷启动只有 0.02，修复后的 SocialMF 也只有 0.04。修复后的增益是有限的平滑收益；把社交项加强、归一化或折叠，都不能创造不存在的交互信号。对应证据：[compare.json](../reports/experiments/recommend/compare.json)、[socialmf_baseline.md](../reports/experiments/recommend/socialmf_baseline.md)。

### 4.4 过平滑：更强 alpha 不是答案

第 27 个提交搜索了 6 个 alpha × 3 个 k × 2 个 normalize 开关，共 36 个配置。alpha 汇总（来自 `socialmf_search.json`）：

| alpha | 平均 P@10 | 平均 R@10 | 平均冷启动 P@10 | 平均 social_dispersion |
|---:|---:|---:|---:|---:|
| 0.0 | 0.1764 | 0.5818 | 0.0267 | 0.307735 |
| 0.3 | 0.1879 | 0.6199 | 0.0333 | 0.119799 |
| 0.6 | 0.1909 | 0.6299 | 0.0325 | 0.068150 |
| 1.0 | 0.1907 | 0.6290 | 0.0317 | 0.037593 |
| 1.5 | 0.1870 | 0.6169 | 0.0333 | 0.020295 |

- alpha 从 0.6 升到 1.5，平均 P@10 从 0.1909 降到 0.1870，`social_dispersion` 从 0.068150 降到 0.020295。
- 整个网格中 alpha 从 0 到 1.5，`social_dispersion` 从 0.307735 降到 0.020295；向量差异被压得越来越小，是过平滑的迹象。
- 更小的 alpha 反而在冷启动上更好：`a0.3_k32_n0` 的冷启动 0.045 是最佳冷启动；最佳整体 P@10 的 `a0.6_k32_n0` 冷启动仍为 0.04。
- 因此“继续增大社交正则”不能解决冷启动，可能会牺牲整体差异和排序质量。

证据：[socialmf_search.json](../reports/experiments/recommend/socialmf_search.json)、[socialmf_search.md](../reports/experiments/recommend/socialmf_search.md)。

### 4.5 归一化、折叠、热门兜底都没有超过 0.04

| 方案 | 冷启动 P@10 | 相对默认 0.04 | 评价 |
|---|---:|---:|---|
| default | 0.04 | — | 当前修复后默认 |
| normalize_social=True | 0.02 | -0.02 | 高社交度步长缩放，未改善 |
| folding_in=True | 0.035 | -0.005 | 邻居信息不充分 |
| neighbor_score | 0.035 | -0.005 | 分数层邻居均值也不足 |
| popularity_fallback | 0.03 | -0.01 | 热门兜底不解决个性化冷启动 |
| hybrid_popularity | 0.03–0.04 | 不高于 0.04 | 热门与 SocialMF 混合也无突破 |
| #27 最佳冷启动 | 0.045 | +0.005 | alpha/k 搜索仅有有限收益 |
| #29 ItemKNN 混合 beta=0.75 | 0.05 | +0.01 | 额外模型带来最强证据，但仍有限 |

这些失败策略说明：仅靠 SocialMF 内部调整（`normalize`、`folding`、更强的 alpha）无法突破冷启动信息不足；唯一超过 0.04 的 #29 结果，本质上是给冷启动用户额外引入 ItemKNN 的协同分数，而不是社交正则本身变强。

## 5. 改进方案与取舍

| 方案 | 证据 | 代价与评价 |
|---|---|---|
| 修符号（#15） | 冷启动 0.01→0.04；dispersion 4.57→0.016 | 必须修，但只是纠正方向，不等于解决冷启动 |
| normalize_social（#16） | 冷启动 0.02，低于 0.04 | 只缩高社交度步长；不要默认启用 |
| folding-in（#17） | 冷启动 0.035，低于 0.04 | 邻居信息不充分；可作为可解释开关，但是否默认启用应谨慎 |
| #27 alpha/k 搜索 | 最佳冷启动 0.045；高 alpha 过平滑 | 有限收益；需要继续约束过平滑，不能只看 0.045 |
| #29 邻居分数/热门兜底 | 0.035 / 0.03 | 没有超过 0.04；热门兜底尤其不能解决个性化冷启动 |
| #29 ItemKNN 混合（最佳） | 冷启动 0.05；整体 P@10 0.2019；R@10 0.6660 | 只对冷启动用户混合，普通用户不变；代价是多一个 ItemKNN、beta=0.75 和跨模型校准，需在后续报告中说明 |

取舍：

- **不要建议把所有用户都改成 ItemKNN**。第 26 个提交中 ItemKNN 整体 P@10 为 0.2153，高于 SocialMF 默认的 0.1959，但本任务是修复、对照和解释 SocialMF 的冷启动问题；全量替换会把问题变成换模型，并丢失 SocialMF 的社交正则对照。第 29 个提交的混合策略只是冷启动兜底。
- **0.05 也不是最终完美结果**。它只比默认 0.04 高 0.01，比 #27 最佳冷启动 0.045 高 0.005；整体 P@10 0.2019 仍低于 #27 的最佳整体 0.2037，更低于 ItemKNN 的 0.2153。0.05 是当前固定 holdout 下的诊断性最好值，不是独立验证通过的生产结论。
- #29 中 beta 是在当前固定 holdout 上比较的，存在选择和过拟合该留出集的风险；若继续推进，需要独立留出或交叉验证确认，并记录 beta 的成本。
- `normalize_social` 和 `folding_in` 默认保持关闭；`folding_in` 可以作为解释性开关保留，但不应作为冷启动已解决的证据。
- 结论的前两项是：旧 0.01 来自符号错误；修复后的 0.04 来自有限 L-P 平滑收益。后续 #29 的 0.05 来自额外模型信息，不是社交正则突破。

## 6. 答辩现场演示

现场只需展示一个关键链条，不要重新跑 36 组搜索：

```bash
# 1) 复现旧/新：旧 0.01，当前 0.04
python scripts/exp_socialmf_baseline.py

# 2) 如现场需要复现 #29 最佳值，可运行；不在 36 组搜索
python scripts/exp_coldstart_fallback.py
```

演示顺序：

1. 用 `git show e1d7734:ml/recommend.py` 展示旧符号 `P_i += lr * alpha * diff`，再展示当前 `ml/recommend.py` 的 `P_i -= lr * alpha * social_factor * diff`。
2. 指向 [socialmf_baseline.json](../reports/experiments/recommend/socialmf_baseline.json)：旧冷启动 0.01、当前冷启动 0.04；dispersion 4.569329 → 0.016065。
3. 指向 `socialmf_search.json` 的 `best_by_cold`：0.045；指向 [coldstart_fallback.json](../reports/experiments/recommend/coldstart_fallback.json) 的 `best`：0.05、整体 P@10 0.2019。
4. 说明整体 P@10 从 0.1959 提到 0.2019，R@10 从 0.6464 提到 0.6660；这只是叠加额外 ItemKNN 的冷启动兜底，不是社交正则单独解决。
5. 明确测试集没有参与训练，冷启动定义只看训练交互 `<3`，且 0.05 仍是同一固定 holdout 的诊断值；不要把它说成已经解决的最终结果。

`python scripts/exp_socialmf_baseline.py` 会重新生成 baseline 报告；本 `docs/recommend.md` 提交没有重新训练或重跑任何实验。

## 7. 来源与复现

- 当前实现：[ml/recommend.py](../ml/recommend.py)（`SocialMF`、`SocialMF.fit`、`_fold_in_cold_users`）
- #25 协议：[protocol.json](../reports/experiments/recommend/protocol.json)、[protocol.md](../reports/experiments/recommend/protocol.md)
- #26 四模型对照：[compare.json](../reports/experiments/recommend/compare.json)、[compare.md](../reports/experiments/recommend/compare.md)
- #27 搜索：[socialmf_search.json](../reports/experiments/recommend/socialmf_search.json)、[socialmf_search.md](../reports/experiments/recommend/socialmf_search.md)
- #28 旧符号复现：[socialmf_baseline.json](../reports/experiments/recommend/socialmf_baseline.json)、[socialmf_baseline.md](../reports/experiments/recommend/socialmf_baseline.md)
- #29 冷启动兜底/混合：[coldstart_fallback.json](../reports/experiments/recommend/coldstart_fallback.json)、[coldstart_fallback.md](../reports/experiments/recommend/coldstart_fallback.md)
- #16 normalize：[socialmf_normalize.json](../reports/socialmf_normalize.json)、[socialmf_normalize.md](../reports/socialmf_normalize.md)
- #17 folding：[socialmf_folding.json](../reports/socialmf_folding.json)、[socialmf_folding.md](../reports/socialmf_folding.md)
- 当前基线：[reports/recommend.json](../reports/recommend.json)
- 复现命令：`python scripts/exp_socialmf_baseline.py`；本次文档提交不重跑 [exp_socialmf_search.py](../scripts/exp_socialmf_search.py) 或 [exp_coldstart_fallback.py](../scripts/exp_coldstart_fallback.py)。
