# KNN、GaussianNB 与决策树对照

## 1. 模型选择与最终测试

| 模型 | 选中配置 | k | 树深度 | 验证 mean Macro-F1 | 测试 Macro-F1 | 测试 Accuracy |
|---|---|---:|---:|---:|---:|---:|
| KNN | knn_k_5 | 5 | — | 0.9098 | 0.8748 | 0.8889 |
| DecisionTree | tree_depth_10 | — | 10 | 0.9098 | 0.8823 | 0.8944 |
| GaussianNB | nb_baseline | — | — | 0.9152 | 0.8823 | 0.8944 |

## 2. 每折日志字段

- `models_search_folds.csv` 含每个配置 × 5 折的 Accuracy、Macro-F1、四类 F1 和耗时。
- `models_search_summary.csv` 含每个配置的验证均值/标准差、平均耗时、模型内排名和 `selected`。
- `models_search.json` 含协议、完整网格、每折、汇总、选中配置和每模型最终测试。

## 3. 每类 F1（最终测试）

| 模型 | abuse | ad | normal | privacy |
|---|---:|---:|---:|---:|
| KNN | 0.7838 | 0.9014 | 0.9367 | 0.8772 |
| DecisionTree | 0.7945 | 0.9014 | 0.9367 | 0.8966 |
| GaussianNB | 0.7945 | 0.9014 | 0.9367 | 0.8966 |

## 4. 复现

- 命令：`python scripts/exp_supervised_models.py`。
- 留出 seed=2026；训练集内 5 折 seed=42；测试集只在最终模型评一次。