# 有监督模型搜索汇总

## 1. 31 个候选完整排行榜

排名按上游原始验证 mean Macro-F1 降序；完全并列时按 std、耗时升序。

| rank | model | config_id | mean_acc | mean_macro_f1 | std_macro_f1 | mean_sec | 最高组 | 模型内选中 | test_macro_f1 | test_acc |
|---:|---|---|---:|---:|---:|---:|---|---|---:|---:|
| 1 | LogisticRegression | lr_0.1_l2_0.0 | 0.92084 | 0.91524 | 0.013852 | 0.071993 | yes |  |  |  |
| 2 | LogisticRegression | lr_0.5_l2_0.001 | 0.92084 | 0.91524 | 0.013852 | 0.072132 | yes |  |  |  |
| 3 | LogisticRegression | lr_0.05_l2_0.001 | 0.92084 | 0.91524 | 0.013852 | 0.072528 | yes |  |  |  |
| 4 | LogisticRegression | lr_0.5_l2_0.01 | 0.92084 | 0.91524 | 0.013852 | 0.073197 | yes |  |  |  |
| 5 | LogisticRegression | lr_0.2_l2_0.1 | 0.92084 | 0.91524 | 0.013852 | 0.073361 | yes |  |  |  |
| 6 | LogisticRegression | lr_0.2_l2_0.01 | 0.92084 | 0.91524 | 0.013852 | 0.073379 | yes |  |  |  |
| 7 | LogisticRegression | lr_0.2_l2_0.001 | 0.92084 | 0.91524 | 0.013852 | 0.073858 | yes |  |  |  |
| 8 | LogisticRegression | lr_0.1_l2_0.001 | 0.92084 | 0.91524 | 0.013852 | 0.073879 | yes |  |  |  |
| 9 | LogisticRegression | lr_0.1_l2_0.1 | 0.92084 | 0.91524 | 0.013852 | 0.073901 | yes |  |  |  |
| 10 | LogisticRegression | lr_0.05_l2_0.0 | 0.92084 | 0.91524 | 0.013852 | 0.074308 | yes | yes | 0.8823 | 0.8944 |
| 11 | LogisticRegression | lr_0.5_l2_0.0 | 0.92084 | 0.91524 | 0.013852 | 0.074491 | yes |  |  |  |
| 12 | LogisticRegression | lr_0.1_l2_0.01 | 0.92084 | 0.91524 | 0.013852 | 0.074521 | yes |  |  |  |
| 13 | LogisticRegression | lr_0.05_l2_0.01 | 0.92084 | 0.91524 | 0.013852 | 0.075085 | yes |  |  |  |
| 14 | LogisticRegression | lr_0.2_l2_0.0 | 0.92084 | 0.91524 | 0.013852 | 0.075951 | yes |  |  |  |
| 15 | LogisticRegression | lr_0.05_l2_0.1 | 0.92084 | 0.91524 | 0.013852 | 0.076682 | yes |  |  |  |
| 16 | LogisticRegression | lr_0.5_l2_0.1 | 0.92084 | 0.91524 | 0.013852 | 0.099971 | yes |  |  |  |
| 17 | GaussianNB | nb_baseline | 0.92080 | 0.91520 | 0.013852 | 0.002527 | yes | yes | 0.8823 | 0.8944 |
| 18 | KNN | knn_k_5 | 0.91530 | 0.90980 | 0.012730 | 0.057644 |  | yes | 0.8748 | 0.8889 |
| 19 | KNN | knn_k_9 | 0.91530 | 0.90980 | 0.012730 | 0.058510 |  |  |  |  |
| 20 | DecisionTree | tree_depth_10 | 0.91670 | 0.90980 | 0.017552 | 1.444489 |  | yes | 0.8823 | 0.8944 |
| 21 | KNN | knn_k_3 | 0.91110 | 0.90470 | 0.014788 | 0.057098 |  |  |  |  |
| 22 | DecisionTree | tree_depth_6 | 0.90140 | 0.88930 | 0.035663 | 0.830181 |  |  |  |  |
| 23 | LogisticRegression | lr_0.05_l2_0.5 | 0.77918 | 0.75878 | 0.031512 | 0.074149 |  |  |  |  |
| 24 | LogisticRegression | lr_0.1_l2_0.5 | 0.77500 | 0.75470 | 0.030573 | 0.074730 |  |  |  |  |
| 25 | LogisticRegression | lr_0.2_l2_0.5 | 0.77222 | 0.75074 | 0.034079 | 0.072239 |  |  |  |  |
| 26 | LogisticRegression | lr_0.5_l2_0.5 | 0.77222 | 0.75074 | 0.034079 | 0.101097 |  |  |  |  |
| 27 | DecisionTree | tree_depth_3 | 0.66940 | 0.57490 | 0.005266 | 0.230799 |  |  |  |  |
| 28 | LogisticRegression | lr_0.05_l2_1.0 | 0.54444 | 0.39242 | 0.026849 | 0.072928 |  |  |  |  |
| 29 | LogisticRegression | lr_0.2_l2_1.0 | 0.54166 | 0.38640 | 0.029936 | 0.073725 |  |  |  |  |
| 30 | LogisticRegression | lr_0.5_l2_1.0 | 0.54166 | 0.38640 | 0.029936 | 0.099982 |  |  |  |  |
| 31 | LogisticRegression | lr_0.1_l2_1.0 | 0.54166 | 0.38376 | 0.028737 | 0.074118 |  |  |  |  |

## 2. 低分组合保留

`mean_macro_f1 < 0.8` 的 9 个配置仍全部在完整表中：

- `lr_0.05_l2_0.5`（LogisticRegression，mean_macro_f1=0.75878）
- `lr_0.1_l2_0.5`（LogisticRegression，mean_macro_f1=0.75470）
- `lr_0.2_l2_0.5`（LogisticRegression，mean_macro_f1=0.75074）
- `lr_0.5_l2_0.5`（LogisticRegression，mean_macro_f1=0.75074）
- `tree_depth_3`（DecisionTree，mean_macro_f1=0.57490）
- `lr_0.05_l2_1.0`（LogisticRegression，mean_macro_f1=0.39242）
- `lr_0.2_l2_1.0`（LogisticRegression，mean_macro_f1=0.38640）
- `lr_0.5_l2_1.0`（LogisticRegression，mean_macro_f1=0.38640）
- `lr_0.1_l2_1.0`（LogisticRegression，mean_macro_f1=0.38376）

## 3. 推荐结论

验证最高组（按 4 位小数展示口径）为 **0.9152**，共 17 个配置，包含 LR 多个配置与 GaussianNB。
上游原始值 LR 最高组为 0.91524，NB 为 0.9152；本表不隐藏这个精度差异，并按原始值决定 validation_rank。

**推荐模型：GaussianNB（nb_baseline）**。

GaussianNB（nb_baseline）在计划采用的 4 位小数口径下与 LR 最高组同处验证 mean Macro-F1=0.9152（LR 上游原始值 0.91524，NB 0.9152，差 0.00004），因此它不是唯一最高分；本表保留上游原始值并按原始值排序。推荐依据是它在最高组中耗时最低：NB mean_sec=0.002527，LR 选中配置=0.074308，DecisionTree=1.444489；NB 无超参数且实现最简单。LR 的 24 组中有 16 组处在同一 0.9152 最高组，网格无法给出唯一优势。测试集不是选参依据；已报告的最终测试仅作事后对照：NB test macro-F1=0.8823、accuracy=0.8944，不低于 KNN 的 0.8748，并与 LR/DecisionTree 的 0.8823 持平。

**未选唯一最高分的原因**：验证最高组在计划 4 位小数口径下为 0.9152，共 17 个配置（LR 16 组 + NB），NB 不是唯一最高；它在最高组中 mean_sec 最低、无超参数，且已报告测试不差于 KNN、并与 LR/DecisionTree 持平。完整论证留给第 24 个提交。

## 4. 复现与来源

- 复现命令：`python scripts/exp_supervised_summary.py`。
- 来源 CSV：`reports/experiments/supervised/lr_search_summary.csv`、`reports/experiments/supervised/models_search_summary.csv`。
- 所有指标直接取上游汇总；没有重新训练，也没有重跑测试集。
- 测试指标只填写上游已有且模型内选中的配置；缺失处为空。
