# 冷启动策略：折叠、邻居加权、热门兜底与混合

## 1. 基线

| 基线 | P@10 | R@10 | 冷启动 P@10 |
|---|---:|---:|---:|
| default | 0.1959 | 0.6464 | 0.0400 |
| search_best_cold | 0.2016 | 0.6649 | 0.0450 |

## 2. 最佳策略

- 最佳：`search_best_cold` + `hybrid_itemknn`（beta=0.75）
- 冷启动 P@10=0.05，相对默认基线提升 +0.0100
- 整体 P@10=0.2019，R@10=0.666

## 3. 策略对照（默认基线与 #27 最佳冷启动基线）

| 基线 | 策略 | beta | P@10 | R@10 | 冷启动 P@10 |
|---|---|---:|---:|---:|---:|
| default | base | — | 0.1959 | 0.6464 | 0.0400 |
| default | folding_in | — | 0.1956 | 0.6454 | 0.0350 |
| default | neighbor_score | — | 0.1956 | 0.6454 | 0.0350 |
| default | popularity_fallback | 1.0 | 0.1953 | 0.6443 | 0.0300 |
| default | hybrid_popularity | 0.25 | 0.1956 | 0.6454 | 0.0350 |
| default | hybrid_itemknn | 0.25 | 0.1959 | 0.6464 | 0.0400 |
| default | hybrid_popularity | 0.5 | 0.1953 | 0.6443 | 0.0300 |
| default | hybrid_itemknn | 0.5 | 0.1963 | 0.6474 | 0.0450 |
| default | hybrid_popularity | 0.75 | 0.1959 | 0.6464 | 0.0400 |
| default | hybrid_itemknn | 0.75 | 0.1963 | 0.6474 | 0.0450 |
| default | hybrid_popularity | 1.0 | 0.1953 | 0.6443 | 0.0300 |
| default | hybrid_itemknn | 1.0 | 0.1963 | 0.6474 | 0.0450 |
| search_best_cold | base | — | 0.2016 | 0.6649 | 0.0450 |
| search_best_cold | folding_in | — | 0.2009 | 0.6629 | 0.0350 |
| search_best_cold | neighbor_score | — | 0.2009 | 0.6629 | 0.0350 |
| search_best_cold | popularity_fallback | 1.0 | 0.2006 | 0.6619 | 0.0300 |
| search_best_cold | hybrid_popularity | 0.25 | 0.2006 | 0.6619 | 0.0300 |
| search_best_cold | hybrid_itemknn | 0.25 | 0.2013 | 0.6639 | 0.0400 |
| search_best_cold | hybrid_popularity | 0.5 | 0.2009 | 0.6629 | 0.0350 |
| search_best_cold | hybrid_itemknn | 0.5 | 0.2016 | 0.6649 | 0.0450 |
| search_best_cold | hybrid_popularity | 0.75 | 0.2009 | 0.6629 | 0.0350 |
| search_best_cold | hybrid_itemknn | 0.75 | 0.2019 | 0.6660 | 0.0500 |
| search_best_cold | hybrid_popularity | 1.0 | 0.2006 | 0.6619 | 0.0300 |
| search_best_cold | hybrid_itemknn | 1.0 | 0.2016 | 0.6649 | 0.0450 |

## 4. 结论

- folding-in、分数层邻居加权和热门兜底都没有稳定超过默认基线；
- 混合策略中 SocialMF + ItemKNN 的冷启动表现最好；它仍只改变冷启动用户的排序，不改变普通用户。
- 该最佳结果是当前固定 holdout 的诊断，不能外推；完整解释见 #30 文档。

## 5. 复现

- 命令：`python scripts/exp_coldstart_fallback.py`。
- 所有模型只使用 Rtr；输出见 reports/experiments/recommend/coldstart_fallback.json。