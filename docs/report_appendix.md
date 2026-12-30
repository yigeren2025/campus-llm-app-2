# 数字—脚本—种子—输出对照附录

本附录是提交单元 45 的交付物：报告正文引用的每个实验数值都应能在这里或对应 `reports/` 表中找到脚本、命令、随机种子和输出文件。正文不应出现没有出处的孤立数字。

## 1. 复现环境

### 1.1 当前仓库验证环境（本次 #45 检查）

| 项目 | 版本/值 |
|---|---|
| 操作系统 | Windows 11（本机） |
| Python | 3.14.1 |
| NumPy | 2.5.3 |
| FastAPI | 0.168.5 |
| Uvicorn | 0.58.0 |
| HTTPX | 0.28.1 |
| pytest | 9.2.0 |
| 逻辑 CPU 数 | 24 |
| 默认 LLM | `mock` / `rule-mock`，不联网 |
| 数据 | `data/` 下合成 D1—D4，未替换公开数据集 |

> 注意：`reports/feature_compare.md` 和 `reports/experiments/perf/benchmark.md` 内记录的历史测量环境是 Python 3.13.12 / NumPy 2.5.5 / CPU 24；本次环境是 Python 3.14.1 / NumPy 2.5.3。耗时类数字必须同机重测，不能把不同版本的计时混写。

### 1.2 固定口径

- 推荐：8:2 用户留出，`seed=42`；`Rtr` 4320、`Rte` 970；候选池为 `Rtr==0`；冷启动定义为训练交互数 `<3`。
- 有监督：主实验第一次留出 720/180、`seed=2026`；训练集内 5 折、`seed=42`；候选 31 个。
- 特征对比：random 75/25、`seed=7`、训练 675 / 测试 225；与有监督主实验不是同一划分。
- LLM：默认 mock，`rule-mock`，无网络；200 条为 `data/texts.csv` 前 200 条。
- 性能：1/10/100 用户，`k=10`，默认 mock，冷/热缓存；数据来自 `data/users.csv` 前 100 个有 >=10 个候选的用户。
- 所有实验不修改真实 `data/`，不以测试集训练。

## 2. 数据与特征

| 数字 | 值 | 脚本/命令 | 种子 | 输出 |
|---|---:|---|---:|---|
| 用户数 | 320 | `python scripts/check_data.py` | — | `reports/data_audit.json` / `.md` |
| 内容数 | 60 | 同上 | — | 同上 |
| 交互数 / 情境行数 | 5290 / 5290 | 同上 | — | 同上 |
| 文本数 | 900 | 同上 | — | 同上 |
| 社交边数 | 971 | 同上 | — | 同上 |
| 四类文本标签 | normal 400 / ad 190 / abuse 170 / privacy 140 | `python scripts/check_data.py` | — | `reports/data_audit.md` |
| 第二标注组 | groupA 824 / groupB 76，8.44% | `python scripts/exp_label_noise.py` | — | `reports/label_noise.json` / `.md` |
| 交互误点噪声 | 264 / 5290，4.99% | `python scripts/check_data.py` | — | `reports/data_audit.md` |
| 晚间交互 | 1333 / 5290，25.20% | 同上 | — | 同上 |
| 数据审计 | 34 项全部 PASS | `python scripts/check_data.py` | — | 同上 |
| unigram / unigram+bigram 特征 | 153 / 453 | `python scripts/exp_features.py` | 7 | `reports/feature_compare.json` / `.md` |
| 特征实验划分 | 675 / 225 | 同上 | 7 | 同上 |
| NB unigram 指标 | Accuracy 0.9111 / Macro-F1 0.8999 | 同上 | 7 | 同上 |
| NB +bigram 指标 | Accuracy 0.9111 / Macro-F1 0.8999 | 同上 | 7 | 同上 |
| KNN k=5 两特征指标 | Accuracy 0.9022 / Macro-F1 0.8903（两者相同） | 同上 | 7 | 同上 |

特征对比只覆盖固定 `seed=7` 划分，不能写成“bigram 普遍无用”；原始报告已给出限制。

## 3. 有监督与聚类

### 3.1 有监督主实验（提交单元 20—24）

| 数字 | 值 | 命令 | 种子 | 输出 |
|---|---:|---|---:|---|
| 候选配置数 | 31（LR 24、KNN 3、树 3、NB 1） | `python scripts/exp_supervised.py`；`python scripts/exp_supervised_models.py`；`python scripts/exp_supervised_summary.py` | 2026/42 | `reports/experiments/supervised/summary.json` / `.csv` / `.md` |
| 验证最高组 | 0.9152（17 组：LR 16 + NB） | `python scripts/exp_supervised_summary.py` | 2026/42 | 同上 |
| LR 最高记录 | 0.91524（5 位） | 同上 | 2026/42 | 同上 |
| NB 记录 | 0.9152（4 位） | 同上 | 2026/42 | 同上 |
| 选中测试 Macro-F1 | LR / NB / 树 depth=10 均为 0.8823；KNN k=5 为 0.8748 | 同上 | 2026/42 | 同上 |
| 选中测试 Accuracy | LR / NB / 树均为 0.8944；KNN 为 0.8889 | 同上 | 2026/42 | 同上 |
| 训练耗时（5 折平均） | NB 0.002527s；LR 0.074308s；树 1.444489s；KNN 0.057644s | 同上 | 2026/42 | 同上 |
| 完整 5 折 LR | 24 组 × 5 = 120 行 | `python scripts/exp_supervised.py` | 2026/42 | `lr_search_folds.csv` |
| 完整 5 折 KNN/树/NB | 7 组 × 5 = 35 行 | `python scripts/exp_supervised_models.py` | 2026/42 | `models_search_folds.csv` |

旧 `reports/supervised.json/md` 是 `python ml/train.py --supervised` 的 675/225 基线，不是 #20—#22 的 720/180、5 折主实验。报告中引用模型选择结论时必须写清使用哪一套数据划分；不要把 675/225 的结果和 720/180 的 31 候选表混用。

### 3.2 聚类

| 数字 | 值 | 命令 | 种子/网格 | 输出 |
|---|---:|---|---|---|
| 多种子网格规模 | 2 特征 × 7 个 k × 5 seed = 70 次 | `python scripts/exp_cluster_search.py` | seeds 0/1/2/7/42；k 2—8 | `reports/cluster_search.json` / `.md` |
| raw R、k=2 均值 | silhouette 0.262478 | 同上 | 5-seed mean | 同上 |
| row L2、k=2 均值 | silhouette 0.143307 | 同上 | 5-seed mean | 同上 |
| row L2、k=2、seed=42 | silhouette 0.143228 | 同上 | 42 | 同上 |
| 仓库基线 | k=2、silhouette 0.1432 | `python ml/train.py --cluster` | 42 | `reports/cluster.json` / `.md` |
| 任务书参考 | 0.2712 | —（任务书旧口径） | 未注明 | 不可在当前 70 次运行中精确复现 |

聚类结论：当前代码默认 row L2、k=2、seed=42；报告建议采用 5-seed 均值，不得只取单次最高 seed。raw R 更高，但任务书 0.2712 的特征/seed 口径未注明，不能据此改默认实现。

## 4. 推荐与冷启动

| 数字 | 值 | 命令 | 种子 | 输出 |
|---|---:|---|---:|---|
| 推荐固定协议 | 320×60；训练 4320 / 测试 970；候选 14880 | `python scripts/exp_recommend.py` | 42 | `reports/experiments/recommend/protocol.json` / `.md` |
| 冷启动用户 | 20（训练交互 <3） | 同上 | 42 | 同上 |
| Popularity | P@10 0.1278 / R@10 0.4216 / 冷启动 0.03 | 同上 | 42 | `compare.json` / `.md` |
| ItemKNN | P@10 0.2153 / R@10 0.7103 / 冷启动 0.045 | 同上 | 42 | 同上 |
| MF | P@10 0.1781 / R@10 0.5876 / 冷启动 0.02 | 同上 | 42 | 同上 |
| SocialMF 当前默认 | P@10 0.1959 / R@10 0.6464 / 冷启动 0.04 | 同上 | 42 | 同上 |
| 旧实现冷启动 | 0.01 | `python scripts/exp_socialmf_baseline.py` | 42 | `socialmf_baseline.json` / `.md` |
| 当前实现冷启动 | 0.04 | 同上 | 42 | 同上 |
| alpha/k/normalize 网格 | 36 组（6 alpha × 3 k × 2 normalize） | `python scripts/exp_socialmf_search.py` | 42 | `socialmf_search.json` / `.md` |
| 最佳整体 P@10 | 0.2037（a0.6_k32_n0） | 同上 | 42 | 同上 |
| 最佳冷启动 P@10 | 0.045（a0.3_k32_n0） | 同上 | 42 | 同上 |
| normalize_social / folding | 0.02 / 0.035 | `python scripts/exp_socialmf_norm.py`；`python scripts/exp_socialmf_folding.py` | 42 | `reports/socialmf_normalize.*`、`socialmf_folding.*` |
| 冷启动最佳混合 | 冷启动 0.05；整体 P@10 0.2019；R@10 0.6660 | `python scripts/exp_coldstart_fallback.py` | 42 | `coldstart_fallback.json` / `.md` |

冷启动 0.05 是 #29 的固定 holdout 诊断值，不是跨数据集或线上结论；不能把 0.04 写成“已解决冷启动”。

## 5. 大模型审核与证据

| 数字 | 值 | 命令 | 种子 | 输出 |
|---|---:|---|---:|---|
| 审核评估集 | `data/texts.csv` 前 200 条 | `python scripts/exp_llm_eval.py` | — | `reports/experiments/llm/eval.json` / `.md` |
| 旧 evidence_in_text | 96/200 | 同上；旧报告由 `python ml/train.py --llm` 生成 | — | `reports/llm.json` / `.md` |
| Accuracy / Macro-F1 | 0.825 / 0.8091 | `python ml/train.py --llm` | — | 同上 |
| 预测非 normal | 96，其中证据可回溯 96/96 | `python scripts/exp_llm_eval.py` | — | `eval.json` / `.md` |
| 预测 normal 证据空 | 104/104 | 同上 | — | 同上 |
| 金标非 normal 证据可回溯 | 89/107 | 同上 | — | 同上 |
| degraded / parse_retries / network_attempts | 0 / 0 / 0 | 同上 | — | 同上 |
| source 计数 | `{"mock": 200}` | 同上 | — | 同上 |
| 网络重试默认 | network_retries=2，backoff=0.25；5xx/超时重试，4xx 不重试 | `python -m pytest -q` 中的网络测试 | 42 | `tests/test_llm_network.py` |
| 解析重试默认 | parse_retries=1 | `python -m pytest -q` | 42 | `tests/test_llm_retry.py` |

旧 96/200 的分母是 200；新口径按预测/金标分层，不能把 96/96、104/104、89/107 混成一个“证据率”。

## 6. 性能

| 指标 | 值（ms） | 命令 | 输出 |
|---|---:|---|---|
| 1 用户 cold / warm P95 | 1.7623 / 1.8306 | `python scripts/exp_perf_benchmark.py` | `reports/experiments/perf/benchmark.json` / `.md` |
| 10 用户 cold / warm P95 | 2.7399 / 2.3674 | 同上 | 同上 |
| 100 用户 cold / warm P95 | 12.1777 / 7.9984 | 同上 | 同上 |
| 启动 data_load / fit / score | 16.7971 / 0.2250 / 0.4508 | 同上 | 同上 |
| legacy 100 用户 scoring_before 占比 | 86.4% | 同上 | 同上 |
| legacy vs current 100 用户 P95 speedup | cold 11.1695× / warm 1379.2673× | 同上 | 同上 |

性能表口径是 `FastAPI TestClient` 的正式 API 测量；legacy/current 的 Python 直调对照单独报告，不能和 TestClient 的 P95 混成同一行。

## 7. 测试与代码证据

| 项目 | 值/命令 | 输出 |
|---|---|---|
| 单元/接口/性能/LLM/UI 测试 | `python -m pytest -q` | 154 passed，27 subtests passed（本次环境；详见 pytest 输出） |
| 算法质量回归 | `python -m pytest -q tests/test_quality_contracts.py` | 与总套件一起通过 |
| 接口冒烟与降级 | `tests/test_api_smoke.py` | 登录/发布/推荐/batch/缓存/审核/统计/降级 |
| 缓存与 batch | `tests/test_api_cache.py` | 预计算、缓存、batch 一致性、清空 |
| 推荐性能基准 | `tests/test_perf_benchmark.py` | 统计与基准口径 |
| LLM 校验/重试/网络 | `tests/test_llm_validation.py`、`test_llm_retry.py`、`test_llm_network.py` | schema、证据、parse_retries、4xx/5xx |
| UI 四视图与安全 | `tests/test_ui_static.py` | 四视图、加载/空态/错误/权限、无动态 innerHTML |

## 8. 现场随机抽检示例

1. **有监督选择**：抽取 `reports/experiments/supervised/summary.json` 的 NB 验证均值 0.9152/测试 0.8823；运行 `python scripts/exp_supervised_summary.py`，读取对应字段。它由 720/180 holdout、5 折 seed 42 产生，不是 `reports/supervised.md` 的 675/225 基线。
2. **推荐冷启动**：抽取 `reports/experiments/recommend/compare.json` 的 SocialMF 冷启动 0.04；运行 `python scripts/exp_recommend.py`，固定 seed 42、8:2。旧 0.01 用 `python scripts/exp_socialmf_baseline.py` 从 Git e1d7734 复现。
3. **性能 P95**：抽取 `benchmark.json` 的 100 用户 cold P95；运行 `python scripts/exp_perf_benchmark.py`。耗时受机器影响，必须同机重测。
4. **审核评估**：抽取旧 96/200 或新 89/107；分别运行 `python ml/train.py --llm` 与 `python scripts/exp_llm_eval.py`，并保留各自分母。

## 9. 来源优先级与禁止项

- 数字优先级：`reports/experiments/` 的当前日志 > `reports/*.json/md` 基线 > 任务书参考值。任务书的 0.9055 / 0.2712 / SocialMF 0.1528 等旧基线不能改写成本项目实验当前结果。
- 所有数字必须能回到脚本、命令、seed、输出四个要素；只写“报告里有”不算可复现。
- 不修改 `reports/` 中生成数字来对齐报告；不挑选 seed 最高值；不把 `evidence_in_text` 96/200 直接当作非 normal 证据质量率。
- 耗时数字不跨机器/版本比较；默认 mock 的评估不冒充真实大模型效果。
