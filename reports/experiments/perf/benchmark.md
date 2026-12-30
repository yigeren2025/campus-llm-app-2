# 推荐接口 P95 性能基准与耗时分解

## 1. 口径

- 样本：`data/users.csv` 原顺序中前 100 个有 >=10 个未交互候选的用户；1/10 用户为前 1/前 10。
- 参数：`k=10`，LLM=`mock`/`rule-mock`，不联网。
- 重复：1 用户 30 次，10 用户 30 次，100 用户 20 次。
- 预热：先跑一遍不落表的 100 用户 batch；之后每次 cold 先清缓存。
- 正式 API 层：FastAPI TestClient (in-process, no network)；legacy 参考层：Python direct legacy reference (no HTTP)。
- 冷缓存：每次先 `POST /api/cache/clear`（清结果缓存和解释缓存），再发 batch；热缓存：同一 batch 紧接再发一次。
- startup 的 data_load/model_fit/score_precompute 单列，不计入单次推荐 P95。

机器：

- OS：`Windows-11-10.0.26100-SP0`
- Python：`3.13.12`
- NumPy：`2.5.5`
- CPU 数：`24`

完整 100 个用户列表在 `benchmark.json` 的 `sample.users`，1/10 用户样本是其前缀。

## 2. 正式 API 基准（P50/P95/P99，ms）

| 用户数 | 缓存 | 样本数 | P50 | P95 | P99 |
|---:|---|---:|---:|---:|---:|
| 1 | cold | 30 | 1.4713 | 1.7623 | 1.8744 |
| 1 | warm | 30 | 1.3007 | 1.8306 | 1.9313 |
| 10 | cold | 30 | 2.3100 | 2.7399 | 2.8935 |
| 10 | warm | 30 | 1.7659 | 2.3674 | 2.5117 |
| 100 | cold | 20 | 11.0569 | 12.1777 | 12.4231 |
| 100 | warm | 20 | 7.3323 | 7.9984 | 8.4936 |

`cases` 保留每次 latency（`raw_ms`）。冷缓存每批的 LLM explain 调用数应为 `用户数 × 10`，热缓存应为 0；`benchmark.json` 中逐次记录。

## 3. 启动阶段（一次，单独列出）

| 阶段 | 耗时 ms |
|---|---:|
| data_load | 16.7971 |
| model_fit | 0.2250 |
| score_precompute | 0.4508 |

启动后 `ENGINE['warm_sec']`：`0.0` 秒；该项不加入请求 P95。

## 4. 请求阶段分解（中位数，括号内为占比）

### 4.1 当前路径（current）

| 用户数 | 缓存 | sorting | explain | serialization | batch_overhead | total+ser |
|---:|---|---:|---:|---:|---:|---:|
| 1 | cold | 0.0227 (26.4%) | 0.0174 (20.3%) | 0.0255 (29.7%) | 0.0192 (22.4%) | 0.0859 |
| 1 | warm | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.0156 (95.1%) | 0.0008 (4.9%) | 0.0164 |
| 10 | cold | 0.1442 (27.8%) | 0.1260 (24.3%) | 0.1072 (20.7%) | 0.1348 (26.0%) | 0.5182 |
| 10 | warm | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.0906 (97.1%) | 0.0027 (2.9%) | 0.0933 |
| 100 | cold | 1.2689 (28.0%) | 1.1618 (25.7%) | 0.8516 (18.8%) | 1.2132 (26.8%) | 4.5268 |
| 100 | warm | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.7972 (98.1%) | 0.0163 (2.0%) | 0.8127 |

占比的分母是 `direct_plus_serialization_ms`；`serialization` 用同一 payload 的 JSONResponse 编码测量。

### 4.2 legacy 参考路径（无缓存）

| 用户数 | scoring_before | items_map | sorting | explain | batch_overhead | total |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3242 (86.6%) | 0.0052 (1.4%) | 0.0167 (4.5%) | 0.0147 (3.9%) | 0.0156 (4.2%) | 0.3742 |
| 10 | 3.2015 (86.3%) | 0.0481 (1.3%) | 0.1749 (4.7%) | 0.1510 (4.1%) | 0.1489 (4.0%) | 3.7094 |
| 100 | 34.0661 (86.4%) | 0.4908 (1.2%) | 1.7107 (4.3%) | 1.5244 (3.9%) | 1.4670 (3.7%) | 39.4243 |

legacy 每次请求重新 `score(R)`、重建 `items` 映射、对每个候选调用 `explain`，没有结果缓存或解释缓存。

## 5. Before / After 对照（同一 Python 直调层）

| 用户数 | legacy P95 | current cold P95 | current warm P95 | cold speedup | warm speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5414 | 0.0709 | 0.0022 | 7.6361x | 246.0909x |
| 10 | 4.5124 | 0.4684 | 0.0059 | 9.6336x | 764.8136x |
| 100 | 41.7918 | 3.7416 | 0.0303 | 11.1695x | 1379.2673x |

这张 before/after 表不是 TestClient 的 HTTP 结果：legacy 与 current 都在 Python 直调层；`app.main.recommend_batch` 直接调用，未经过 HTTP 序列化。正式 API 表在第 2 节，两个层级的 P95 不混用。

## 6. 结论

- 正式 API 基准使用 FastAPI TestClient；P95 来自完整重复样本，不是单次请求。
- 当前路径的 100 用户冷启动成本较分散：sorting、explain、serialization、batch_overhead 分别约 28.0%/25.7%/18.8%/26.8%；热缓存命中后 sorting/explain 为 0，direct+serialization 几乎全是序列化。
- legacy 参考路径在每次请求里重复 score、重建 items 并逐候选 explain；100 用户时 scoring_before 约占 86.4%，是旧路径的主要成本。
- 当前路径把 score 预计算移到 startup，并复用结果/解释缓存；正式 API 100 用户的 cold/warm P95 为 12.1777/7.9984 ms；payload 约 183089 字节，序列化和 ASGI 传输仍有成本。
- 小样本 P95 受进程噪声影响；1 用户 warm 的 P95 可能高于 cold，判断缓存收益时同时看 P50、100 用户样本和逐次 LLM 调用数。
- 具体 phase 占比见第 4 节；batch_overhead 是未单独计时的循环、缓存键检查、结果组装等残差，不把它误读为某个单一 API 调用。
- 本轮没改 app/main.py 或第 37 个提交的缓存/预计算逻辑；mock、无网络、无时间戳。

## 7. 复现

```powershell
python scripts/exp_perf_benchmark.py
```

- 输出：`reports/experiments/perf/benchmark.json`、`reports/experiments/perf/benchmark.md`。
- JSON 保留 cases 和 before_after 的 raw_ms、P50/P95/P99、样本数、warmup、机器信息、阶段中位数与占比、full user list。
- 本报告不含时间戳；raw latency 会随机器/进程状态变化，必须在同机重新测量。
