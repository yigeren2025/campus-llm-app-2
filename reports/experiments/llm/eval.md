# 审核与证据可回溯率评估（前 200 条）

## 1. 口径

- 数据：`data/texts.csv`，按数据集顺序取前 200 条。
- 后端：`mock` / 模型：`rule-mock`（mock 是默认后端）。
- 旧 `reports/llm.json` 和新报告分开记录，旧报告不修改。
- 不写时间戳；所有比例由同一份 JSON 中的分子/分母计算。

## 2. 新旧口径对照

| 指标 | 分子 | 分母 | 比例/值 | 说明 |
|---|---:|---:|---:|---|
| 旧 `evidence_in_text` | 96 | 200 | 0.4800 | 旧口径：分母为前 200 条，包含预测 normal |
| 预测非 normal | 96 | — | — | 计数 |
| 预测非 normal 且证据可回溯 | 96 | 96 | 1.0000 | 分母只含预测非 normal |
| 预测 normal | 104 | — | — | 计数 |
| 预测 normal 且证据为空 | 104 | 104 | 1.0000 | 分母只含预测 normal |
| 金标非 normal | 107 | — | — | 计数 |
| 金标非 normal 且证据可回溯 | 89 | 107 | 0.8318 | 分母只含金标非 normal |
| degraded | 0 | 200 | 0.0000 | 参与降级的条数 |
| parse_retries 累计 | 0 | — | — | sum(r.retries) |
| network_attempts 累计 | 0 | — | — | sum(r.attempts) |
| source=mock | 200 | — | — | source_counts={"mock": 200} |

旧报告对照：

- `reports/llm.json` 的 `evidence_in_text` 为 `96/200`（backend=`mock`，model=`rule-mock`）。
- 本次重算与旧报告匹配：`true`。

## 3. 按标签分层

| 标签 | 预测数 | 金标数 |
|---|---:|---:|
| normal | 104 | 93 |
| ad | 35 | 44 |
| abuse | 42 | 37 |
| privacy | 19 | 26 |

预测 normal 的证据全部为空；预测非 normal 的证据全部来自原文。
金标非 normal 的分母是 107，不把 93 条金标 normal 混入。

## 4. 运行元信息

- degraded: `0` / 200
- parse_retries_total: `0`
- network_attempts_total: `0`
- source_counts: `{"mock": 200}`

## 5. 结论

- 旧 `evidence_in_text` 仍为 96/200。旧分母含全部 200 条；其中 104 条预测 normal 的证据按规则为空，所以旧口径不能直接当作非 normal 证据质量率。
- 新口径：预测非 normal 证据可回溯 96/96；预测 normal 证据为空 104/104。
- 金标非 normal 证据可回溯 89/107；仍有 18 条金标非 normal 未得到可回溯证据。
- 默认 mock 运行：degraded=0，parse_retries_total=0，network_attempts_total=0，source_counts={"mock": 200}。

## 6. 复现与审计

```powershell
python scripts/exp_llm_eval.py
```

- 输出：`reports/experiments/llm/eval.json`、`reports/experiments/llm/eval.md`。
- JSON 的 `per_text` 保存每条 text_id、金标/预测标签、原文、证据、evidence_span、轨迹标记、降级/重试/来源/attempts。
- 本脚本只读旧 `reports/llm.json`，不改 LLM 判定、不改旧报告。
