# 系统架构、接口约定与数据流

本文面向第一次接手项目的同学：先给出模块和依赖边界，再说明 CSV 数据、Web 请求流程、API 契约，以及冷启动和缓存分别位于哪里。接口字段以当前 `app/main.py` 和 `ml/llm_client.py` 为准；实验数字和算法解释分别见 [supervised.md](supervised.md)、[recommend.md](recommend.md) 和 [data.md](data.md)。

## 1. 模块图

```text
浏览器（app/static/index.html）
        │ fetch JSON
        ▼
app/main.py  ── FastAPI 路由 ── 登录 / 发布审核 / 推荐 / batch / 缓存 / 审核记录 / 统计
        │
        ├── ml/data.py        读 CSV、构建 R、分层切分
        ├── ml/recommend.py   Popularity / ItemKNN / MF / SocialMF、P@K/R@K、冷启动
        ├── ml/llm_client.py  mock/云端/本地后端、结构化输出校验、网络重试与降级
        ├── ml/supervised.py  逻辑回归、KNN、NB、决策树
        ├── ml/cluster.py     K-Means、轮廓系数
        └── ml/metrics.py     Accuracy/Macro-F1、纯度、NMI、均值标准差

scripts/  实验与报告脚本（只写 reports/，不反向依赖 app/）
reports/  生成物：实验表格、JSON、SVG、性能与审核评估
tests/    unittest/pytest 测试
docs/     设计、数据、实验解释与交付文档
```

依赖边界：

- 浏览器只通过 HTTP API 访问后端，不在前端做审核判定或推荐训练。
- `app/main.py` 只依赖 `ml/` 的算法/客户端，不把实验脚本 import 进请求路径。
- `scripts/exp_*.py` 可以读 `data/` 和 `ml/`、写 `reports/`；`app/` 不依赖实验脚本。
- `ml/` 只依赖标准库和 `numpy`；LLM 调用用标准库 `urllib`，不依赖第三方 SDK。
- 测试可以 import `app` / `ml` / `scripts`；生产请求不会依赖测试数据。

## 2. 模块职责

| 模块 | 主要职责 | 关键入口 |
|---|---|---|
| `app/main.py` | FastAPI 应用、路由、启动预热、推荐/解释缓存 | `recommend`、`recommend_batch`、`publish` |
| `app/static/index.html` | 四视图单页：身份/发布/推荐/审核记录 | 调用 `/api/*`，DOM 用 `textContent` |
| `ml/data.py` | 加载 CSV、交互矩阵 `R`、分层 holdout / k-fold | `load_all`、`build_matrix`、`stratified_*` |
| `ml/recommend.py` | 推荐基线、ItemKNN、MF、SocialMF 与冷启动 | `ItemKNN.fit`、`SocialMF.fit`、`cold_start_users` |
| `ml/llm_client.py` | 多后端调用、schema 校验、证据 span、重试/降级 | `LLMClient.moderate`、`chat` |
| `ml/supervised.py` | 四类审核分类模型 | `LogisticRegression.fit` 等 |
| `ml/cluster.py` | K-Means 与轮廓系数 | `kmeans`、`choose_k` |
| `ml/metrics.py` | 分类、聚类指标 | `classification_metrics`、`normalized_mutual_info` |
| `ml/train.py` | 基线实验总入口（会写 `reports/`） | `python ml/train.py --all` |

## 3. 数据表与字段

当前数据规模：320 个用户、60 个内容、5290 条交互、900 条审核文本、971 条社交边、5290 行情境特征（与交互逐行对齐）。

| 文件 | 行数 | 字段 |
|---|---:|---|
| `data/users.csv` | 320 | `user_id, age, dept, device, group_id, signup_day` |
| `data/items.csv` | 60 | `item_id, title, category, owner_id, created_ts` |
| `data/interactions.csv` | 5290 | `user_id, item_id, ts, hour, device, action, dwell_sec, is_noise` |
| `data/texts.csv` | 900 | `text_id, text, label, label_source` |
| `data/social.csv` | 971 | `src, dst, weight` |
| `data/context.csv` | 5290 | `user_id, item_id, hour, device, is_evening` |

约定：

- `interactions.csv` 是隐式反馈来源，`R[i, j] = 1` 表示用户交互过内容；推荐候选排除 `R_train[i, j] == 1`。
- `texts.csv` 的 label 为 `normal / ad / abuse / privacy`；`label_source` 用于区分第一/第二标注组，噪声分析见 [data.md](data.md)。
- `social.csv` 的 `src/dst` 是用户编号，`weight` 用于构建对称矩阵 `W`。
- `context.csv` 不是推荐/审核模型的必需输入，保留用于情境分析。

## 4. 请求流程与数据流

### 4.1 启动

1. `app/main.py` 读 `data/`，构建 `R` 和 `W`。
2. `@app.on_event("startup")` 拟合 `ItemKNN(topk=30)`，预计算 `ENGINE["scores"]`，建立 `items` 与 `user_ids` 映射。
3. 请求阶段只读取预计算分数；不重复拟合模型、不重复 `score(R)`。

### 4.2 发布审核

```text
POST /api/publish {text}
  -> ENGINE["llm"].moderate(text)
  -> LLMClient.chat（mock 或真实后端，可能网络重试/降级）
  -> 校验 label/confidence/evidence；合法 evidence 保留，缺失/伪造证据按原文修复
  -> 返回 audit 字段，并 append 到 ENGINE["audit"]
  -> 前端刷新 /api/audit
```

返回的 `audit` 字段：

```json
{
  "label": "ad",
  "confidence": 0.62,
  "evidence": "论文答案",
  "evidence_span": [2, 6],
  "retries": 0,
  "degraded": false,
  "source": "mock",
  "attempts": 0
}
```

- `label` 只允许 `normal / ad / abuse / privacy`；`normal` 的 evidence 必为空。
- `evidence` 是 `text` 的连续子串；`evidence_span` 为 `[start, end]`，可由 `text[start:end]` 复核。
- `source` 为 `api` 或 `mock`；网络失败降级时 `degraded=true`、`source=mock`。
- `retries` 是解析重试次数，`attempts` 是该次 `moderate` 累计的网络尝试次数。

### 4.3 推荐

```text
GET /api/recommend?user_id=u0318&k=10
  -> 查 ENGINE["cache"][f"{user_id}:{k}"]
  -> 未命中：取 ENGINE["scores"]，过滤 R[i, j] == 1
  -> 排序、切片 Top-K
  -> 解释缓存 ENGINE["explain_cache"][(user, item, reason)]
  -> 返回 [{item_id, title, category, score, reason}]
```

`POST /api/recommend_batch` 接收 `{"user_ids": [...], "k": 10}`，返回：

```json
{"k": 10, "results": {"u0318": [/* 与单用户相同 */]}}
```

批量和单用户走同一个 `_recommend_for_user`，结果一致。`POST /api/cache/clear` 清空 result/explain 两级缓存；页面只读静态数据，发布内容不会改变 `R`，因此当前缓存不需要因发布而失效；修改数据/模型或需要基准测试时显式清空或重启。

## 5. API 契约

| 方法与路径 | 请求 | 成功返回 | 错误 |
|---|---|---|---|
| `GET /` | 无 | HTML 单页 | — |
| `POST /api/login` | `{"user_id": "u0001"}` | `{"user_id","name"}` | 404 用户不存在 |
| `POST /api/publish` | `{"text": "..."}` | `{"audit": {...}, "published": true/false}` | 400 文本过短；LLM 失败不 500，走降级 |
| `GET /api/recommend` | `user_id`, `k`（默认 10） | `[{item_id,title,category,score,reason}]` | 404 用户不存在 |
| `POST /api/recommend_batch` | `{"user_ids":[...],"k":10}` | `{"k":...,"results":{...}}` | 400 参数类型；404 用户不存在 |
| `POST /api/cache/clear` | 无 | `{"cleared":true,"cache_size":0,"explain_cache_size":0}` | — |
| `GET /api/audit` | `limit`（默认 20） | 最近审核记录列表 | — |
| `GET /api/stats` | 无 | `{users,items,interactions,llm_backend,llm_model,warm_sec,cache_size,explain_cache_size,scores_ready}` | — |

前端未登录时发布/推荐会显示“请先登录”，这是页面流程提示；后端没有鉴权中间件，不能把它当作生产级权限系统。

## 6. 冷启动与缓存的位置

### 6.1 冷启动

- 定义：训练集交互数 `<3` 为冷启动用户，见 `SocialMF(cold_min_inter=3)`。
- `folding_in` 开关在 `SocialMF.fit` 结束后，用社交邻居最终 `P` 的加权平均替换冷启动用户。
- `normalize_social` 只把社交步长除以加权度，不改变交互信息。
- 第 25 个提交的固定协议（8:2、seed=42、训练 4320/测试 970、20 个冷启动用户）和第 29 个提交的冷启动策略对照在 `reports/experiments/recommend/`；结论见 [recommend.md](recommend.md)。

### 6.2 缓存

| 缓存 | 位置 | 键 | 清空 |
|---|---|---|---|
| 预计算分数 | `ENGINE["scores"]` | 全用户 × 内容矩阵 | 重启/重新 startup |
| Top-K 结果 | `ENGINE["cache"]` | `user_id:k` | `/api/cache/clear` 或重启 |
| 解释 | `ENGINE["explain_cache"]` | `(user_id, item_id, reason)` | `/api/cache/clear` 或重启 |

缓存只对当前静态 `data/`、`R`、拟合后的 ItemKNN 和 LLM 配置有效；换数据、换模型或改缓存逻辑需要重新预热，不能把旧缓存当作新模型结果。

## 7. LLM 后端与降级

- `LLM_BACKEND` 默认 `mock`，此时 `model=rule-mock`，`chat` 直接走规则，不发网络请求。
- 真实后端通过 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` 配置；`PROFILES` 包含 `local / ollama / dashscope / deepseek / zhipu`。
- 网络 5xx/超时会按 `network_retries` 重试并指数退避；4xx 不重试；耗尽后降级到 `mock`，结果 `degraded=true`、`source=mock`。
- 解析/校验失败按 `parse_retries` 追加纠错 prompt；重试耗尽后安全回退。
- 审核评估见 `reports/experiments/llm/eval.md`（旧 96/200 与新分口径）；性能基准见 `reports/experiments/perf/benchmark.md`。

## 8. 运行与测试

```bash
# 运行依赖
pip install -r requirements.txt
# 开发/测试依赖（含 pytest）
pip install -r requirements-dev.txt

# 默认 mock，离线启动 Web
python app/main.py                  # http://127.0.0.1:8000

# 基线实验（会写 reports/）
python ml/train.py --all

# 测试
pytest -q
```

详细的可复现实验命令见 [README](../README.md) 的“一键复现”，实验数字—脚本—种子对应关系见交付附录。不要把 `reports/` 中的生成数字手工改成与脚本不一致的值。

## 9. 已知边界

- 当前是固定数据、固定随机种子、单次留出/固定 holdout 的课程项目；不能把 `reports/` 的数值当成跨数据集结论。
- 后端的“登录”只验证用户编号存在；权限提示只在前端，不构成生产鉴权。
- 推荐模型在启动时拟合，发布审核不会在线更新交互矩阵；缓存不承担在线学习职责。
- 真实 LLM 需要相应环境变量和网络；默认 mock 的审核结果只用于离线演示与回归测试。
