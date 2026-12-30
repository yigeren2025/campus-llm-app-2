# 答辩问答预案

> 配套 [defense_slides.pptx](defense_slides.pptx) 与 [report.pdf](report.pdf)。
> 共 14 题，每题回答控制在 2—4 句；给出证据文件和可直接执行的命令。数字统一以 [report_appendix.md](report_appendix.md) 及 `reports/` 当前输出为准，不新增实验、不改报告数字。

## 现场复现入口（先记两处）

1. **有监督（NB 0.9152）**：`python scripts/exp_supervised_summary.py`
2. **LLM 旧口径（96/200）**：`python ml/train.py --llm`

追问新分母或性能时，再执行：

```bash
python scripts/exp_llm_eval.py        # 96/96、104/104、89/107
python scripts/exp_perf_benchmark.py  # 100 用户冷/热 P95
```

这些脚本会重写 `reports/` 下同名输出；现场只做确认，不提交运行产物。旧 96/200 与新 96/96 的分母不同，不能在同一个证据率里混用。

---

## Q1 为什么最终推荐 NB，不选验证最高的 LR？

**回答：** 验证最高组是 0.9152，17 个配置并列：LR 16 个加 NB；LR 的 24 个配置在验证上大量并列，说明该网格对 LR 的区分度不足。NB 在同一最高组内的测试 Macro-F1 为 0.8823、Accuracy 0.8944，5 折平均训练仅 0.002527s（LR 为 0.074308s、树为 1.444489s）。因此 NB 是本协议下更简单、更快的代表模型，不是说 NB 在统计上显著优于 LR，换数据或协议结论可能变化。

**证据：** [report.md](report.md) §4.3；`reports/experiments/supervised/summary.json` / `.md`；`reports/experiments/supervised/models_search.md`。
**命令：** `python scripts/exp_supervised_summary.py`

## Q2 0.01 到 0.04 是调参还是修 bug？

**回答：** 这是符号修复，不是调参：`e1d7734` 旧实现的社交更新用加号，把 P 推离邻居；当前实现用减号并显式 `social_factor=2.0`，把 P 拉向邻居。旧符号在当前 #25 协议下冷启动为 0.01，修复后为 0.04；社交 dispersion 从 4.569329 降到 0.016065，方向与符号修正一致。后面的 0.04→0.045 是网格搜索，0.045→0.05 是额外 ItemKNN 混合，不能写成同一模型连续调参。

**证据：** `reports/experiments/recommend/socialmf_baseline.md`；[report.md](report.md) §6.2。
**命令：** `python scripts/exp_socialmf_baseline.py`

## Q3 冷启动 0.05 为什么不是已经解决？

**回答：** 20 名冷启动用户的训练交互为 0—2 条、均值 1.45，邻居向量本身不可靠，社交项只做 L-P 平滑，不新增交互信号。0.04 是当前默认，0.045 来自 36 组搜索，0.05 是额外 ItemKNN 混合（beta 0.75）且只对冷启动用户混合。它仍是当前固定 holdout 的诊断值，不是跨数据集或线上效果，所以不能写成“已经解决冷启动”。

**证据：** `reports/experiments/recommend/socialmf_baseline.md`；`reports/experiments/recommend/coldstart_fallback.md`；[report.md](report.md) §6.3。
**命令：** `python scripts/exp_coldstart_fallback.py`

## Q4 96/200 是什么率？为什么还有 96/96？

**回答：** 旧 `evidence_in_text` 是 96/200，分母是全部 200 条审核文本，里面包含预测 normal；旧 Acc/Macro-F1 为 0.825/0.8091。新口径按预测/金标分层：预测非 normal 的证据可回溯 96/96、预测 normal 的证据为空 104/104、金标非 normal 的证据可回溯 89/107。四个比率的分子分母都不同，分别回答问题，不能合成一个“证据率”，也不能把旧 96/200 直接当非 normal 证据质量率。

**证据：** [report.md](report.md) §7.3；`reports/experiments/llm/eval.json` / `.md`；`reports/llm.md`。
**命令：** `python ml/train.py --llm`（旧 96/200）；`python scripts/exp_llm_eval.py`（新分层）

## Q5 四算法协议公平吗？

**回答：** 四个模型使用同一用户 8:2 留出、同一 `seed=42`、同一训练/测试矩阵（4320/970）、同一候选池（`Rtr==0`，14880 个）和同一 `k=10`；20 名冷启动用户按训练交互 `<3` 定义。所有模型只在训练集拟合，测试集不参与训练或候选生成。ItemKNN 整体 P@10 0.2153 最高，SocialMF 0.1959 高于 MF 0.1781；这是同协议下的模型差异，不是测试集挑选。

**证据：** [report.md](report.md) §6.1；`reports/experiments/recommend/protocol.md`；`compare.md`。
**命令：** `python scripts/exp_recommend.py`

## Q6 缓存失效规则是什么？

**回答：** 启动时拟合 ItemKNN 并预计算全量分数；结果缓存按 `user_id:k`，解释缓存按用户/物品/理由，`/api/cache/clear` 同时清两种缓存，重启也会重建。发布只追加审核记录，不修改固定的交互矩阵 `R`，所以发布不需要让推荐缓存失效。具体行为由接口测试覆盖；当前数据是静态的，没有在线推荐更新。

**证据：** `tests/test_api_cache.py`；`reports/experiments/perf/benchmark.md`；[report.md](report.md) §8.3。
**命令：** `python -m pytest -q tests/test_api_cache.py`

## Q7 LLM 失败会不会让发布返回 500？

**回答：** 不会：5xx/超时会按 2 次重试、0.25s 指数退避；4xx 不重试；重试耗尽或 4xx 后降级到 mock，业务仍返回 200，并在 audit 中保留 `degraded=True`、`source='mock'`、`attempts`、`retries`。解析失败还会在 `parse_retries`（默认 1）内追加纠错提示，仍失败则安全回退。测试用 mock/patch 模拟网络失败，默认 mock 路径不发真实请求。

**证据：** `tests/test_llm_network.py`；`tests/test_api_smoke.py`；[report.md](report.md) §7.2。
**命令：** `python -m pytest -q tests/test_llm_network.py tests/test_api_smoke.py`

## Q8 前端登录是服务端鉴权吗？

**回答：** 不是；当前只校验用户编号是否存在，当前用户状态保存在页面内存，用于四视图流程提示。后端没有登录会话、权限模型或服务端鉴权；报告和贡献文档都明确写了这个边界。如果要做生产系统，需要另外加入服务端认证、授权和审计，不能把现在的页面提示说成安全控制。

**证据：** `app/static/index.html`；`tests/test_ui_static.py`；[report.md](report.md) §2.3。
**命令：** `python -m pytest -q tests/test_ui_static.py`

## Q9 任务书的 0.9055 / 0.2712 / 0.1528 为什么不同？

**回答：** 0.9055 是任务书旧基线（KNN k=3）；当前主实验是 720/180、5 折、31 候选，选中测试 KNN Macro-F1 0.8748，LR/NB/树为 0.8823，协议、候选和划分都不同。0.2712 是旧聚类参考；当前 70 次网格 row L2、k=2 为 0.1432/均值 0.143307，raw R 为 0.262478，任务书特征/seed 未注明，无法精确复现。0.1528 是 SocialMF 旧参考；当前固定协议为 0.1959，旧符号冷启动 0.01、当前修复 0.04，属于不同实现/epoch 上下文。报告第 9.2 节只把这三个值当旧参考，不用它们覆盖当前结果。

**证据：** [report.md](report.md) §5.2、§6.4、§9.2；`reports/cluster_search.md`；`reports/experiments/recommend/compare.md`。
**命令：** `python scripts/exp_cluster_search.py`；`python scripts/exp_recommend.py`

## Q10 哪两个数字可以现场复现？

**回答：** 第一个是 `python scripts/exp_supervised_summary.py`，看 NB 验证 0.9152、测试 Macro-F1 0.8823；第二个是 `python ml/train.py --llm`，看旧 `evidence_in_text` 96/200、Accuracy 0.825。若追问新分母，运行 `python scripts/exp_llm_eval.py` 会给出 96/96、104/104、89/107；若追问 P95，运行 `python scripts/exp_perf_benchmark.py`，100 用户冷/热 P95 为 12.1777/7.9984 ms（仅同机比较）。现场不重跑 36 组搜索，结果路径见 `docs/report_appendix.md`。

**证据：** [report_appendix.md](report_appendix.md) §8；`reports/experiments/supervised/summary.md`；`reports/llm.md`。
**命令：** `python scripts/exp_supervised_summary.py`；`python ml/train.py --llm`；追问时 `python scripts/exp_llm_eval.py` / `python scripts/exp_perf_benchmark.py`

## Q11 测试真的覆盖失败场景吗？

**回答：** 当前 `pytest -q` 为 154 passed、27 subtests passed，3 条 warning 是 Starlette/httpx 与 FastAPI `on_event` 弃用提示，不是失败。`test_api_smoke.py` 覆盖 500/401、坏 JSON/坏 payload、登录/发布/推荐/降级；`test_llm_network.py` 覆盖 5xx 退避、4xx 不重试、耗尽降级；`test_ui_static.py` 覆盖四视图、加载/空态/错误/权限与无动态 `innerHTML`。测试不联网，网络失败通过 patch 模拟。

**证据：** `tests/test_api_smoke.py`；`tests/test_llm_network.py`；`tests/test_ui_static.py`；[report.md](report.md) §8.4。
**命令：** `python -m pytest -q`

## Q12 你们的创新点是什么？

**回答：** 第一是把大模型审核做成可审计链路：严格 schema、原文证据 span、解析重试、4xx 不重试/5xx 重试、降级 metadata。第二是可复核的失败复现：SocialMF 旧符号 0.01、修复 0.04、搜索 0.045、混合 0.05 分阶段呈现，不把失败藏掉。第三是数字—脚本—seed—输出对照和固定协议，让报告结论可回查；这些是工程增量，不夸大为生产级研究创新。

**证据：** [report_appendix.md](report_appendix.md)；`ml/llm_client.py`；`reports/experiments/recommend/socialmf_baseline.md`。
**命令：** `python -m pytest -q`；`git log --oneline -- docs/report_appendix.md`

## Q13 为什么分工是 22:22？

**回答：** 正式分工取提交单元 44 的记录：Ren 22、ganyi 22，各 50.0%；8 个 merge 全部由 Ren 完成集成，按计划书不计入内容贡献。后面的 #45/#46/#47 是报告、PDF 与演示交付文档，不改写这份正式分工表，因此当前 `git shortlog` 可能比 22:22 多出交付提交。报告采用 [contributions.md](contributions.md) 的 #44 口径，不把 merge 混入个人内容贡献。

**证据：** [contributions.md](contributions.md)；[report.md](report.md) §9.4。
**命令：** `git shortlog -sn --no-merges HEAD`；`git log --merges --oneline`

## Q14 API P95 和 legacy 直调为什么不能写成同一张表？

**回答：** 正式的 100 用户 API P95 是 FastAPI TestClient 测量：cold 12.1777 ms、warm 7.9984 ms；启动阶段 data_load/model_fit/score 单独为 16.7971/0.2250/0.4508 ms。legacy 对照是 Python 直调：scoring_before 占 86.4%，加速 11.1695×/1379.2673× 只属于直调层，不能和 TestClient 混写。1 用户 warm P95 略高于 cold 是小样本噪声，100 用户冷/热差异更稳定；耗时必须在同机重测。

**证据：** `reports/experiments/perf/benchmark.md`；[report.md](report.md) §8.2；[report_appendix.md](report_appendix.md) §6。
**命令：** `python scripts/exp_perf_benchmark.py`
