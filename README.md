# 校园社群大模型推荐与内容审核平台（课程综合项目基线）

本仓库是《人工智能》课程综合项目的**起点工程**。平台面向校园社群场景：用户登录后可以发布内容，系统先对内容做审核并返回标签、置信度和证据；推荐流会给出 Top-K 结果和对应理由，审核结果可在页面中查看。

课程以两人一组、两周时间完成项目：在教师给定基线之上完成超参数实验、推荐算法对比与大模型模块改造，并提交可离线演示的应用。当前仓库只包含**基线版本**，代码中故意保留了若干与注释不一致的实现，供后续实验定位和修正。

安装依赖后，基线默认使用 `mock` 大模型后端，**不需要 GPU，也不需要联网**即可跑通数据生成、基线实验和 Web 演示。接入真实大模型时只改环境变量，不改业务代码。

> 除特别说明外，下文命令都在**项目根目录**（即包含本 `README.md` 的目录）执行。所有路径、文件名和端口均与当前基线代码一致。

## 1. 项目简介

- **数据**：由 `scripts/gen_data.py` 合成 D1—D4，覆盖交互、文本、社交关系和情境特征。
- **机器学习与推荐**：有监督分类（逻辑回归、KNN、高斯朴素贝叶斯、CART 决策树）、K-Means 分群与轮廓系数、推荐算法（Popularity、ItemKNN、MF、SocialMF）。
- **大模型模块**：内容审核与推荐解释，默认由离线规则替身 `mock` 实现；支持切换到本地或国内开源大模型服务。
- **Web 应用**：FastAPI 后端加单页前端，包含身份、发布、推荐流和审核记录四个功能入口。

系统模块、接口契约、请求流程以及冷启动/缓存位置见 [docs/architecture.md](docs/architecture.md)；3—5 分钟演示脚本与录屏清单见 [docs/demo.md](docs/demo.md)；录屏成品见 [docs/demo.mp4](docs/demo.mp4)，字幕见 [docs/demo.srt](docs/demo.srt)。

## 2. 环境与安装

### 2.1 环境要求

- Python 3.10 及以上（本文档在 Windows + Python 3.13 下验证）。
- 直接依赖只有 `requirements.txt` 中的三个包：`numpy`、`fastapi`、`uvicorn`；其余依赖由 pip 自动安装。
- 默认 `mock` 后端不需要 GPU、不需要真实的模型服务，也不需要联网；只有切换到 `local`、`ollama`、`dashscope`、`deepseek`、`zhipu` 时才需要对应的本地服务、模型或 API Key。

### 2.2 创建虚拟环境并安装依赖

Linux / macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果 PowerShell 提示脚本被禁止执行，可只在当前窗口临时放开：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

也可以使用 Windows 的 CMD 激活：`.venv\Scripts\activate.bat`。如果系统里没有 `py` 命令，请把 `py -3` 换成 `python` 或 `python3`。

首次安装依赖需要能访问 PyPI。如果默认源下载缓慢，可以在安装命令中临时指定国内镜像（不会修改 `requirements.txt`）：

```bash
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 3. 从全新环境启动

以下是从一个空目录开始的完整顺序（Linux / macOS 版；Windows 使用 2.2 节的 PowerShell 命令创建并激活虚拟环境）：

```bash
# 1. 获取代码并进入项目根目录
git clone https://github.com/yigeren2025/campus-llm-app-2.git
cd campus-llm-app-2

# 2. 创建并激活虚拟环境（Windows 见 2.2 节）
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装依赖
python -m pip install -r requirements.txt

# 4. 生成 D1—D4 数据
python scripts/gen_data.py

# 5. 复现全部基线实验，生成 reports/
python ml/train.py --all

# 6. 启动 Web 服务
python app/main.py
```

完成第 4 步后，终端应打印：

```text
users=320 items=60 social=971 interactions=5290 texts=900
```

完成第 5 步后，终端应打印 `done -> reports`，`reports/` 下会生成或更新 4 组 JSON/Markdown 文件。第 6 步启动后，在浏览器打开 `http://127.0.0.1:8000`。

## 4. 数据（D1—D4）

### 4.1 生成方式

```bash
python scripts/gen_data.py
```

脚本默认把 6 个 CSV 写入 `data/`，并覆盖同名文件。默认随机种子为 `20260101`；也可以用 `--seed` 指定种子，例如：

```bash
python scripts/gen_data.py --seed 20260101
```

`data/` 下同时包含辅助文件 `users.csv`（320 名用户）和 `items.csv`（60 条内容）。**所有数据全部由脚本合成，必须保留这一来源，禁止替换为公开数据集冒充自建数据。**

### 4.2 数据集说明

| 数据 | 文件 | 规模 | 内容 |
|---|---|---|---|
| D1 交互数据 | `data/interactions.csv` | 5290 条；320 用户 × 60 内容 | 用户与内容的点击/收藏日志，含 `is_noise` 标记，约 5% 为误点噪声。 |
| D2 文本语料 | `data/texts.csv` | 900 条 | 四类标签 `normal` / `ad` / `abuse` / `privacy`，用于审核模型；约 8% 由第二标注组产生，带有标注噪声。 |
| D3 社交关系 | `data/social.csv` | 971 条边 | 带权重无向关系（`src`、`dst`、`weight`），用于 SocialMF 等社交正则方法。 |
| D4 情境特征 | `data/context.csv` | 5290 行，与 D1 逐行对齐 | 时段 `hour`、设备 `device` 和是否晚间；晚间字段名为 `is_evening`，由 `hour >= 18` 计算。 |

## 5. 基线实验与报告

### 5.1 运行命令

先确保 `data/` 已生成，然后运行：

```bash
python ml/train.py --all
```

`--all` 会串行运行四部分基线：有监督分类网格搜索、K-Means 分群、推荐算法对比和大模型审核。命令必须在项目根目录执行，因为脚本以相对路径读取 `data/` 并写入 `reports/`。

### 5.2 报告产物

每次运行会生成以下 4 组文件；每组包含同名的 `.json` 和 `.md`，内容对应同一次实验结果：

| 文件 | 内容 | 用途 |
|---|---|---|
| `reports/supervised.{json,md}` | 逻辑回归、KNN、高斯朴素贝叶斯、CART 的网格搜索与 Accuracy / Macro-F1 | 提供有监督实验的完整参数组合和对比表。 |
| `reports/cluster.{json,md}` | K-Means 在不同 `k` 下的轮廓系数与 inertia | 选择用户分群数量和汇报聚类结果。 |
| `reports/recommend.{json,md}` | Popularity、ItemKNN、MF、SocialMF 的 P@10、R@10、冷启动 P@10 与耗时 | 对比推荐算法并分析冷启动表现。 |
| `reports/llm.{json,md}` | 审核模块的 Accuracy、Macro-F1、证据可回溯数量与耗时 | 记录默认大模型后端的审核基线。 |

JSON 保留了可直接读取的字段和数值，方便后续分析；Markdown 是整理好的表格或摘要，可直接引用到报告中。不要把报告数字手工改成与脚本结果不一致的值。

## 6. 一键复现

基线中已经提供了 `scripts/run_all.sh`，它会：

1. 切换到项目根目录；
2. 执行 `python scripts/gen_data.py`；
3. 执行 `python ml/train.py --all`；
4. 打印提示，告知结果已写入 `reports/`。

执行方式：

```bash
bash scripts/run_all.sh
```

成功后终端最后应看到：

```text
基线结果已写入 reports/，启动服务: python app/main.py
```

此时 `data/` 已重新生成，`reports/` 下的报告已更新。**该脚本只做数据生成和基线实验，不会启动 Web 服务**；Web 需要按第 7 节单独启动。

Windows 上没有 `bash` 时，可以使用 Git Bash 或 WSL 执行脚本，也可以直接依次执行脚本中的两条 Python 命令：

```powershell
python scripts/gen_data.py
python ml/train.py --all
```

## 7. Web 服务

```bash
python app/main.py
```

服务启动时加载 `data/` 数据、构建交互矩阵并预热 ItemKNN 推荐模型。启动后访问：

```text
http://127.0.0.1:8000
```

页面有四个功能入口：

1. **身份**：输入合法用户编号（如默认值 `u0001`），点击“进入社群”。
2. **发布内容**：提交文本后先调用审核模块；标签为 `normal` 时标记为已发布，否则会被拦截。
3. **推荐流**：为当前用户返回 Top-K 内容，并展示分数与推荐理由；`k` 可选 5、10、20。
4. **审核记录**：查看最近审核的文本、标签、置信度和证据片段。记录保存在本次服务进程内，重启服务后会清空。

服务默认监听 `127.0.0.1:8000`，使用 `Ctrl+C` 停止。默认大模型后端为 `mock`，所以无需额外配置即可运行。

## 8. 大模型后端

大模型封装在 `ml/llm_client.py` 中，统一使用 OpenAI 兼容协议。业务代码不区分具体厂商，只需设置以下环境变量：

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `LLM_BACKEND` | 选择后端：`mock` / `local` / `ollama` / `dashscope` / `deepseek` / `zhipu` | `mock` |
| `LLM_BASE_URL` | OpenAI 兼容接口地址 | 按后端使用下表中的默认地址 |
| `LLM_MODEL` | 模型名 | 按后端使用下表中的默认模型 |
| `LLM_API_KEY` | API Key；云端后端需要 | `EMPTY` |

六种后端及默认值：

| 后端 | 说明 | 默认模型 | 默认接口地址 | API Key |
|---|---|---|---|---|
| `mock` | 离线规则替身，**默认后端**；不发起真实模型请求 | `rule-mock` | 不请求 | 不需要 |
| `local` | 本地 vLLM 部署的 OpenAI 兼容服务 | `Qwen2.5-7B-Instruct` | `http://127.0.0.1:8000/v1` | 一般不需要 |
| `ollama` | 本地 Ollama 服务 | `qwen2.5:7b` | `http://127.0.0.1:11434/v1` | 一般不需要 |
| `dashscope` | 阿里云百炼，OpenAI 兼容模式 | `qwen2.5-7b-instruct` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 需要 |
| `deepseek` | DeepSeek 官方接口 | `deepseek-chat` | `https://api.deepseek.com/v1` | 需要 |
| `zhipu` | 智谱开放平台 | `glm-4-9b-chat` | `https://open.bigmodel.cn/api/paas/v4` | 需要 |

切换后端的示例（以 DeepSeek 为例）。

Linux / macOS：

```bash
export LLM_BACKEND=deepseek
export LLM_MODEL=deepseek-chat
export LLM_API_KEY=sk-你的密钥
python app/main.py
```

Windows PowerShell：

```powershell
$env:LLM_BACKEND="deepseek"
$env:LLM_MODEL="deepseek-chat"
$env:LLM_API_KEY="sk-你的密钥"
python app/main.py
```

说明：

- 当前实现只从进程环境变量读取配置，不读取 `.env` 文件；修改环境变量后要重启 `python app/main.py`。
- 云端后端的 `LLM_BASE_URL` 和 `LLM_MODEL` 可以省略，会自动使用上表中的默认值；需要覆盖时再设置。
- `local` 的默认地址使用 8000 端口，与 Web 服务默认端口相同。若在同一台机器上同时运行 vLLM 和 Web，请为 vLLM 换一个端口，并用 `LLM_BASE_URL` 指向实际地址。
- 真实后端请求失败时，当前代码会捕获网络错误并降级到 `mock` 规则，保证课堂演示不中断。

## 9. 目录与产物

```text
.
├── README.md                    项目入口文档（本文件）
├── requirements.txt             Python 依赖
├── app/
│   ├── main.py                  FastAPI 后端：登录、发布审核、推荐、审核记录
│   └── static/
│       └── index.html           单页前端
├── data/
│   ├── users.csv                用户属性
│   ├── items.csv                内容属性
│   ├── interactions.csv         D1 交互日志
│   ├── texts.csv                D2 审核文本语料
│   ├── social.csv               D3 社交关系
│   └── context.csv              D4 情境特征
├── docs/
│   └── 实验任务书.md            课程实验任务书
├── ml/
│   ├── data.py                  数据加载、交互矩阵构建与训练/测试切分
│   ├── supervised.py            四类有监督模型
│   ├── cluster.py               K-Means 与轮廓系数
│   ├── recommend.py             Popularity、ItemKNN、MF、SocialMF 与推荐指标
│   ├── llm_client.py            大模型统一调用层
│   └── train.py                 基线实验入口
├── reports/                     基线实验结果（JSON + Markdown）
└── scripts/
    ├── gen_data.py              合成 D1—D4
    └── run_all.sh               一键生成数据并跑全部基线实验
```

各目录职责：

- `app/`：Web 后端与前端页面；`app/static/` 是前端源码所在目录。
- `data/`：脚本生成的 CSV 数据，随仓库提供的是基线数据快照。
- `docs/`：课程任务书等文档。
- `ml/`：机器学习、聚类、推荐和大模型调用的核心源码。
- `reports/`：脚本输出的实验产物；JSON 用于程序读取，Markdown 用于人工查看和报告引用。
- `scripts/`：数据生成与一键复现脚本。

## 10. 注意事项

- 报告中的每个数字都应有对应脚本、随机种子和 `reports/` 输出；不要手工编造或修改实验数字。
- 数据固定使用 `scripts/gen_data.py` 合成，不能替换成公开数据集。修改随机种子会影响 D1—D4，报告需同步说明。
- 代码中存在与注释不一致的实现，这是课程任务的一部分；本仓库的基线只描述当前行为，不表示这些实现已经修正。
- 不要把本地 API Key、`.env`、个人路径或内网地址写进仓库；接入真实模型时使用环境变量。
- 复现命令会重新生成 `data/` 和 `reports/` 下的文件。提交前先用 `git diff` 检查这些差异，只保留有意的改动，不要把重新运行产生的无关差异一起提交。
- 首次启动 Web 会进行推荐模型预热，可能需要等待几秒；页面顶部状态栏会显示数据规模和当前模型。
