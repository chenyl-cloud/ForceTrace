# 力迹 ForceTrace

[English](README.en.md) · [发行说明](CHANGELOG.md) · [实验结果](experiments/v05/README.md) · [数据与许可](data/README.md) · [引用](CITATION.cff) · [贡献指南](CONTRIBUTING.md) · [安全反馈](SECURITY.md)

力迹帮助研究者复盘机器人持件运动时已经发生的告警。用户用中文指定事件，系统读取授权范围内的力和力矩信号，调用本地随机森林，展示波形、分类依据、证据编号和需要复核的地方。它只处理检测后的离线记录，不接入机械臂控制器，也不能预测故障或决定是否复机。

**v1.1.2**　[正式工作台](workbench.py) · [运行与验收](docs/WORKBENCH.md) · [六张研究图](experiments/v11/README.md) · [下载发行版](https://github.com/chenyl-cloud/ForceTrace/releases/tag/v1.1.2) · [Apache-2.0](LICENSE)

![使用 128 条记录训练的正式模型复盘一条训练记录](docs/figures/workbench.png)

### 三个研究问题

| 问题 | 独立实验观察 | 使用建议 |
|---|---|---|
| 15 个采样点能否区分五类告警？ | 首选命中 26/33，Macro-F1 为 0.769。7 次错误中有 6 次混淆工件与工具端碰撞。 | 优先查看全窗。证据有分歧时，保留候选或转人工复核。 |
| 先看 5 点再按需补看如何？ | 观测点从 495 减至 285，命中 24/33，Macro-F1 为 0.634。一次工具端碰撞被判为正常。 | 仅作受限观测实验。读取点数减少并不保证响应更快。 |
| 大模型能改善调度吗？ | 同一批 24 题各重复 3 遍。本地规则自动评分通过 72/72，DeepSeek 通过 71/72。 | 默认使用规则。两端共用分类器、权限与核验器，本批任务未观察到在线模型的通过率优势。 |

**证据边界**　33 条独立记录只评测过一次。重复问答不增加独立样本数。页面中的“已核验”表示通过程序检查，分类和文字解释仍可能有错。按发行范围调整，已抽出的 12 份回答未做人工语义评审，相关指标未评估。Windows 未实测。详见[协议与局限](experiments/v05/README.md)。

## 1　启动工作台

从公开发行页下载 [v1.1.2 的源码附件](https://github.com/chenyl-cloud/ForceTrace/releases/tag/v1.1.2)并解压，或用 Git 克隆。两种方式均可匿名使用。安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)。解压用户进入含 `pyproject.toml` 的目录，从 `uv sync` 开始。

```sh
git clone --branch v1.1.2 --depth 1 https://github.com/chenyl-cloud/ForceTrace.git
cd ForceTrace
uv sync --locked
uv run --locked python -m forcetrace.workbench.prepare
uv run --locked streamlit run workbench.py
```

首次安装可能需要下载 Python 3.13.12 和依赖。准备命令从仓库内的开发数据重建两套本地模型与无标签数据库，核对正式模型和配置的摘要。启动后打开 [本机页面](http://127.0.0.1:8501)，点「开始复盘」。默认离线运行，无需密钥。若凭据只写在本机 `.env`，要使用大模型时请按下文第 3 节加 `--env-file .env` 启动。用 Ctrl+C 停止服务。

**如何选数据来源**

| 侧栏选项 | 训练记录 | 可查看的记录 | 用途 |
|---|---:|---|---|
| 正式模型 · 训练内回放 | 128 | 128 条开发记录 | 默认入口。熟悉完整流程，不能据此估算准确率。 |
| 正式模型 · 本地 CSV | 128 | 自己导入的 1 或 2 份六通道文件 | 仅使用本地规则，适合试用[合成文件](examples/workbench/synthetic.csv)。 |
| 折外模型 · 六例演示 | 102 | 开发折 1 的六条记录 | 演示补看、降级与复核。模型选型用过这些折。 |

## 2　亲自检查结果

1. 默认模式下复盘 E7K2，再输入“只看 E7K2 前五点是否齐全，不用判断类别。”前五点 Fz 最低为 −222，第 15 点才降到 −406。只读时不会出现分类得分。
2. 切到「折外模型 · 六例演示」。输入“先给 E6R5 前五点做初筛，等我确认。”再输入“补全刚才那条。”展开执行记录，第二次只新增 10 点。
3. 选择「事件对比」，分别选 E4N8 和 E5T4。前者只报碰撞大类，后者转人工复核。再问“补全刚才那条。”会要求明确对象。
4. 选择「研究结果」，查看模型对照、独立混淆矩阵、覆盖率与错误率、观测成本、任务通过与等待时间。结果来自历史归档和补充开发对照。

![折外模型对比两条记录](docs/figures/comparison.png)

## 3　可选的大模型调度

默认离线复盘和研究复核均无需 API 密钥。若要用 DeepSeek 处理内置记录，请使用自己的账户。先检查本机是否已有 `.env`，仅在文件不存在时将[空白模板](.env.example)复制为 `.env`。只在本机副本中填写 `DEEPSEEK_API_KEY`。其余字段留空可使用程序默认的官方接口及模型，也可在本机指定可用模型。请勿改写模板或提交自己的配置。

```sh
uv run --locked --env-file .env streamlit run workbench.py
```

已用普通命令启动的服务需先按 Ctrl+C 停止，再用上面的命令重启。加载配置后默认仍使用离线规则。**打开「使用大模型调度」并提交才会发起模型请求。** DeepSeek 会收到脱敏问题、权限范围、工具协议和必要证据，可能计费。不得在问题中输入秘密或身份信息。CSV 模式禁用外部调度。回环地址可使用本机兼容服务，详见[工作台说明](docs/WORKBENCH.md)。

查询分级规则时，工作台先核对资料来源、证据编号、门槛方向和评测状态。首稿有误时允许一次仅使用已有证据的修正。规则问答展示本次核验过的资料卡正文。事件复盘仍根据当前窗口的分类和证据作答。[修复与验收说明](docs/WORKBENCH.md)列出了验证边界。

历史交互验证和 Qwen 回放仍使用 `app.py`。它和 `pyproject.toml` 的 v0.4.0 标识属于冻结程序，v0.5 为独立实验编号，v1.1.2 为软件发行与新工作台版本。两条入口的日志、资料卡和页面时延不可混用。

## 4　离线复现与核查

在 macOS 干净发行目录运行 `sh scripts/verify_release.sh`。它按锁文件安装依赖、执行 Ruff 和 pytest、复核历史轨迹与实验归档、核对两套重训模型并准备两代入口、复算补充对照及六张图。依赖已缓存时可加 `UV_OFFLINE=1`。验证不会调用在线服务，无需独立记录、密钥或私有评分文件。

| 单项命令 | 检查内容 |
|---|---|
| `uv run --locked python -m forcetrace.selfcheck` | 重建早期回放模型并核对 4 条 Qwen 历史轨迹。 |
| `uv run --locked python -m forcetrace.recheck` | 复核 v0.2 的 DeepSeek 脱敏轨迹和窗口。 |
| `uv run --locked python -m forcetrace.research` | 重训固定五折模型，核对 640 份预测、校准、分级、10,000 次随机对照和 240 次通道置换。加 `--verify` 可只核对归档。 |
| `uv run --locked python -m forcetrace.audit` | 复核 v0.4 的开发交互、逐轮评分和计时。 |
| `uv run --locked python -m forcetrace.assessment` | 核对 v0.5 冻结文件、归档、分母和部分汇总，无法从脱敏材料重算全部逐条真值。 |
| `uv run --locked python -m scripts.verify_refit` | 在临时目录只用 128 条开发记录重训，逐字节核对 v0.5 模型与配置摘要。不同平台的序列化字节可能有差异。 |
| `uv run --locked python -m forcetrace.prepare` | 重建本地演示模型、无标签数据库和清单。重新准备前先结束正在使用数据库的会话。 |
| `uv run --locked python -m forcetrace.workbench.prepare` | 为新入口单独构建 128 条和 102 条模型，保持历史应用独立。 |
| `uv run --locked python -m scripts.baselines` | 在固定开发折上复算 12 组对照。 |
| `uv run --locked python -m scripts.figures` | 从开发集结果与可分发评测摘要检查六张图。 |

## 5　研究资料索引

当前使用 [UCI LP5 开发子集](data/README.md) 和固定开发折。v0.3 的 [运行配置](forcetrace/selected.json) 与[实验选型](experiments/v03/results/selection.json)一致，两个阈值分别为 0.23125 与 0.45。33 条独立记录已使用，正式评测答案和个人信息不随仓库分发。开发成功案例不能用于估算正式成绩。告警记录从检测后开始，结论无法确定物理原因，也不能作为设备复机依据。

| 想检查的内容 | 入口 |
|---|---|
| 独立实验 | [冻结协议](experiments/v05/PLAN.md)　[结果与限制](experiments/v05/README.md)　[逐轮结果](experiments/v05/turns.csv)　[复核入口](forcetrace/assessment/results.py) |
| 调度与核验 | [规则调度器](forcetrace/rules.py)　[在线交互约定](forcetrace/interaction.txt)　[开发推断](forcetrace/trial.py)　[离线评分](forcetrace/scoring.py)　[逐轮明细](experiments/v04/turns.csv) |
| 选型与复现 | [实验约定](experiments/v03/PLAN.md)　[实验代码](forcetrace/research/)　[结果汇总](experiments/v03/results/summary.json)　[版本绑定](forcetrace/profiles.py) |
| 抽样、训练与复现 | [数据说明](data/README.md)　[离线训练](forcetrace/prepare.py)　[存储和特征](forcetrace/storage.py) |
| 窗口、分类和决策规则 | [开发协议](docs/PROTOCOL.md)　[分级逻辑](forcetrace/policy.py)　[资料卡](forcetrace/cards.json) |
| 三项工具及结构 | [工具参数](contracts/tools.json)　[工具返回](contracts/tool_result.schema.json)　[最终回答](contracts/answer.schema.json)　[合成样例](contracts/examples.json) |
| 大模型实际工作方式 | [系统提示](forcetrace/system.txt)　[模型适配](forcetrace/backend.py)　[多步调用](forcetrace/agent.py)　[按轮授权](forcetrace/scope.py)　[执行器](forcetrace/session.py)　[核验器](forcetrace/verifier.py) |
| 验证与记录 | [开发验收](docs/ACCEPTANCE.md)　[自动化测试](tests/)　[AI 辅助规范](AI_POLICY.md)　[编程助手说明](AGENTS.md) |

## 6　许可、引用和反馈

从 v1.1.2 起，本项目的原创代码与文档采用 [Apache-2.0](LICENSE)。UCI 原数据和随附的开发子集按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 分享。数据来源、去重和划分见[数据说明](data/README.md)与 [NOTICE](NOTICE)。请分别引用[软件发行版](CITATION.cff)和[原始数据集](https://doi.org/10.24432/C5M89N)。历史标签保留各自的许可文件。

普通问题可按[贡献指南](CONTRIBUTING.md)使用合成样例提交 [Issue](https://github.com/chenyl-cloud/ForceTrace/issues)。涉及凭据、隐私或安全漏洞时，请按[安全说明](SECURITY.md)私下报告。
