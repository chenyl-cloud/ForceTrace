# 力迹 ForceTrace

[English](README.en.md) · [发行说明](CHANGELOG.md) · [实验结果](experiments/v05/README.md) · [数据与许可](data/README.md) · [引用](CITATION.cff)

力迹帮助研究者复盘机器人持件运动时已经发生的告警。用户用中文指定事件，系统读取授权范围内的力和力矩信号，调用本地随机森林，展示波形、分类依据、证据编号和需要复核的地方。它只处理检测后的离线记录，不接入机械臂控制器，也不能预测故障或决定是否复机。

![力迹对比两条开发记录的观测、判断与复核建议](experiments/v04/comparison.png)

### 三个研究问题

| 问题 | 独立实验观察 | 使用建议 |
|---|---|---|
| 15 个采样点能否区分五类告警？ | 首选命中 26/33，Macro-F1 为 0.769。7 次错误中有 6 次混淆工件与工具端碰撞。 | 优先查看全窗。证据有分歧时，保留候选或转人工复核。 |
| 先看 5 点再按需补看如何？ | 观测点从 495 减至 285，命中 24/33，Macro-F1 为 0.634。一次工具端碰撞被判为正常。 | 仅作受限观测实验。读取点数减少并不保证响应更快。 |
| 大模型能改善调度吗？ | 同一批 24 题各重复 3 遍。本地规则自动评分通过 72/72，DeepSeek 通过 71/72。 | 默认使用规则。两端共用分类器、权限与核验器，本批任务未观察到在线模型的通过率优势。 |

**证据边界**　33 条独立记录只评测过一次。重复问答不增加独立样本数。页面中的“已核验”表示通过程序检查，分类和文字解释仍可能有错。按发行范围调整，已抽出的 12 份回答未做人工语义评审，相关指标未评估。Windows 未实测。详见[协议与局限](experiments/v05/README.md)。

## 1　运行离线演示

本仓库为私有项目，需具备读取权限。从 [v1.0.0](https://github.com/chenyl-cloud/ForceTrace/releases/tag/v1.0.0) 下载并解压源码，或使用以下命令克隆。准备好 [Git](https://git-scm.com/downloads) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。已解压时直接在含 `pyproject.toml` 的目录从 `uv sync` 开始。

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/chenyl-cloud/ForceTrace.git
cd ForceTrace
uv sync --locked
uv run --locked python -m forcetrace.prepare
uv run --locked streamlit run app.py
```

首次安装可能需要联网下载 Python 3.13.12 和锁定的依赖。演示在本机运行，默认无需密钥、独立显卡或大模型权重。打开 [127.0.0.1:8501](http://127.0.0.1:8501)，选择示例并点击「开始复盘」。若要停止服务，在终端按 Ctrl+C。

**版本与样本**　v1.0.0 是研究发行标签。应用保留 v0.4.0，在第 1 折之外的 102 条开发记录上训练，6 个演示事件均来自未参与该模型训练的第 1 折。v0.5 独立实验用全部 128 条开发记录重训。两个版本使用不同的训练数据，不能将页面上的演示结果当作独立评测结果。

## 2　试用开发事件

1. 输入“快速初筛 E7K2”。先取 5 点，再追加 10 点。全窗首选底部碰撞，得分 0.69375。换为 E2M6 后停在前 5 点。
2. 输入“先给 E6R5 前五点做初筛，等我确认”。收到结果后输入“补全刚才那条”。两扇窗口各自保留证据编号。
3. 输入“对比 E4N8 与 E5T4 的完整记录”。前者只报碰撞倾向，后者需人工复核。继续问“刚才那条呢”应先得到澄清请求。

侧栏的 **v0.3 本地模型验证** 可单独演示补看规则。切换调度方式、模型验证或历史回放会清空当前会话。复盘页面中的后端毫秒数不含浏览器渲染。

另外两项为历史回放，保留 v0.2 及以前的模型输出。

| 侧栏入口 | 可以核查的事实 |
|---|---|
| 完整复盘 · 15 点 | E7K2 的两幅图各显示 15 点。读取和分类各有证据号。开发模型倾向底部碰撞，首选得分 0.65625。 |
| 仅查完整性 · 5 点 | 同一事件只读取 5 点，Fz 最小值为 −222。没有分类调用、类别或分数。 |

回放使用 [本地 Qwen 的历史回答](docs/ACCEPTANCE.md)，通过本机开发工件复核对应窗口及已有预测。不会调用在线接口、写入新成绩或继承真实会话。用 Ctrl+C 停止页面。

## 3　真实模型联调

仅由有调用权限的人员进行。首选 [DeepSeek 的 Chat Completions 接口](https://api-docs.deepseek.com/zh-cn/)。从 [.env.example](.env.example) **仅在本机没有 .env 时**复制一份到仓库根目录，命名为 `.env`。只在本机填写 `DEEPSEEK_API_KEY`，保持官方地址和 `deepseek-flash`。接口使用原生工具调用，关闭思考模式。不要把密钥放入仓库、聊天、截图或命令行参数。

```text
uv run --locked --env-file .env python -m forcetrace.smoke --case pages
uv run --locked --env-file .env python -m forcetrace.smoke --case all --repeat 2
uv run --locked --env-file .env streamlit run app.py
```

**前两条会发起计费请求。** 第一条通过 Streamlit AppTest 提交四个资料问题、一次完整性检查和一次全窗复盘。第二条在智能体入口执行两轮 D1 至 D6。只想试一个任务时，可把第一条的 `--case pages` 换成 `--case D3 --page`。第三条启动交互页面，输入“请用全部记录复盘 E7K2”或“只看 E7K2 前五点是否齐全，不用判断类别。”即可查看提议、执行、核验结果和脱敏轨迹。模型接收处理后的提问、授权范围、工具协议和证据摘要。只输入获准的开发内容。配置变化后重启页面并开始新会话。

第三条命令加载配置后仍默认使用本地规则。**选择侧栏「在线模型」后提交才会请求 DeepSeek**，检查在线标识和模型名。页面与联调记录留在 `runs/development/`。超时或核验失败时保留现场，先看 `status`、`provider_calls`、`proposals`、`calls` 和 `drafts`。不要把完整目录上传。后端不会自动切换。可选的本机模型复现步骤和调用记录见 [开发验收](docs/ACCEPTANCE.md)。

## 4　离线复现与核查

在干净的发行目录运行 `sh scripts/verify_release.sh`。它按锁文件安装依赖、执行 Ruff 和 pytest、复核历史轨迹与实验归档、核对两套重训模型并准备演示数据。依赖已缓存时可加 `UV_OFFLINE=1`。验证不会调用在线服务，无需独立记录、密钥或私有评分文件。

| 单项命令 | 检查内容 |
|---|---|
| `uv run --locked python -m forcetrace.selfcheck` | 重建早期回放模型并核对 4 条 Qwen 历史轨迹。 |
| `uv run --locked python -m forcetrace.recheck` | 复核 v0.2 的 DeepSeek 脱敏轨迹和窗口。 |
| `uv run --locked python -m forcetrace.research` | 重训固定五折模型，核对 640 份预测、校准、分级、10,000 次随机对照和 240 次通道置换。加 `--verify` 可只核对归档。 |
| `uv run --locked python -m forcetrace.audit` | 复核 v0.4 的开发交互、逐轮评分和计时。 |
| `uv run --locked python -m forcetrace.assessment` | 核对 v0.5 冻结文件、归档、分母和部分汇总，无法从脱敏材料重算全部逐条真值。 |
| `uv run --locked python -m scripts.verify_refit` | 在临时目录只用 128 条开发记录重训，逐字节核对 v0.5 模型与配置摘要。不同平台的序列化字节可能有差异。 |
| `uv run --locked python -m forcetrace.prepare` | 重建本地演示模型、无标签数据库和清单。重新准备前先结束正在使用数据库的会话。 |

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

引用及许可见 [CITATION.cff](CITATION.cff)、[LICENSE](LICENSE) 和[数据署名](data/README.md)。维护问题请附脱敏的开发样例与复现步骤，提交至 [Issues](https://github.com/chenyl-cloud/ForceTrace/issues)。
