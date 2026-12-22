# 开发数据及重建

来源为 L. Lopes 与 L. Camarinha-Matos 的 [Robot Execution Failures](https://doi.org/10.24432/C5M89N)，UCI Machine Learning Repository，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。参见 [数据说明](https://archive.ics.uci.edu/dataset/138/robot+execution+failures) 和 [原始压缩包](https://archive.ics.uci.edu/static/public/138/robot+execution+failures.zip)。

只使用持件运动 LP5。每条记录是检测后 315 ms 内 15 个等间隔采样点，顺序为 Fx、Fy、Fz、Tx、Ty、Tz。以原始读数展示，不补单位或推算采样端点。

## 数据处理与重建

**v0.5 状态**　一次性重建已验证混合原文的哈希、清理结果和开发子集的逐字节一致性。独立的 33 条记录已按[冻结协议](../experiments/v05/PLAN.md)使用一次。复核只读封存的实验输出。下文关于仅使用合成块的说明适用于 v0.3 开发阶段。

1. 以原始文本中从 1 开始的块序号标识样本。在 164 条中，72 和 92 同波形同标签，保留 72。45 和 46 同波形异标签，两条均排除。
2. 161 条中固定随机种子 42 分层保留 33 条，仓库只随附其余 128 条的开发子集。使用原定开发顺序和五折分配。按 15 × 6 个小端有符号 int32 的行序字节核对波形。
3. `development.jsonl` 每行含来源序号、验证折、训练用类别、按采样点排列的 90 个读数。仅供本地开发和训练。开发演示只在折 1 之外的 102 条上训练，折 1 的 6 个示例改用事件代号。示例是为检查边界特意选的，不能推算泛化性能。
4. 运行 `uv run --locked python -m forcetrace.prepare` 重训并重建去标签库。应用不导入训练入口，不读取原始标签、行号或评测答案。项目是同一电脑上分进程、分文件隔离，未宣称操作系统级访问隔离。正式推断部署时只提供运行工件。

## 校验与导出

| 文件 | SHA-256 |
|---|---|
| UCI 原始压缩包 | `cdfbe0b260f4a21c5249fe0da4b1baf4041959663a9182253885ee1f41a4568e` |
| 其中的 lp5.data | `0f327415504dccec9509a84f6fa7aea9ebc28e5fa85f2f00933c90565d51108d` |
| 本目录 development.jsonl | `60b84fdf1fbd9936fefb6821246adc73bfd72e84d7351df4bedd20fa0a73d04c` |

**v0.3 封存期间只用现成开发子集。** 运行 `uv run --locked python -m forcetrace.research` 会核验文件散列、开发编号、类别数量、前五点与全窗唯一性，以种子 42 逐条重建并核对五折。实验入口没有全量输入选项。每折的训练、验证和校准分配见[分折清单](../experiments/v03/results/splits.json)。

[隔离重建程序](../scripts/reconstruct_lp5.py)支持在将来获准处理混合源文件的独立环境中，从单独的 LP5 原文恢复开发集。按块解析、整波形分组，排除冲突组，合并同标签重复，按种子 42 分层留出 20%，保留开发顺序并重建五折。校验原文、重复组及开发集散列后只允许写入新文件。模块入口为 `python -m scripts.reconstruct_lp5`，要求显式提供隔离参数。本阶段只用合成块验证解析、清洗和划分，未打开混合原文或全量划分表。[旧导出脚本](../scripts/export_development.py)只供历史溯源。请保留本说明与数据署名。
