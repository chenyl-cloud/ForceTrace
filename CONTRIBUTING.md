# 贡献指南 · Contributing

感谢帮助复核力迹。普通问题可到 [Issues](https://github.com/chenyl-cloud/ForceTrace/issues) 提交。安全问题请使用[私密报告渠道](SECURITY.md)。

## 复现问题

1. 说明版本、系统与 Python 版本。优先使用[合成 CSV](examples/workbench/synthetic.csv)或公开开发样例，写出最短复现步骤。
2. 分别说明预期和实际结果。只摘录脱敏后的最小必要信息，省略配置、完整日志、个人信息、私有评测材料与真实传感器数据。
3. 提交改动前，新建分支并检查 `git status --short` 和 `git diff --cached`。只暂存与本次问题相关的文件。不要提交 API 设置、凭据、模型文件、数据库或本机生成目录。

## 验证改动

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在干净的检出目录运行下列命令。首次安装可能需要联网。缓存依赖后可加 `UV_OFFLINE=1` 复核。无需配置云端模型。

```sh
sh scripts/verify_release.sh
```

提交 PR 时请列出变更目的、运行的检查、结果及未验证范围。涉及模型和交互时，说明输入窗口、数据来源、指标分母及与历史实验的可比性。请保留历史失败和冻结文件，另设新实验编号记录新结果。已使用的 33 条独立记录不能再次充当新盲测。请遵循[开发协议](docs/PROTOCOL.md)及 [AI 辅助规范](AI_POLICY.md)。

## 权利与数据

仅提交有权按[本项目许可](LICENSE)提供的改动，注明第三方来源。随附数据适用单独的 [CC BY 4.0 条款](data/README.md)。请参阅 [NOTICE](NOTICE)。

## In English

Use a public development example or the synthetic CSV. Describe the version, expected behavior, actual behavior and checks run. Use a clean checkout for the verification command above. Exclude credentials, provider configuration and restricted records. Keep historical results intact and disclose material AI assistance. Please use the [private reporting channel](SECURITY.md) for security concerns.
