# 安全与隐私 · Security

## 私下报告

发现凭据泄露、越权读取、敏感数据外传或其他安全问题时，请通过 [GitHub 私密漏洞报告](https://github.com/chenyl-cloud/ForceTrace/security/advisories/new) 联系维护者。若入口暂不可用，请等私密渠道恢复。不要在公开 Issue、PR、评论或截图中披露漏洞细节和秘密。

提供受影响的版本、操作系统、影响范围和仅含合成数据的最小复现步骤即可。不要附上 `.env`、接口配置、真实密钥、完整日志、数据库、未脱敏波形或账户信息。若凭据已经暴露，应先在服务商处撤销或轮换，再检查使用记录和可能留存副本。

## 本地运行

- 建议从[最新正式版](https://github.com/chenyl-cloud/ForceTrace/releases/latest)获取源码，下载命名压缩包及同版 `SHA256SUMS`，先校验再解压。校验和用于比对下载内容，不能替代对发布者和代码的审查。
- 默认离线。工作台仅供本机访问，请保留回环监听。自行导入的 CSV 只走本地规则。不要把已配置凭据的应用部署成公共服务。
- 如主动启用在线模式，请使用自己的凭据。只在可信版本的本地、已忽略的配置副本中填写。使用最小权限和预算限制。不要将密钥写进模板、代码、命令行参数、提交记录或 CI。不要在不可信分支上加载真实配置。
- 只使用由可信源码及开发数据在本机训练的模型。不要加载别人发来的模型文件。自检、重训和归档复核均无需线上凭据或受限材料。
- 研究结果用于事后复盘。软件不能控制设备，也不能据此批准复机。

## Reporting in English

Report suspected vulnerabilities through [GitHub private reporting](https://github.com/chenyl-cloud/ForceTrace/security/advisories/new). Include the release tag, impact and minimal steps using synthetic data. Keep credentials, private endpoints, raw logs and personal data out of reports. Revoke exposed keys at the provider first. Never post sensitive details in public issues or pull requests.

Use the latest stable release on loopback only. Run verification without credentials. Keep optional online settings in an ignored local copy and never use them with untrusted code. Rebuild models from trusted sources before loading them.
