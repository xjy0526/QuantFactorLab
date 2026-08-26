# Changelog

本文件记录 QuantFactorLab 相对原课程脚本的可见工程变化。研究公式、固定时间切分与 legacy 口径的变更应在对应方法文档中单独说明，不能仅依赖本日志。

## [Unreleased]

### Added

- 将单文件研究流程拆分为 `src/quantfactorlab/` 包，同时保留 `python code.py` 兼容入口。
- 增加数据契约、字段映射歧义检查、时点合并、数据质量报告和合成 Demo Provider。
- 增加 36 个价量因子的 Factor Registry；Demo 在缺少换手率时实际计算 32 个因子。
- 增加唯一信号滞后策略、alignment audit、因子预处理流水线和防未来信息测试。
- 保留 legacy 20 组分层回测，并增加 realistic 模式、换手、交易成本、可交易约束和回测审计。
- 统一等权、Ridge、LightGBM/HistGradientBoosting 模型接口，增加固定切分、可选 walk-forward 和模型卡。
- 增加 `artifacts/<run_id>/` 证据目录、脱敏 manifest、数据指纹、研究报告和简历证据边界。
- 增加 7 页 Streamlit 研究工作台、Python SDK、9 个 FastAPI v1 业务接口和 QuantEvidence 校验。
- 增加 pytest、coverage、Ruff、mypy、GitHub Actions、Docker、Compose 和 Makefile 开发入口。
- 增加公开发布检查、最终发布清单、面试指南和分角色简历表述。

### Changed

- 项目定位升级为“QuantFactorLab｜A股多因子研究与策略评估平台”，并诚实保留课程拓展来源。
- 默认使用本地日频数据；Tushare、LightGBM 和 Word 报告依赖均保持可选。
- 因子方向只由训练/验证结果确定，测试集固定使用方向统一后的因子。
- 行业和市值中性化残差再次按日截面标准化。
- 主流程只生成 DOCX，避免在无交互环境中等待 Office GUI；PDF 可由独立报告脚本或本机 Office 导出。
- 合成数据生成器写入显式 `synthetic_demo` 标记，自定义 Demo 目录不再被误判为 Real。
- FastAPI Pydantic schema 改为 Python 3.9 可解析的类型注解。

### Security

- 原始行情、Token、`.env`、本地缓存、模型文件和大体积运行结果继续排除在 Git 与 Docker context 之外。
- manifest、SDK 和 API 不返回私有绝对路径、Token 或原始行情记录。
- API 默认拒绝 Real artifact 的证券级计算，只允许合成 Demo 同步分析。

### Verification

- Python 3.9 干净环境：83 项测试通过，总覆盖率 59.15%，核心模块覆盖率 84%。
- Ruff check、Ruff format check 和渐进式 mypy 检查通过。
- Docker 镜像构建、非 root 用户、CLI、Streamlit 健康检查和容器内完整 Demo 运行通过。
- FastAPI `/health` 与 9 个 OpenAPI 业务路径在 Python 3.9 环境通过。
- GitHub Actions 发布分支检查通过，覆盖 Python 3.9/3.11、完整 Demo 与 Docker。

### Known limitations

- 真实数据 run 的复权/收益标签一致性审计仍失败，真实 RankIC、收益、IR 和回撤不得用于公开结论或简历。
- Python 3.9 干净 Demo 的 Ridge 路径会输出 sklearn 矩阵运算 warning；最终分数为有限值，但在定位依赖组合原因前不解释其 Demo 表现。
- 软件许可证尚未由仓库所有者选择；`docs/report.pdf` 与历史 Real 聚合图表仍需人工确认公开许可。
- 基础依赖使用兼容范围，不同 Python/依赖组合的 Demo 模型数值可能不同；Demo 表现本身不构成研究证据。
- PortfolioPilot 跨仓库接入、API 认证、后台任务与生产部署不在当前版本范围内。
