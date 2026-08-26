# Known Issues

本文档记录当前可复现、会影响解释或公开发布的已知限制。它不是路线图，也不把 warning 视为自动通过。

## 1. 真实结果尚不能作为外部业绩证据

最近一次本地 Real run 已完成，但 `return_label_adjustment_consistency` 审计失败：部分 forward label 与数据源收益存在显著差异。在复权口径、源收益定义和重跑结果全部确认前，仓库中的历史真实收益、IR 和回撤不得用于简历或有效性结论。

当前处理：主 README 只展示可追溯的 Demo 工程证据；[`RESUME_EVIDENCE.md`](RESUME_EVIDENCE.md) 保留真实运行后的明确占位符。

## 2. 数据供应商字段语义仍需人工确认

行业和市值合并已使用 backward as-of，能够阻止日期上的未来记录，但程序不能自行证明源字段确实代表公告日、正式生效日或当时可得日。正式研究必须结合数据字典和供应商文档确认。

## 3. 可选交易状态字段可能触发降级

本地数据缺少 `is_st`、`is_suspended`、`list_date`、`limit_up` 或 `limit_down` 时，程序会 warning 并采用公开降级规则。降级可以维持工程流程，但会降低股票池与可成交性判断的准确度。

## 4. 日频 realistic 回测仍是近似

realistic 模式支持停牌、涨跌停、调仓频率、持仓延续、换手和成本，但仍假设日频价格可成交。盘口排队、市场冲击、融券券源、组合容量和订单部分成交尚未建模。

## 5. Top-Bottom 不是可直接执行的 A 股策略

Top-Bottom 用于评价横截面排序能力。A 股个股做空受融券标的、券源和成本约束，因此该指标不能直接表述为可实现实盘收益。

## 6. Streamlit 新版 API 提示

在 Streamlit 1.62 下，当前界面仍会对 `use_container_width` 和 `use_column_width` 输出弃用提示。页面可以正常启动和渲染，但应在相关 API 正式移除前迁移到新版 `width` 参数。

## 7. PDF 生成依赖外部软件

DOCX 可由 `python-docx` 生成；PDF 转换依赖本机可用的 Pages、LibreOffice 或其他转换器。CI 只保证研究流程、DOCX 入口和 Streamlit，不承诺所有平台都能自动生成 PDF。

## 8. PortfolioPilot 跨仓库接入尚未完成

QuantFactorLab 侧 Python SDK、FastAPI v1、QuantEvidence 和数字一致性校验已经实现，但尚未修改 PortfolioPilot 仓库。服务当前没有认证和后台任务队列，因此 API 默认拒绝 Real run，证券级评分、暴露和回测仅同步支持合成 Demo。详见 [`PORTFOLIOPILOT_INTEGRATION.md`](PORTFOLIOPILOT_INTEGRATION.md)。

## 9. 基础依赖采用兼容范围而非锁文件

`requirements.txt` 与 `pyproject.toml` 使用最低版本约束。不同 Python 版本可能解析到不同的 pandas、scikit-learn 或 Streamlit 版本，接口测试应保持一致，但 Demo 模型排序和分组有效日数可能发生变化。任何需要引用数值的 run 都必须保留 manifest 中的依赖版本；正式冻结真实研究结果前还应增加经过验证的锁文件。

## 10. Python 3.9 的 Ridge 数值警告需要继续观察

在一次干净 Python 3.9 Demo 运行中，scikit-learn 的 Ridge 预测路径输出了底层矩阵乘法溢出 warning；最终特征和预测仍为有限值，测试与回测完成。Docker 的 Python 3.11 路径未复现该 warning。在确认 BLAS、NumPy 与 scikit-learn 组合原因前，不应把该次 Demo 的模型表现用于结论。
