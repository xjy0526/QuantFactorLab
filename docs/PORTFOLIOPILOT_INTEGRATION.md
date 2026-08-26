# QuantFactorLab 与 PortfolioPilot 集成契约

**状态：QuantFactorLab 侧 v1 接口已实现；尚未修改或接入 PortfolioPilot 仓库。**

本文是后续跨仓库开发的稳定边界。QuantFactorLab 提供确定性量化计算和证据；
PortfolioPilot 负责组合业务、检索、解释、报告和人工审核。除结构化证据校验外，
QuantFactorLab 不实现 LLM 逻辑。

## 1. 职责边界

| QuantFactorLab | PortfolioPilot |
|---|---|
| 行情字段校验与数据质量报告 | 用户持仓导入、账户和组合业务流程 |
| 因子计算、预处理和因子暴露 | 研报检索与 RAG |
| 单因子评价和多因子评分 | LLM 解释与叙事组织 |
| legacy / realistic 回测 | 研究报告生成与版本管理 |
| 风险、回撤、换手和成本指标 | 人工审核、审批和产品交互 |
| `run_id`、artifact、审计和 `QuantEvidence` | 保存 QuantEvidence 引用和最终发布记录 |

**强制约束**：LLM 不得自行计算 RankIC、年化收益、信息比率、最大回撤、换手率、
成本后收益或因子暴露。它只能调用 QuantFactorLab，并引用返回的 `QuantEvidence`。

## 2. 架构

```mermaid
flowchart LR
    U[PortfolioPilot 用户持仓与任务] --> PP[PortfolioPilot 业务编排]
    PP --> SDK[QuantFactorLab Python SDK]
    PP --> API[QuantFactorLab FastAPI v1]
    SDK --> CORE[Factor Registry 数据契约 回测引擎]
    API --> SDK
    CORE --> ART[(artifacts/run_id)]
    ART --> SDK
    SDK --> QE[QuantEvidence]
    QE --> VAL[确定性数字一致性校验]
    VAL -->|通过| LLM[PortfolioPilot RAG与LLM解释]
    VAL -->|拒绝| REVIEW[补充证据或人工复核]
    LLM --> HUMAN[人工审核与发布]
```

API 不复制因子或回测代码。所有路由调用 `quantfactorlab.sdk.QuantFactorLabSDK`，SDK 再
调用现有 `FactorRegistry`、因子预处理和 realistic 回测引擎。

## 3. Python SDK

入口位于 `src/quantfactorlab/sdk/`：

```python
from quantfactorlab.sdk import (
    analyze_portfolio_exposure,
    evaluate_factor,
    get_factor_catalog,
    get_run_evidence,
    run_backtest,
    score_universe,
)
```

| 函数 | 行为 | v1 数据边界 |
|---|---|---|
| `get_factor_catalog(...)` | 查询公式、依赖、方向和 run 可用性 | Demo/Real 聚合元数据 |
| `evaluate_factor(...)` | 读取训练验证阶段单因子评价 | Demo/Real 聚合 artifact |
| `get_run_evidence(...)` | 返回可追溯聚合证据 | Demo/Real；不返回原始行情 |
| `score_universe(...)` | 方向统一因子的证券级评分 | 仅合成 Demo，同步 |
| `analyze_portfolio_exposure(...)` | 按用户权重聚合因子暴露 | 仅合成 Demo，同步 |
| `run_backtest(...)` | 调用现有 realistic 20 组回测 | 仅合成 Demo，同步 |

所有函数返回统一 `SDKResult`，至少包含：`run_id`、数据区间、股票池、因子、数值结果、
指标定义、脱敏配置、逻辑证据 URI、审计状态、warning、`is_real_data` 和 `demo_only`。

## 4. FastAPI 服务

安装并启动：

```bash
python -m pip install -e ".[service]"
uvicorn service.main:app --host 127.0.0.1 --port 8000
```

OpenAPI：`http://127.0.0.1:8000/docs`

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 健康状态与同步执行边界 |
| GET | `/api/v1/factors` | 因子目录和 run 可用性 |
| POST | `/api/v1/factors/evaluate` | 单因子评价 |
| POST | `/api/v1/universe/score` | Demo 股票池评分 |
| POST | `/api/v1/portfolio/exposure` | Demo 持仓因子暴露 |
| POST | `/api/v1/backtests` | Demo realistic 回测 |
| GET | `/api/v1/runs/{run_id}` | run 元数据与证据索引 |
| GET | `/api/v1/runs/{run_id}/evidence` | 完整 QuantEvidence |
| POST | `/api/v1/evidence/validate` | 报告数字一致性校验 |

v1 没有后台任务队列。证券级评分、暴露和回测明确为同步 Demo 调用；生产长任务必须在
PortfolioPilot 侧或独立执行层增加队列后，再设计 `job_id`，不能返回虚假的异步状态。

## 5. API 调用流程

```mermaid
sequenceDiagram
    participant P as PortfolioPilot
    participant A as QuantFactorLab API
    participant S as QuantFactorLab SDK
    participant C as Deterministic Core
    participant R as Artifact Store
    P->>A: 请求 factor / score / exposure / backtest
    A->>S: Pydantic校验后的结构化参数
    S->>C: 调用Registry或现有回测引擎
    C->>R: 写入聚合结果和manifest
    R-->>S: run_id与逻辑artifact URI
    S-->>A: SDKResult与QuantEvidence
    A-->>P: JSON响应
    P->>A: 提交报告中的结构化claims
    A->>S: 校验数值 单位 日期 成本 基准 run_id
    S-->>P: 通过或422拒绝
```

## 6. QuantEvidence

```json
{
  "metric_name": "data.record_count",
  "metric_value": 28363,
  "unit": "count",
  "definition": "标准化面板中的 date/code 记录数量。",
  "data_start": "2017-01-02",
  "data_end": "2018-05-18",
  "universe": "daily_tradable_universe",
  "benchmark": "not_applicable",
  "cost_assumption": "not_applicable",
  "source_run_id": "demo-showcase",
  "source_artifact": "artifact://demo-showcase/data_fingerprint.json",
  "audit_passed": false,
  "caveats": ["Demo counts describe synthetic data when demo_only=true."]
}
```

该示例来自公开合成 Demo，只展示证据格式，不是市场表现。`source_artifact` 是逻辑 URI，
不会暴露服务器真实路径。

## 7. 示例请求与响应

查询因子：

```bash
curl "http://127.0.0.1:8000/api/v1/factors?run_id=demo-showcase&names=mom_5"
```

评分：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/universe/score" \
  -H "Content-Type: application/json" \
  -d '{
    "run_id": "demo-showcase",
    "factors": ["mom_5", "neg_vol_20"],
    "as_of_date": "2018-05-18",
    "max_results": 20
  }'
```

持仓暴露：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/portfolio/exposure" \
  -H "Content-Type: application/json" \
  -d '{
    "run_id": "demo-showcase",
    "factors": ["mom_5"],
    "as_of_date": "2018-05-18",
    "holdings": [
      {"code": "600001.SH", "weight": 0.6},
      {"code": "600002.SH", "weight": 0.4}
    ]
  }'
```

响应外壳示例：

```json
{
  "operation": "score_universe",
  "run_id": "sdk-score-universe-<timestamp>",
  "data_start": "2018-05-18",
  "data_end": "2018-05-18",
  "universe": "daily_tradable_universe",
  "factors": ["mom_5", "neg_vol_20"],
  "results": {"sample_count": 78, "scores": []},
  "metric_definitions": {"score": "所选方向统一因子的等权均值。"},
  "config": {"source_run_id": "demo-showcase"},
  "evidence_files": ["artifact://sdk-score-universe-<timestamp>/result.json"],
  "audit_status": {"status": "completed", "passed": false},
  "warnings": ["当前结果来自完全合成 Demo。"],
  "is_real_data": false,
  "demo_only": true,
  "evidence": []
}
```

`scores` 在实际响应中包含虚拟代码、综合 score 和所选因子暴露；示例省略数值以避免把
Demo 排名误读为真实市场发现。

## 8. 数字一致性协议

PortfolioPilot 在生成确定性结论前，必须把报告数字转换为结构化 claim，并调用
`POST /api/v1/evidence/validate`。校验项包括：

1. `metric_name` 在指定 `run_id` 中唯一存在。
2. 数值与 QuantEvidence 一致。
3. decimal 与 percent 的换算正确。
4. 数据起止日期一致。
5. 股票池、基准和成本口径一致。
6. `source_run_id` 一致。
7. 默认要求 `audit_passed=true`。

证据缺失、审计未通过或任一字段不一致时返回 422。PortfolioPilot 应改写为“不足以形成
确定性结论”，或进入人工审核，不能要求 LLM 自行估算、换算或补齐。

## 9. 错误与 Fallback

| HTTP | 错误 | 处理 |
|---:|---|---|
| 404 | `factor_not_found` | 使用 `/factors` 查询注册名称，不做近似匹配 |
| 404 | `run_not_found` | 检查 run_id，不接受文件路径代替 |
| 422 | `missing_evidence` | 补充字段或选择已有结果，不静默填充 |
| 422 | `evidence_validation_failed` | 禁止发布该数字，展示 mismatch |
| 422 | `invalid_request` | 修正日期、权重或成本参数 |
| 409 | `unsupported_operation` | 当前同步服务不允许该数据模式或操作 |

因子依赖缺失不会自动换成另一个因子；LightGBM 的 sklearn Fallback 仍由模型训练核心负责，
并写入模型元数据。API 自身不触发下载，也不调用 Tushare。

## 10. 数据安全

- API 不提供原始行情下载接口，也不返回 OHLCV。
- 所有文件引用使用 `artifact://<run_id>/<name>`，不返回绝对路径。
- Token、凭据和私有数据目录由现有 sanitizer 排除。
- FastAPI v1 尚未实现认证，因此服务依赖默认 `allow_real_artifacts=False`，所有 Real run
  API 请求被拒绝；受信本地 Python SDK 可读取已授权的聚合 Real evidence。
- 动态证券级操作只允许完全合成 Demo。
- `run_id` 只允许安全字符，不能用相对路径访问任意文件。
- API 不返回原始因子面板；Demo 评分只返回请求日、请求股票池和所选因子结果。

## 11. Trace 与 run_id

- 只读评价使用来源 run_id，例如 `demo-showcase`。
- 动态评分、暴露和回测创建新的 `sdk-<operation>-<timestamp>` 子 run。
- 子 manifest 保存 `source_run_id`、Demo/Real、数据指纹、参数、warnings 和输出索引。
- 回测 evidence 指向 `tables/summary_metrics.csv`；组合暴露 evidence 指向 `result.json`。
- PortfolioPilot 必须在最终报告记录 `source_run_id` 和 `source_artifact`，不能只保存数值。
- 不同数据指纹、区间、股票池、基准或成本的 run 不得无说明横向比较。

## 12. PortfolioPilot 使用 QuantEvidence 的规则

1. RAG 可以补充经济解释，但不能替代量化证据。
2. LLM 只引用校验通过的结构化 claim。
3. `audit_passed=false` 时默认不能生成“已证明”“显著优于”等确定性表述。
4. 因子重要性只表示预测关联，不解释为因果关系。
5. Top-Bottom 必须说明 A 股做空和交易成本限制。
6. Demo 必须在标题、摘要和结论中明确标识，不能与 Real 混排。
7. 证据不足时输出限制或待验证项，不编造缺失数字。

## 13. 后续真正接入 PortfolioPilot

需要在 PortfolioPilot 仓库获得明确授权后完成：

1. 建立 QuantFactorLab API client，保存 base URL、超时和版本，不保存量化逻辑。
2. 将用户持仓代码映射到 QuantFactorLab 标准 `code`，重复持仓在调用前显式聚合。
3. 为长回测增加真实任务队列、幂等键和状态存储，再扩展 `job_id` 协议。
4. 增加服务间认证、run 级授权、TLS、速率限制和审计日志后，才允许 Real evidence API。
5. 报告生成器输出结构化 claims，并在发布前调用 evidence validation。
6. 在报告数据库中保存 `run_id`、artifact URI、口径和人工审核状态。
7. UI 明确显示 Demo/Real、审计状态、成本、基准和数据区间。
8. 增加跨仓库契约测试和 OpenAPI 客户端版本兼容测试。

当前阶段没有修改 PortfolioPilot 仓库，也没有实现认证、任务队列或 LLM 报告生成。
