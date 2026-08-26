# QuantFactorLab

## A股多因子研究与策略评估平台

QuantFactorLab 是一个基于量化投资课程研究进一步扩展的 A 股多因子研究与策略评估
平台，覆盖数据质量检查、因子构造、单因子分层回测、多因子建模、交易成本分析、
稳健性验证和可视化研究工作台。

项目保留了原课程研究的 2010-2018 样本范围、20 组分层方法和固定时间切分，又在其上
增加了数据契约、因子注册表、时点数据合并、防重复滞后、现实交易约束、实验追踪、
测试与 CI、Docker 以及 Streamlit 产品界面。公开仓库仅提供完全合成的 Demo 数据；
真实行情必须由研究者在本地合法接入。

> **结果边界**：公开的 `demo-showcase` 只证明软件链路可以运行，不证明因子在真实 A 股
> 市场有效。历史 Real 聚合结果的复权/收益标签一致性审计尚未关闭，因此 README 不展示
> 其收益、IR 或回撤作为研究结论。

## 招聘者快速浏览

| 阅读时间 | 建议路径 | 可以看到什么 |
|---|---|---|
| 30 秒 | [项目定位](#项目边界) → [系统架构](#系统架构) | 研究问题、技术边界和模块设计 |
| 2 分钟 | [公开证据](#公开-demo-证据) → [产品截图](#产品截图) | 可追溯 Demo、真实运行界面和产品形态 |
| 5 分钟 | [回测方法](#回测方法) → [防未来信息](#防未来信息措施) → [模型比较](#模型比较) | 时序假设、研究严谨性和模型评价口径 |
| 深入阅读 | [研究文档](#研究文档) → [`src/quantfactorlab/`](src/quantfactorlab/) | 数据契约、因子公式、回测审计和工程实现 |

## 项目边界

| 层次 | 已完成内容 | 结论边界 |
|---|---|---|
| 原课程研究 | 本地日频数据、30+ 价量因子、20 组回测、固定时间切分、Ridge 与非线性模型 | 研究口径保留，提交细节移至[课程交付文档](docs/COURSE_SUBMISSION.md) |
| 工程扩展 | 包化架构、数据契约、Provider、Factor Registry、防泄漏测试、artifact、CI 和 Docker | 可由合成 Demo 复现 |
| 产品扩展 | Streamlit 数据质量、因子、回测、模型、稳健性和运行记录页面 | 只读 artifact，不在 UI 重写研究逻辑 |
| Demo 数据 | 80 只虚拟股票、360 个交易日、固定随机种子 | 仅用于功能演示，不能外推真实市场 |
| Real 数据 | 本地授权数据适配与完整主流程 | 原始数据不发布；现有历史结果仍有审计缺口 |
| 尚未实现 | 实盘交易、订单管理、精细冲击成本、组合优化、PortfolioPilot 连接 | 不在当前产品能力范围内 |

## 核心能力

- **数据字典先行**：先样本读取并识别文件角色，再完整加载主行情；字段歧义不静默猜测。
- **本地数据优先**：日频主研究默认不下载数据，Tushare 仅在显式开启时作为可选工具。
- **时点数据处理**：行业使用公告日/生效日 backward asof，市值只取当日或此前记录。
- **因子注册系统**：集中管理公式、依赖字段、回看窗口、经济含义、方向和失效场景。
- **唯一信号对齐层**：raw factor 只在进入有效信号时按股票滞后一次，并阻止重复 shift。
- **统一研究评价**：最佳单因子、等权、Ridge 和非线性模型使用同一股票池和回测框架。
- **交易现实性**：支持调仓频率、停牌/涨跌停策略、换手、佣金、滑点和印花税。
- **实验可追溯**：每个 run 记录配置、Git、随机种子、数据指纹、审计状态和输出索引。
- **确定性研究接口**：Python SDK 与 FastAPI 共享核心逻辑，并向上游提供可校验的 QuantEvidence。
- **工程可复现**：提供合成数据脚本、单元/集成测试、CI、Docker 和 Streamlit 工作台。

## 公开 Demo 证据

以下信息由已跟踪的 [`artifacts/demo-showcase/manifest.json`](artifacts/demo-showcase/manifest.json)
和 [`data_fingerprint.json`](artifacts/demo-showcase/data_fingerprint.json) 读取，不是手写业绩数字。

| 项目 | `demo-showcase` |
|---|---|
| 数据模式 | 完全合成 Demo，`demo_only=true` |
| 运行状态 | 完整工程流程已完成 |
| 数据范围 | 2017-01-02 至 2018-05-18 |
| 面板规模 | 28,363 条、80 只虚拟股票、360 个交易日 |
| 已计算因子 | 32 个 |
| 基线模型 | 等权、Ridge、非线性模型，共 3 类 |
| 审计状态 | 60 项通过、16 项警告；不是“全部审计通过” |

Demo 的收益和模型表现不用于简历或真实市场结论。可核验的公开材料包括
[`factor_definition.csv`](artifacts/demo-showcase/factor_definition.csv)、
[`data_quality.json`](artifacts/demo-showcase/data_quality.json) 和
[`report.md`](artifacts/demo-showcase/report.md)。真实结果重新发布前，必须先关闭
[已知问题](docs/KNOWN_ISSUES.md)中的复权与标签审计项，并以干净 commit 重新运行。

## 产品截图

以下截图来自实际启动的 Streamlit 工作台，读取已跟踪的 `demo-showcase`，不是设计稿或
伪造界面。

![QuantFactorLab 研究概览](docs/screenshots/quantfactorlab_home.png)

*QuantFactorLab 研究概览：页面明确标识 Demo、run_id、数据规模和审计状态。*

![QuantFactorLab 因子研究](docs/screenshots/quantfactorlab_factor_research.png)

*QuantFactorLab 因子研究：因子定义、分布、RankIC 和相关性均从 artifact 读取。*

## 研究流程

```mermaid
flowchart LR
    A[本地授权数据或合成Demo] --> B[数据字典与字段映射]
    B --> C[数据契约与质量检查]
    C --> D[复权 收益 标签 交易过滤]
    D --> E[Factor Registry批量计算]
    E --> F[唯一lag与截面预处理]
    F --> G[训练验证阶段筛选与方向固定]
    G --> H[等权 Ridge 非线性模型]
    H --> I[测试集20组与realistic回测]
    I --> J[成本 稳健性 审计]
    J --> K[artifacts 报告 Streamlit]
```

## 系统架构

```mermaid
flowchart TB
    UI[app Streamlit] --> AR[ArtifactRepository 只读层]
    CLI[quantfactorlab CLI] --> DATA[data 契约 映射 Provider 质量]
    CLI --> FACTOR[factors Registry 对齐 预处理]
    CLI --> BT[backtest legacy realistic 成本 审计]
    CLI --> MODEL[models 等权 Ridge 非线性 防泄漏]
    CLI --> EVAL[evaluation 实验 比较 图表 报告]
    DATA --> FACTOR
    FACTOR --> BT
    FACTOR --> MODEL
    MODEL --> BT
    BT --> EVAL
    EVAL --> ART[(artifacts/run_id)]
    ART --> AR
```

完整模块地图见 [CURRENT_ARCHITECTURE.md](docs/CURRENT_ARCHITECTURE.md)。

## 信号日期对齐

```mermaid
sequenceDiagram
    participant M as T-1日行情
    participant F as raw factor
    participant S as T日有效信号
    participant L as T至T+1标签收益
    M->>F: T-1收盘后计算
    F->>S: 按code shift(1)，仅执行一次
    S->>L: T日截面信号与label_ret_fwd1配对
    Note over S,L: 标签区间为T收盘至T+1收盘
```

这一时序沿用原课程 close-to-close 口径。它适合研究排序能力，但不等同于能在 T 日收盘价
无摩擦成交；realistic 模式会进一步加入调仓、成交限制和成本。详见
[SIGNAL_ALIGNMENT.md](docs/SIGNAL_ALIGNMENT.md) 与
[BACKTEST_METHODOLOGY.md](docs/BACKTEST_METHODOLOGY.md)。

## 快速开始

推荐 Python 3.11；CI 同时覆盖 Python 3.9 和 3.11。

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,app,report,service]"
python scripts/generate_synthetic_market.py
python -m quantfactorlab --config configs/demo.yaml --run-id demo-local --backtest-mode realistic
streamlit run app/Home.py
```

只安装研究主流程的基础依赖：

```bash
python -m pip install -r requirements.txt
```

Tushare、LightGBM、Word 报告和 Streamlit 属于可选依赖：

```bash
python -m pip install -r requirements-optional.txt
```

两个 CLI 入口使用同一实现：

```bash
python -m quantfactorlab --help
python code.py --help
```

`code.py` 仅是向后兼容入口，保留原课程运行方式；新开发建议使用模块入口。

## Demo 模式

生成完全合成、无行情版权问题的数据：

```bash
python scripts/generate_synthetic_market.py \
  --output-dir data/demo --stocks 80 --days 360 --seed 20260826
```

运行完整 Demo：

```bash
python -m quantfactorlab \
  --config configs/demo.yaml \
  --run-id demo-local \
  --backtest-mode realistic
```

生成器模拟 OHLCV、成交额、市值、行业、ST、停牌、新股和涨跌停，并注入可供测试识别
的统计结构。它不复制真实个股，也不能用于投资判断。数据说明见
[`data/demo/README.md`](data/demo/README.md)。

## 真实数据接入

主研究默认扫描本地日频数据，分钟目录默认排除。数据根目录同时包含日行情和辅助表时：

```bash
python -m quantfactorlab \
  --data-dir "./量化课程数据/data" \
  --strict-data-range \
  --backtest-mode realistic
```

只有日行情目录时：

```bash
python -m quantfactorlab \
  --data-dir "./量化课程数据/data/日行情" \
  --strict-data-range
```

必需字段、单位、降级规则和辅助表时点要求见 [DATA_CARD.md](docs/DATA_CARD.md) 与
[DATA_CONTRACT.md](docs/DATA_CONTRACT.md)。若显式选择 Tushare 兜底，应从环境变量读取
Token；该功能默认关闭，缺少可选依赖不会影响 Local 或 Demo 模式。

```bash
export TUSHARE_TOKEN=YOUR_TOKEN
python -m quantfactorlab --auto-download-tushare
```

不要把 Token 写入命令历史、配置文件、日志或 Git。

## 因子体系

公开 Demo 实际计算 32 个价量因子，分布如下：

| 类别 | 数量 | 代表因子 |
|---|---:|---|
| 动量 | 6 | `mom_5`, `mom_20`, `ma5_ma20` |
| 反转 | 2 | `rev_5`, `rev_20` |
| 波动率与风险 | 9 | `neg_vol_20`, `neg_atr_14`, `ret_skew_20` |
| 流动性 | 4 | `vol_ratio_5_20`, `neg_amihud_20` |
| 量价关系 | 5 | `ret_vol_corr_20`, `obv_slope_20` |
| 日内结构 | 6 | `intraday_ret`, `overnight_gap`, `body_strength` |

Registry 还会根据字段依赖明确说明哪些因子无法计算，而不是吞掉异常。每个因子的公式、
经济含义、窗口、方向和失效场景见 [FACTOR_CATALOG.md](docs/FACTOR_CATALOG.md)。

## 回测方法

- 每个交易日按有效因子值从高到低分组，Group 1 最高，Group 20 最低。
- 组内和全市场基准均使用当日可交易股票等权收益。
- 输出组收益、累计超额、Top-Bottom、RankIC、RankIC IR、年化、信息比率、最大回撤、
  胜率、单调性、有效天数和截面规模。
- `legacy` 保留原课程每日重构口径；`realistic` 单独增加持仓延续、调仓频率和成交限制，
  不覆盖基线结果。
- Top-Bottom 主要衡量排序能力。A 股个股做空受限，它不是可直接复制的实盘组合。

## 模型比较

同一因子方向、股票池、标签和回测假设下比较：

1. 最佳单因子。
2. 方向统一后的等权多因子。
3. Ridge Regression。
4. LightGBM；不可用时自动使用 `HistGradientBoostingRegressor`。

固定切分为训练集 2010-2015、验证集 2016、测试集 2017-2018。评价重点是 RankIC、
Top 组超额、Top-Bottom、IR、回撤、换手、成本后收益和分年稳定性，而不是只比较
MSE 或 R²。模型目标和限制见 [MODEL_CARD.md](docs/MODEL_CARD.md)。

## 防未来信息措施

- 因子只在 `apply_factor_lag_once` 滞后，重复应用会抛出明确异常。
- 行业和市值只允许按信号日或此前记录 backward 合并。
- 股票池不依据未来是否存续筛选，退市股票不会因尾部缺失被事后删除。
- 新股过滤仅使用当时已知的上市日期；缺字段会明确告警。
- 因子筛选和方向判断仅使用训练/验证结果。
- 模型拟合只使用训练集，超参数只使用验证集，测试集只做最终评价。
- 每次运行输出 alignment、model leakage 和 backtest audit 证据。

## 交易成本与可交易约束

realistic 模式支持：

- `commission_bps`、`slippage_bps`、`stamp_duty_bps`。
- 日/周/月调仓。
- 最大持仓权重和最小交易金额。
- 停牌、涨停、跌停无法成交时的持有或剔除策略。
- 单边/双边换手、毛收益、净收益、成本侵蚀和容量风险提示。
- 0、5、10、20 bps 情景，以及剔除每日最小 30% 市值股票的稳健性切片。

这些约束仍是研究近似，不包含订单簿冲击、借券可得性和真实资金容量。

## 输出结果

每次运行创建 `artifacts/<run_id>/`，核心契约包括：

```text
config_resolved.yaml
manifest.json
data_quality.json
data_fingerprint.json
factor_definition.csv
single_factor_summary.csv
selected_factors.csv
model_backtest_comparison.csv
annual_stability.csv
cost_sensitivity.csv
turnover_summary.csv
figures/
logs/
report.md
```

原课程 `output/tables/`、`output/figures/` 文件名继续保留，但完整 `output/` 不作为公开
仓库资产。招聘材料中的任何真实指标都应能追溯到 run_id、CSV、配置和复现命令；当前
[RESUME_EVIDENCE.md](docs/RESUME_EVIDENCE.md) 对尚未通过审计的数字保留明确占位符。

## Streamlit 使用

```bash
streamlit run app/Home.py
```

页面包括研究概览、数据质量、因子研究、分层回测、模型比较、稳健性分析和运行记录。
首次启动优先读取公开 Demo；Demo/Real 标识和 run_id 始终可见。页面只读 artifact，参数
控件不会在前端悄悄重跑或改写研究结果。产品说明见
[PRODUCT_SPEC.md](docs/PRODUCT_SPEC.md)，演示话术见 [DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)。

## SDK 与 PortfolioPilot 接口

Python SDK 提供因子评价、股票池评分、组合因子暴露、回测、run 证据和因子目录：

```python
from quantfactorlab.sdk import evaluate_factor, get_run_evidence

factor_result = evaluate_factor("mom_5", run_id="demo-showcase")
evidence = get_run_evidence("demo-showcase")
```

FastAPI 服务复用同一 SDK，不复制因子或回测逻辑：

```bash
python -m pip install -e ".[service]"
uvicorn service.main:app --host 127.0.0.1 --port 8000
```

OpenAPI 位于 `http://127.0.0.1:8000/docs`。v1 的证券级计算同步且仅允许合成 Demo；由于
尚未配置认证，Real run 的 API 读取默认拒绝。本地受信 Python SDK 可以读取脱敏聚合
evidence。完整职责、安全和数字一致性协议见
[PORTFOLIOPILOT_INTEGRATION.md](docs/PORTFOLIOPILOT_INTEGRATION.md)。

## 测试与 CI

```bash
python -m ruff check .
python -m ruff format --check src tests app service scripts code.py
python -m mypy
python -m pytest -q
```

测试重点覆盖字段契约、歧义映射、股票分组边界、因子公式、唯一 shift、时点合并、回测
指标、交易成本、模型 Fallback、防测试集泄漏、Demo 全流程和 artifact/Streamlit 契约。
`.github/workflows/ci.yml` 在 Python 3.9/3.11 上运行基础 CI，不下载私有数据，也不要求
LightGBM 安装成功。

常用开发命令：

```bash
make install
make lint
make test
make coverage
make demo-data
make demo-run
make app
```

Windows 用户可直接执行对应的 `py -3.11 -m ...` 命令，不依赖 Make。

Docker 不把本地数据打进镜像：

```bash
docker compose build
docker compose run --rm cli-demo
docker compose up app
```

## 目录结构

```text
QuantFactorLab/
├── src/quantfactorlab/             # 研究与产品业务逻辑
├── app/                            # Streamlit 页面
├── service/                        # FastAPI v1 与 Pydantic 契约
├── configs/                        # default / demo 配置
├── data/demo/                      # 完全合成的公开数据
├── artifacts/demo-showcase/        # 可公开 Demo 产物
├── scripts/                        # 生成、报告、检查工具
├── tests/                          # 单元与集成测试
├── docs/                           # 方法、数据、模型与产品文档
├── reports/                        # 研究报告素材
├── code.py                         # 兼容入口
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

## 研究文档

- [当前架构](docs/CURRENT_ARCHITECTURE.md)
- [数据卡](docs/DATA_CARD.md) 与 [数据契约](docs/DATA_CONTRACT.md)
- [因子目录](docs/FACTOR_CATALOG.md)
- [信号日期对齐](docs/SIGNAL_ALIGNMENT.md)
- [回测方法](docs/BACKTEST_METHODOLOGY.md)
- [模型卡](docs/MODEL_CARD.md)
- [产品规格](docs/PRODUCT_SPEC.md) 与 [Demo 演示脚本](docs/DEMO_SCRIPT.md)
- [已知问题](docs/KNOWN_ISSUES.md)
- [真实数据运行指南](docs/RUN_WITH_REAL_DATA.md)
- [最终发布审计](docs/FINAL_RELEASE_CHECKLIST.md)
- [简历证据边界](docs/RESUME_EVIDENCE.md) 与 [面试指南](docs/INTERVIEW_GUIDE.md)
- [版本变更记录](CHANGELOG.md)
- [简历证据卡](docs/RESUME_EVIDENCE.md)
- [课程背景与交付](docs/COURSE_SUBMISSION.md)
- [PortfolioPilot 接口规划](docs/PORTFOLIOPILOT_INTEGRATION.md)

## 数据许可与公开边界

- 不提交未经授权的真实行情、行业、市值和课程原始数据。
- `data/demo/` 由仓库脚本完全合成，不包含真实证券观测值。
- `artifacts/demo-showcase/` 只保留聚合 Demo 结果和隐私安全元数据。
- 真实数据路径和 Token 不写入 manifest、截图、日志或 Git。
- 历史图表和 PDF 公开前仍需人工确认来源许可与个人信息。
- 软件源代码许可证尚待仓库所有者选择；数据许可与软件许可必须分别确认。

公开前运行只读检查：

```bash
python scripts/public_release_check.py
```

脚本检查候选文件和文本 Git 历史中的凭据、个人信息、私有路径、原始行情、大文件、缓存、
模型和完整 output；它只报告风险，不删除历史，也不修改仓库可见性。

## 已知限制

- 历史 Real run 的复权/收益标签一致性审计尚未关闭，当前不能发布其表现数字。
- 原始供应商字段语义仍需数据字典或供应商文档确认，backward asof 不能替代语义证明。
- 缺少完整 ST、停牌、涨跌停或上市日期字段时，降级规则会降低可交易性判断精度。
- realistic 模式仍未覆盖借券可得性、订单簿冲击、资金容量和组合优化。
- Streamlit 当前存在上游 API 弃用警告，功能可用但需跟随版本更新。
- DOCX 可由 Python 生成；PDF 转换依赖本机 LibreOffice 或 Word 环境。
- QuantFactorLab 侧 SDK/API 契约已实现；PortfolioPilot 仓库、认证和异步任务尚未接入。

完整列表见 [KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)。

## 路线图

1. 关闭 Real 数据复权和收益标签审计，使用干净 commit 重跑并冻结真实证据卡。
2. 补充真实数据许可说明，决定历史诊断图表和 PDF 是否适合公开。
3. 更新 Streamlit 弃用 API，并增加更清晰的 run 口径兼容提示。
4. 在不调整测试集参数的前提下扩充分行业、市场状态和调仓频率稳健性。
5. 研究容量与冲击成本模型、组合约束和可执行 long-only 评价。
6. 获得 PortfolioPilot 仓库授权后接入 API client、认证、异步任务和结构化 claim 审核。

## 课程背景

本项目起点是量化投资课程中的 A 股本地日频价量多因子研究。原课程要求、正式运行命令、
Word/PDF 生成和提交检查均保留在 [COURSE_SUBMISSION.md](docs/COURSE_SUBMISSION.md)，不会
占据主 README 的产品和研究叙事。工程扩展没有改变原课程固定时间切分；新增 Demo、
realistic 回测、实验追踪和工作台均作为独立扩展明确标注。

## GitHub 仓库信息建议

**Description**

> An auditable A-share multi-factor research workbench with factor registry, leakage-safe backtesting, transaction-cost analysis, ML baselines and Streamlit visualization.

**Topics**

`quantitative-finance` · `factor-investing` · `alpha-research` · `backtesting` ·
`machine-learning` · `streamlit` · `python` · `a-share` · `financial-data`

## AI 辅助说明

本文代码框架和部分函数实现曾使用 AI 工具辅助生成，但所有研究设计、参数选择、结果解释
和最终代码均由作者检查、修改和确认。回测中特别对因子滞后和样本外测试进行了处理，以
降低未来信息风险。

## 免责声明

本项目仅用于量化研究、工程复现和教学展示，不构成任何投资建议。合成 Demo 不代表真实
市场，历史回测也不保证未来收益。使用真实数据和任何研究结果前，使用者应自行确认数据
许可、统计口径、交易可行性和风险承受能力。
