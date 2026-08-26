# QuantFactorLab 当前架构

本文描述 `upgrade/quantfactorlab-v1` 分支在 2026-08-26 的模块化实现。根目录
`code.py` 仅保留为兼容入口；研究逻辑位于 `src/quantfactorlab/`。本文记录的是
当前可执行行为，不重新定义因子公式、课程时间切分或标签口径。

## 1. 目录结构

```text
.
├── code.py                         # 兼容入口，转发至 quantfactorlab.cli
├── pyproject.toml                  # 包、CLI、测试与质量工具配置
├── configs/                        # 默认与 Demo 配置
├── src/quantfactorlab/
│   ├── cli.py                      # 端到端编排
│   ├── config.py                   # 配置、公共数据类与 CLI 参数
│   ├── data/                       # 契约、映射、Provider、质量与预处理
│   ├── factors/                    # Registry、因子族、对齐与预处理
│   ├── backtest/                   # legacy / realistic 回测、成本与审计
│   ├── models/                     # 等权、Ridge、非线性、解释与防泄漏
│   ├── evaluation/                 # 实验产物、比较、绘图与报告
│   ├── app/                        # Streamlit 只读 artifact 适配层
│   └── utils/                      # I/O、日志与性能记录
├── app/                            # Streamlit 多页面入口
├── service/                        # FastAPI v1 与 Pydantic 请求/响应契约
├── scripts/                        # Demo、报告、交付与公开发布检查
├── tests/                          # unit / integration / fixtures
├── data/demo/                      # 完全合成的公开演示数据
├── artifacts/demo-showcase/        # 可公开、可追溯的 Demo 产物
├── docs/                           # 方法、数据、模型与产品文档
└── reports/                        # 研究报告素材
```

原始授权数据、完整 `output/`、本地环境、缓存、日志和序列化模型由忽略规则排除，
不会作为公开复现材料提交。

## 2. 代码规模与模块地图

AST 静态统计显示，`src/quantfactorlab/` 当前包含 73 个 Python 文件、52 个顶层类和
331 个顶层函数。函数级清单变化较快，下表按稳定职责记录模块边界。

| 模块 | 主要职责 | 代表接口 |
|---|---|---|
| `config.py` | 配置解析、YAML/环境变量/CLI 覆盖、共享类型 | `Config`, `parse_args`, `make_config` |
| `data/schema.py` | 标准字段、类型、单位与必需性 | `MarketDataSchema`, `validate_market_contract` |
| `data/mapping.py` | 唯一字段映射与歧义报错 | `infer_column_mapping_strict` |
| `data/providers.py` | 本地、合成 Demo、可选 Tushare | `DataProvider`, `LocalFileProvider` |
| `data/loader.py` | 文件发现、数据字典、主辅数据和时点合并 | `inspect_data_dictionary`, `merge_supplemental_data` |
| `data/quality.py` | 数据质量统计及三种格式报告 | `DataQualityReport`, `build_data_quality_report` |
| `data/preprocess.py` | 日频化、复权价、收益标签和交易状态 | `preprocess_daily_data` |
| `factors/registry.py` | 因子注册、查询、依赖检查和批量计算 | `FactorRegistry`, `get_factor_registry` |
| `factors/price_volume.py` | 兼容原公式的价量因子入口 | `compute_price_volume_factors` |
| `factors/alignment.py` | 唯一滞后层、重复滞后保护和审计样例 | `SignalAlignmentPolicy`, `apply_factor_lag_once` |
| `factors/preprocess.py` | MAD、填充、截面标准化和中性化 | `preprocess_factors` |
| `backtest/grouping.py` | 原课程 20 组分层回测 | `run_single_factor_group_backtest` |
| `backtest/realistic.py` | 调仓、成交限制和持仓延续 | `run_realistic_group_backtest` |
| `backtest/costs.py` | 换手、佣金、滑点和印花税 | `TransactionCostConfig` |
| `backtest/audit.py` | 偏差与口径证据检查 | `BacktestAuditReport` |
| `models/protocol.py` | 统一模型输入、输出与元数据协议 | `AlphaModel`, `AlphaPrediction` |
| `models/linear.py` | Ridge 模型 | `RidgeAlphaModel`, `train_ridge_model` |
| `models/nonlinear.py` | LightGBM 与 sklearn Fallback | `NonlinearAlphaModel` |
| `models/leakage.py` | 时间边界和防泄漏审计 | `validate_fixed_split_boundaries` |
| `evaluation/experiment.py` | run_id、manifest 与数据指纹归档 | `initialize_experiment_artifacts` |
| `evaluation/model_comparison.py` | 同股票池模型比较和原稳健性结果 | `compare_models_on_test` |
| `evaluation/research_reporting.py` | 可追溯研究报告与证据卡 | `build_research_report` |
| `app/artifacts.py` | Streamlit 的只读 artifact 查询 | `ArtifactRepository` |
| `sdk/` | 因子、评分、暴露、回测和 QuantEvidence 稳定接口 | `QuantFactorLabSDK`, `QuantEvidence` |
| `service/` | PortfolioPilot 使用的 FastAPI v1 薄路由层 | `service.main:app` |

## 3. 从数据到报告

```mermaid
flowchart TD
    A[本地授权数据或合成 Demo] --> B[文件发现与样本数据字典]
    B --> C[严格字段映射与文件角色识别]
    C --> D1[日频主行情]
    C --> D2[市值 行业 股票信息]
    D2 --> E[按 date/code 或 backward asof 合并]
    D1 --> E
    E --> F[数据契约与质量检查]
    F --> G[复权 1日收益 前瞻标签 交易过滤]
    G --> H[Factor Registry 批量计算 raw factors]
    H --> I[唯一 lag 层]
    I --> J[MAD 填充 z-score 可选行业市值中性化]
    J --> K[训练验证阶段单因子评价 筛选与方向固定]
    K --> L[等权 Ridge LightGBM或Fallback]
    L --> M[2017至2018测试集统一评价]
    M --> N[legacy结果与realistic成本审计]
    N --> O[artifacts run目录 CSV PNG manifest report]
    O --> P[Streamlit只读展示]
    O --> Q[Python SDK与FastAPI QuantEvidence]
```

| 阶段 | 输入 | 主要输出 | 关键函数 |
|---|---|---|---|
| 发现与字典 | 数据目录 | `discovered_files.csv`, `data_dictionary.csv` | `discover_data_files`, `inspect_data_dictionary` |
| 标准化 | 原始文件 | 标准行情及 `field_mapping.csv` | `infer_field_map`, `load_raw_market_data` |
| 辅助数据 | 市值、行业、股票信息 | `supplemental_merge_audit.csv` | `load_supplemental_data`, `merge_supplemental_data` |
| 数据质量 | 标准化面板 | `data_quality.json/csv/md` | `build_data_quality_report` |
| 价格与标签 | 日频面板 | 复权价、`ret_1d`, `label_ret_fwd1`, 过滤字段 | `preprocess_daily_data` |
| 因子引擎 | 预处理行情 | raw / processed factors、定义和对齐审计 | `compute_price_volume_factors`, `preprocess_factors` |
| 单因子研究 | 训练验证数据 | 汇总、相关性、筛选和方向 | `evaluate_single_factor_batch` |
| 多因子模型 | oriented factors | 三类 score、模型元数据和解释 | `train_multifactor_models` |
| 样本外评价 | 测试期 score | 模型比较、成本、稳定性和审计 | `compare_models_on_test`, `evaluate_models_on_common_universe` |
| 归档展示 | 全部聚合产物 | `artifacts/<run_id>/`, Markdown/Word, Streamlit | `finalize_experiment_artifacts` |

## 4. 时间切分与信息边界

| 区间 | 日期 | 用途 |
|---|---|---|
| 训练集 | 2010-01-01 至 2015-12-31 | 模型拟合；因子相关性去冗余 |
| 验证集 | 2016-01-01 至 2016-12-31 | 单因子筛选、方向固定和超参数选择 |
| 测试集 | 2017-01-01 至 2018-12-31 | 最终一次模型和稳健性评价 |

合成 Demo 使用自身日期范围验证工程链路，不替代上述真实研究口径，也不能用于陈述
真实 A 股表现。可选 walk-forward 是附加分析，不覆盖固定课程切分结果。

## 5. 信号与收益日期

```mermaid
sequenceDiagram
    participant M as T-1行情
    participant F as raw factor
    participant S as T日signal
    participant R as T至T+1收益
    M->>F: T-1收盘后计算
    F->>S: 按code滞后1个交易日
    S->>R: 与T日label_ret_fwd1配对
    Note over S,R: 标签为T收盘至T+1收盘收益
```

当前唯一滞后入口为 `factors.alignment.apply_factor_lag_once`，由因子预处理流水线调用。
DataFrame attribute 会标记已应用策略，重复调用会抛出 `SignalAlignmentError`。raw factor
本身不滞后；只有 effective factor 可以进入单因子筛选、方向统一和模型。详细口径见
[SIGNAL_ALIGNMENT.md](SIGNAL_ALIGNMENT.md)。

## 6. 辅助数据与可交易样本

- 市值按 `date/code` 合并；有历史记录时不得从未来日期回填。
- 行业优先使用 `effective_date` 或 `announcement_date`，按 `code` 做
  `merge_asof(direction="backward")`。
- 无行业时间字段时只能静态按 `code` 合并，审计表必须标记无法完整时点对齐。
- `is_tradable` 综合有效价格、有效成交、ST、停牌和新股状态；字段缺失时按文档化
  规则降级并告警。
- 涨跌停和停牌的真实成交处理属于 realistic 模式；legacy 模式保留课程基线行为。
- `Top-Bottom` 是因子排序研究指标，受 A 股个股做空限制，不等同于可直接交易策略。

## 7. 模型与 Fallback

三类基线为等权多因子、Ridge 和非线性树模型。非线性入口在运行时尝试 LightGBM；
缺少可选依赖时使用 `HistGradientBoostingRegressor`，并把实际 backend 写入日志和模型卡。
因子筛选和参数选择只读取训练、验证区间，测试标签不进入拟合。

## 8. 结果与产品边界

- CLI 同时保留原 `output/` 文件名，并创建可追溯的 `artifacts/<run_id>/`。
- artifact manifest 记录 Git、配置、随机种子、数据模式、数据指纹和审计状态。
- Streamlit 只读取 artifact，不在 UI 中复制因子、回测或训练逻辑。
- `demo-showcase` 是完全合成的功能演示；其数值不能作为真实市场结论。
- 历史 Real 聚合图表仍可用于诊断，但在复权/收益标签一致性审计关闭前不能作为已验证
  业绩或简历证据。当前边界见 [KNOWN_ISSUES.md](KNOWN_ISSUES.md)。

## 9. 兼容入口

```bash
python code.py --help
python -m quantfactorlab --help
```

两者使用同一 CLI。`code.py` 暂不删除，以兼容课程提交和既有命令；新代码应直接导入
`quantfactorlab` 包。
