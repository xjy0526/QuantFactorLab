# QuantFactorLab｜A股多因子 Alpha 研究与策略评估平台

**独立量化研究项目（量化投资课程拓展）**

QuantFactorLab 是一个面向 A 股本地日频价量数据的多因子研究与策略评估平台。项目覆盖从本地数据字典浏览、字段自动识别、价量因子构造、单因子 20 组分层回测，到 Ridge / LightGBM 多因子建模、测试集评价和稳健性检验的完整研究流程。

项目源于量化投资课程研究要求，但已经按作品集标准整理为可复现、可审计、可展示的独立量化研究项目。公开仓库不发布原始行情数据，只保留源代码、脱敏样例、核心结果表、图表和报告成品。

## 1. 项目亮点

- **本地数据优先**：默认使用本地 A 股日频行情数据，Tushare 仅作为可选兜底补数工具，默认不启用。
- **数据字典先行**：运行开始先扫描数据文件、输出字段字典，再自动识别日期、股票代码、OHLCV、市值、行业等字段。
- **严格避免未来信息**：所有 raw factor 在进入回测和模型前均按股票分组 `shift(1)`；因子筛选只使用训练集和验证集。
- **30+ 价量因子体系**：覆盖动量反转、波动率风险、成交量流动性、量价关系和日内结构。
- **单因子与多因子统一评价**：所有因子和模型分数均使用每日截面 20 组分层回测框架。
- **样本外测试**：训练集 2010-2015，验证集 2016，测试集 2017-2018。
- **稳健性检验**：加入剔除每日最小 30% 市值股票、Top-Bottom 组合交易成本扣除等现实约束。
- **可展示结果已入库**：核心结果表、图表和 PDF 报告位于 `docs/`，无需运行全量数据即可浏览结论。

## 2. 核心结论

研究使用本地 A 股日频行情、市值和行业数据，主样本实际交易日覆盖 `2010-01-04` 至 `2018-12-28`。最终构造 32 个价量因子，并筛选 15 个方向统一后的有效因子进入多因子模型。

### 2.1 测试集模型表现

测试集为 `2017-01-01` 至 `2018-12-31`，共 486 个交易日。

| 模型 / 信号 | Top-Bottom 年化收益 | Top-Bottom IR | Top-Bottom 最大回撤 | RankIC 均值 | RankIC IR |
|---|---:|---:|---:|---:|---:|
| 最佳单因子 `overnight_gap` | 142.20% | 11.14 | 2.93% | 0.0189 | 5.70 |
| LightGBM 非线性模型 | 130.91% | 10.09 | 3.72% | 0.0566 | 9.58 |
| Ridge 线性模型 | 93.75% | 6.96 | 5.50% | 0.0462 | 7.51 |
| 等权多因子 | 99.72% | 5.94 | 4.83% | 0.0560 | 8.52 |

结论上，非线性模型优于 Ridge 和等权多因子，说明因子之间存在一定非线性和交互信息；但在本样本外区间内，最佳单因子 `overnight_gap` 仍具有更强的 Top-Bottom 排序能力。

### 2.2 稳健性检验

稳健性测试在最终测试集上额外剔除每日市值最小 30% 股票，并按 Top-Bottom 换手扣除交易费用。

| 模型 / 信号 | 理想年化 | 理想 IR | 剔小盘年化 | 剔小盘 IR | 10bps 后年化 | 10bps 后 IR |
|---|---:|---:|---:|---:|---:|---:|
| 最佳单因子 `overnight_gap` | 142.20% | 11.14 | 109.43% | 8.93 | 67.98% | 5.54 |
| LightGBM 非线性模型 | 130.91% | 10.09 | 113.83% | 8.37 | 75.31% | 5.54 |
| Ridge 线性模型 | 93.75% | 6.96 | 76.62% | 5.49 | 35.93% | 2.57 |
| 等权多因子 | 99.72% | 5.94 | 88.20% | 5.08 | 65.36% | 3.76 |

剔小盘和扣费后收益明显下降，说明原始收益中存在小市值和高换手暴露；但 LightGBM 与最佳单因子在 10bps 成本后仍保持较高 IR，排序信号并非完全由微盘暴露解释。

### 2.3 入选因子

入选因子均在训练集和验证集上确定方向，测试集固定使用该方向，不使用测试集信息调参。

| 序号 | 方向统一后因子 | 原始因子 | 方向依据 |
|---:|---|---|---:|
| 1 | `oriented_overnight_gap` | `overnight_gap` | 14.54 |
| 2 | `oriented_lower_shadow` | `lower_shadow` | -10.71 |
| 3 | `oriented_upper_shadow` | `upper_shadow` | -8.80 |
| 4 | `oriented_neg_atr_14` | `neg_atr_14` | 7.53 |
| 5 | `oriented_neg_vol_10` | `neg_vol_10` | 7.27 |
| 6 | `oriented_minret_20` | `minret_20` | 7.23 |
| 7 | `oriented_vwap_deviation` | `vwap_deviation` | -6.41 |
| 8 | `oriented_neg_maxret_20` | `neg_maxret_20` | 6.05 |
| 9 | `oriented_neg_range_20` | `neg_range_20` | 5.07 |
| 10 | `oriented_mom_20` | `mom_20` | -4.72 |

完整入选因子见 [`docs/results/selected_factors.csv`](docs/results/selected_factors.csv)。

## 3. 结果展示

### 3.1 最佳单因子 20 组分层

![最佳单因子 20 组累计超额收益](docs/figures/best_single_oriented_overnight_gap_group_nav.png)

### 3.2 测试集模型 Top-Bottom 累计收益

![测试集模型 Top-Bottom 累计收益对比](docs/figures/model_top_bottom_comparison.png)

### 3.3 单因子 Top-Bottom IR

![单因子 Top-Bottom IR 对比](docs/figures/single_factor_top_bottom_ir.png)

### 3.4 入选因子相关性

![入选因子相关性热力图](docs/figures/factor_corr_heatmap.png)

### 3.5 稳健性指标

![稳健性检验关键指标](docs/figures/model_robustness_metric_comparison.png)

更多图表见 [`docs/figures/`](docs/figures/)，完整报告见 [`docs/report.pdf`](docs/report.pdf)。

## 4. 仓库结构

```text
.
├── code.py                         # 主研究流水线：数据读取、因子、回测、模型、报告
├── scripts/
│   ├── build_report_docx.py         # 生成正式 Word / PDF 报告
│   └── final_checklist.py           # 最终交付检查
├── docs/
│   ├── report.pdf                   # 脱敏公开版报告
│   ├── figures/                     # 核心结果图
│   └── results/                     # 核心结果表
├── sample_data/                     # 合成样例数据，仅展示字段结构
├── requirements.txt                 # 基础依赖
└── requirements-optional.txt        # 可选依赖：Tushare / LightGBM / python-docx
```

## 5. 公开数据说明

原始 A 股行情、市值和行业数据不随仓库发布，原因是数据来源和授权限制。公开仓库提供：

- 源代码与可复现流程。
- 合成样例数据：[`sample_data/daily_quote_sample.csv`](sample_data/daily_quote_sample.csv)。
- 本地完整数据运行后的精选结果表和核心图。
- 脱敏公开版 PDF 报告。

`sample_data/` 只用于展示字段结构和数据读取方式，不能复现完整研究结果。完整复现需要使用本地授权数据。

## 6. 运行方式

安装基础依赖：

```bash
python -m pip install -r requirements.txt
```

如需 Tushare 可选补数、LightGBM 或 Word 报告生成：

```bash
python -m pip install -r requirements-optional.txt
```

使用本地总数据目录运行完整研究，程序会默认排除分钟级目录，并把市值、行业等辅助表单独合并：

```bash
python code.py --data-dir "./量化课程数据/data" --strict-data-range
```

仅使用日频行情目录运行：

```bash
python code.py --data-dir "./量化课程数据/data/日行情" --strict-data-range
```

若本地数据确实存在缺口，并且研究者决定使用 Tushare 作为兜底补数工具，可显式开启：

```bash
python code.py --auto-download-tushare --tushare-token YOUR_TOKEN
```

重新生成公开版 Word / PDF 报告：

```bash
python scripts/build_report_docx.py
```

本地提交课程版本时可以临时传入姓名和学号；默认不会在仓库代码中写死个人信息：

```bash
python scripts/build_report_docx.py --author-name "姓名" --student-id "学号"
```

## 7. 方法框架

### 7.1 数据处理

- 自动扫描 `csv/xlsx/xls/parquet/pkl/feather` 文件。
- 先输出数据字典，再根据别名识别标准字段。
- 主行情与辅助数据分开处理：日行情作为主表，市值、行业、股票信息作为辅助表。
- 行业信息若存在生效日期或公告日期，使用 backward `merge_asof` 做时点对齐。
- 真实日期覆盖检查基于主行情实际 `date` 列，而不是仅根据文件名推断。

### 7.2 因子工程

构造 32 个价量因子，覆盖：

- 动量与反转。
- 波动率与风险。
- 成交量与流动性。
- 量价关系。
- 日内结构。

因子预处理包括：

- 按股票分组 `shift(1)`。
- 每日截面 MAD 去极值。
- 截面中位数填充。
- 截面 z-score 标准化。
- 行业和市值中性化。
- 中性化残差再次 z-score。

### 7.3 回测与模型

- 单因子每日截面 20 组分层回测。
- Group 1 为因子值最高组，Group 20 为因子值最低组。
- 基准为每日可交易股票池全市场等权收益。
- Top-Bottom 用于衡量排序能力，不直接等同于 A 股实盘收益，因为个股做空受限。
- 多因子模型包括等权多因子、Ridge 和 LightGBM。
- 测试集不参与因子筛选、模型训练或调参。

## 8. 结果文件索引

- [`docs/results/key_model_metrics.csv`](docs/results/key_model_metrics.csv)：测试集模型表现摘要。
- [`docs/results/model_backtest_comparison.csv`](docs/results/model_backtest_comparison.csv)：测试集完整回测比较。
- [`docs/results/model_backtest_comparison_robust.csv`](docs/results/model_backtest_comparison_robust.csv)：稳健性检验。
- [`docs/results/single_factor_top10.csv`](docs/results/single_factor_top10.csv)：单因子 Top10。
- [`docs/results/selected_factors.csv`](docs/results/selected_factors.csv)：入选因子和方向统一。
- [`docs/results/model_prediction_metrics.csv`](docs/results/model_prediction_metrics.csv)：IC / RankIC 预测指标。
- [`docs/report.pdf`](docs/report.pdf)：公开版研究报告。

## 9. 局限与改进方向

- Top-Bottom 是多空组合，A 股个股做空受限，因此更适合评价因子排序能力，而不是直接代表实盘收益。
- `overnight_gap` 表现很强，但交易可行性受开盘成交容量、冲击成本和涨跌停不可成交风险影响。
- 原始数据缺少部分上市日期、停牌和涨跌停字段时，代码使用降级近似处理，后续可接入更完整的交易状态数据。
- 后续可加入组合优化、行业约束、容量约束、交易冲击模型和滚动训练框架。

## 10. AI 辅助说明

本文代码框架和部分函数实现曾使用 AI 工具辅助生成，但所有研究设计、参数选择、结果解释和最终代码均由作者检查、修改和确认。回测中特别对因子滞后和样本外测试进行了处理，以降低未来信息风险。
