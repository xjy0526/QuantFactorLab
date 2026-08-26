# QuantFactorLab 基线行为清单

冻结日期：2026-08-26  
审计分支：`upgrade/quantfactorlab-v1`  
基线提交：`210aa5b`  
冻结对象：当前工作树。审计开始前已存在尚未提交的模块化改动，因此本清单同时记录 Git 基线和当前可运行实现，不把未提交改动误称为已发布版本。

## 1. 支持的运行命令

### 本地日频数据主流程

```bash
python code.py --data-dir "<LOCAL_DAILY_DATA>" --strict-data-range
```

当数据根目录同时含日频和分钟目录时，可以限定日频子目录：

```bash
python code.py --data-dir "<LOCAL_DATA_ROOT>" --preferred-data-subdir "日行情" --strict-data-range
```

默认不启用 Tushare。只有用户明确选择补数时才允许调用：

```bash
python code.py --auto-download-tushare --tushare-token <YOUR_TOKEN>
```

### 安装、包入口与辅助命令

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-optional.txt
python -m pip install -e .
quantfactorlab --data-dir "<LOCAL_DAILY_DATA>" --strict-data-range
python scripts/build_report_docx.py
python scripts/final_checklist.py
streamlit run src/quantfactorlab/app/streamlit_app.py
```

`code.py` 是兼容入口，运行时依赖仓库中的 `src/quantfactorlab/`。若课程最终只提交单个 `code.py`，当前包装器不能脱离 `src/` 独立运行，这是需要在交付前明确处理的兼容性风险。

## 2. CLI 参数和默认值

| 参数 | 默认值 | 当前行为 |
|---|---:|---|
| `--data-dir` | `./量化课程数据/data` | 本地数据根目录 |
| `--output-dir` | `./output` | 表格、图表、日志和报告目录 |
| `--start-date` | `2010-01-01` | 研究起始日 |
| `--end-date` | `2018-12-31` | 研究结束日 |
| `--include-intraday` | False | 默认排除分钟文件；显式传入后才允许读取 |
| `--preferred-data-subdir` | None | 非空时只扫描指定子目录 |
| `--max-inspect-files` | None | 数据字典阶段检查的最大文件数 |
| `--max-load-files` | `-1` | 正式加载文件数；负数表示全部，0 表示只做字典和报告 |
| `--tushare-token` | 环境变量或 None | 仅可选补数使用 |
| `--auto-download-tushare` | False | 只有显式传入才允许下载 |
| `--no-auto-download-tushare` | False | 旧命令兼容开关；默认本来就不下载 |
| `--strict-data-range` | False | 开启后按真实交易日期检查研究期覆盖 |
| `--tushare-sleep-seconds` | `0.25` | 可选 API 调用间隔 |
| `--run-example-backtest` | False | 显式开启时只生成验证集诊断图 |

## 3. 默认研究配置

| 配置 | 当前值 |
|---|---:|
| 研究区间 | 2010-01-01 至 2018-12-31 |
| 训练集 | 2010-01-01 至 2015-12-31 |
| 验证集 | 2016-01-01 至 2016-12-31 |
| 测试集 | 2017-01-01 至 2018-12-31 |
| 分层组数 | 20 |
| 因子滞后 | 按股票滞后 1 个交易日 |
| 标签期限 | 未来 1 个交易日收盘到收盘收益 |
| 新股阈值 | 上市不足 60 个自然日 |
| 年化交易日 | 252 |
| 回测最小截面 | 100 只 |
| 因子预处理最小截面 | 50 只 |
| 模型目标 | 每日个股收益减当日等权市场收益 |
| 模型特征最低非缺失比例 | 0.8 |
| Ridge alpha | 0.01、0.1、1、10、100 |
| 非线性候选 | 200 轮；学习率 0.03/0.05；叶节点 31/63 |
| 随机种子 | 42 |

## 4. 数据输入和字段契约

支持 `csv`、`xlsx`、`xls`、`parquet`、`pkl`、`pickle` 和 `feather`。数据字典默认每文件抽样最多 5000 行；正式行情加载仍读取完整文件。

主行情识别至少要求 `date/code/close/volume`，日频预处理实际还要求 `open/high/low`。标准字段包括：

`date`、`time`、`code`、`open`、`high`、`low`、`close`、`pre_close`、`volume`、`amount`、`turnover`、`vwap`、`adj_factor`、`market_cap`、`industry`、`is_st`、`is_suspended`、`list_date`、`limit_up`、`limit_down`。

文件角色分为 `market_daily`、`market_intraday`、`market_cap`、`industry`、`stock_info` 和 `unknown`。默认主流程只读取日频主行情；辅助表另行标准化并合并。

## 5. 因子基线

代码注册 36 个价量因子。最近一次已存在的完整运行产物记录了 32 个因子；差异来自该数据集缺少 `turnover`，因此四个换手率依赖因子被按设计跳过，而不是公式被删除。

| 类别 | 注册数量 | 因子 |
|---|---:|---|
| 动量与反转 | 8 | `mom_5`、`mom_10`、`mom_20`、`rev_5`、`rev_20`、`ma5_ma20`、`close_ma20`、`high_120_ratio` |
| 波动率与风险 | 9 | `neg_vol_10`、`neg_vol_20`、`neg_vol_60`、`neg_range_20`、`neg_atr_14`、`neg_maxret_20`、`minret_20`、`ret_skew_20`、`neg_ret_kurt_20` |
| 成交量与流动性 | 7 | `vol_ratio_5_20`、`amount_ratio_5_20`、`neg_turnover_20`、`turnover_change_5_20`、`neg_turnover_std_20`、`neg_amihud_20`、`volume_zscore_20` |
| 量价关系 | 6 | `ret_vol_corr_20`、`ret_turn_corr_20`、`price_vol_corr_20`、`vwap_deviation`、`obv_slope_20`、`volume_weighted_ret_20` |
| 日内结构 | 6 | `intraday_ret`、`overnight_gap`、`close_position`、`upper_shadow`、`lower_shadow`、`body_strength` |

## 6. 回测、指标与模型

单因子和模型分数均按日截面从高到低分 20 组，第 1 组最高，第 20 组最低。组收益和全市场基准均采用有效股票等权；Top-Bottom 为第 1 组减第 20 组。

当前指标包括：各组年化超额收益、超额波动率、信息比率、超额最大回撤，Top-Bottom 年化收益、IR、最大回撤，RankIC 均值和 RankIC IR；模型预测另有 IC 均值、RankIC 均值、IC IR、RankIC IR、MSE 和 MAE；稳健性模块另算组合换手率、剔小盘结果和 5/10/20 bps 成本结果。

当前比较对象为：最佳方向统一单因子、方向统一因子的等权分数、Ridge、LightGBM。LightGBM 不可用时自动使用 `HistGradientBoostingRegressor`，不会使基础流程因缺少可选包而退出。

## 7. 预计输出文件

### 数据和因子表

- `output/tables/discovered_files.csv`
- `output/tables/data_dictionary.csv`
- `output/tables/data_coverage.csv`
- `output/tables/actual_data_range.csv`
- `output/tables/field_mapping.csv`
- `output/tables/supplemental_merge_audit.csv`
- `output/tables/preprocessed_sample.parquet`
- `output/tables/preprocessed_sample_head.csv`
- `output/tables/label_alignment_check.csv`
- `output/tables/factor_definition.csv`
- `output/tables/factors_raw.parquet`
- `output/tables/factors_processed.parquet`
- `output/tables/factor_preprocess_warnings.csv`

### 评价和模型表

- `output/tables/single_factor_summary.csv`
- `output/tables/factor_corr.csv`
- `output/tables/selected_factors.csv`
- `output/tables/factor_direction.csv`
- `output/tables/model_scores.parquet`
- `output/tables/model_prediction_metrics.csv`
- `output/tables/model_backtest_comparison.csv`
- `output/tables/model_backtest_comparison_robust.csv`
- `output/tables/<signal>_group_returns.csv`
- `output/tables/<signal>_metrics.csv`
- 可选补数时的 `output/tables/tushare_download_log.csv`

### 图表、报告和日志

- 单信号 20 组累计超额收益图和 Top-Bottom 净值图
- 单因子收益、IR、RankIC 柱状图和因子相关性热力图
- 模型 Top-Bottom、关键指标、成本调整和稳健性比较图
- `output/report_material.md`
- `output/report.docx`、`output/report_draft.docx`，以及平台支持时的 `output/report.pdf`
- `output/final_submission_checklist.txt`
- `output/logs/data_io.log`

完整 `output/` 是本地运行结果，不作为原始数据替代物，也不应被误认为任何环境都能无数据复现。

## 8. 报告生成方式

主流程先由 `generate_report_material` 汇总 CSV 和图表为 Markdown，再调用内置 Word 生成器。`scripts/build_report_docx.py` 提供更完整的正式排版、图片插入和可选 PDF 导出；`scripts/final_checklist.py` 独立检查提交文件、AI 辅助说明、占位文本以及关键模块。

报告生成需要可选依赖 `python-docx`。PDF 转换依赖本机可用的 Word/LibreOffice 等外部能力，不属于纯 Python 基础依赖保证。

## 9. 本次基线检查结果

| 检查 | 结果 |
|---|---|
| `python code.py --help` | 通过，退出码 0 |
| 基础依赖 dry-run | 通过，当前虚拟环境均已满足 |
| `python -m pip check` | 通过，无损坏依赖 |
| Ruff 静态检查 | 通过；使用系统环境中的 Ruff，项目虚拟环境未安装该开发工具 |
| 单元测试 | 5/5 通过 |
| 脱敏样例 smoke test | 读取、预处理、36 个注册因子计算和因子预处理链路通过 |
| 样例 20 组回测 | 未执行；每个截面仅 3 只股票，不满足 20 组和 50 只最小截面 |
| 本次完整真实数据运行 | 未执行；没有用历史产物冒充本次运行 |

## 10. 当前已知限制

1. 当前工作树包含审计前遗留的较大模块化改动，尚未形成干净、可引用的冻结提交。
2. 缺少覆盖完整流水线的黄金结果回归测试；现有 5 个测试不足以证明模块化前后数值完全等价。
3. raw factor 和 effective factor 沿用相同列名，且公开 API 同时提供两种滞后入口，外部误用可能造成二次 `shift(1)`。
4. 最近完整运行没有 `adj_factor`，公司行为可能污染未复权收益和长窗口因子。
5. `is_tradable` 不统一剔除涨跌停；模型训练额外剔除，而单因子和测试回测只依赖通用可交易标记。
6. 缺少 `list_date`、停牌、ST 或涨跌停价时会采用宽松默认值或 9.5% 近似，不区分板块、ST 和制度时期。
7. 同日市值参与中性化时可能使用收盘后才完整可得的信息；静态股票信息中的历史 ST 状态也可能存在时点问题。
8. Top-Bottom 是研究性多空组合；A 股卖空约束、冲击成本、容量和成交可实现性尚未完整建模。
9. `qcut` 失败、重复值过多或截面不足的日期会被跳过，指标对应的有效日期可能因信号不同而不同。
10. 基础依赖只设置下界，没有锁文件；跨机器的精确数值复现仍受依赖版本影响。
11. 完整数据规模较大，当前没有分块计算或内存预算基准，端到端运行资源消耗较高。
12. 尚无 CI 自动执行静态检查、单元测试和脱敏 smoke test。
13. Ruff 等开发工具尚未声明为 dev 依赖，当前静态检查依赖系统环境。
