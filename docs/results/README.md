# 结果文件说明

本目录保存公开版精选结果，便于不运行完整本地数据的情况下快速浏览项目结论。

## 核心表格

- `key_model_metrics.csv`：测试集模型表现摘要，包含 Top-Bottom 年化收益、IR、最大回撤和 RankIC。
- `model_backtest_comparison.csv`：完整测试集模型分层回测比较。
- `model_backtest_comparison_robust.csv`：剔小盘和交易成本稳健性检验结果。
- `model_prediction_metrics.csv`：训练集、验证集、测试集上的 IC / RankIC 预测指标。
- `selected_factors.csv`：入选因子及方向统一结果。
- `single_factor_top10.csv`：验证集单因子 Top10 摘要。
- `single_factor_summary.csv`：完整单因子评价汇总。
- `actual_data_range.csv`：真实数据覆盖区间审计。
- `supplemental_merge_audit.csv`：市值、行业等辅助数据合并审计。

## 核心图表

图表位于 `docs/figures/`：

- `best_single_oriented_overnight_gap_group_nav.png`：最佳单因子测试集 20 组累计超额收益。
- `best_single_oriented_overnight_gap_top_bottom_nav.png`：最佳单因子测试集 Top-Bottom 累计收益。
- `single_factor_top_bottom_ir.png`：单因子 Top-Bottom IR 对比。
- `single_factor_top_bottom_ann_return.png`：单因子 Top-Bottom 年化收益对比。
- `factor_corr_heatmap.png`：入选因子相关性热力图。
- `model_top_bottom_comparison.png`：测试集模型 Top-Bottom 累计收益对比。
- `model_metric_comparison.png`：测试集模型关键指标对比。
- `model_robustness_metric_comparison.png`：剔小盘与扣费后的稳健性指标对比。

## 数据声明

原始 A 股行情、市值和行业数据不随仓库发布。公开结果文件来自本地授权数据运行后的精选输出；`sample_data/` 仅为合成字段样例。
