# 回测方法与交易时序

## 1. 两种模式

- `legacy`：保留课程项目原有的每日截面 20 组等权回测。该模式用于复现既有结果，默认启用。
- `realistic`：在相同因子、标签和分组规则上增加持仓延续、调仓频率、交易约束、换手和费用。它通过 `--backtest-mode realistic` 单独启用，不覆盖 legacy 文件。

Demo 数据完全由程序合成，仅用于验证功能，不能据此声称因子在真实 A 股市场有效。

## 2. 信号与收益时序

| 时点 | 处理 |
|---|---|
| T-1 收盘后 | 使用截至 T-1 收盘的日行情计算 raw factor。 |
| T 日 | `preprocess_factors` 中按股票执行一次 `shift(1)` 后，形成 T 日 effective factor。 |
| T 日收盘 | 回测假设在收盘集合竞价附近成交；这是简化假设，未建模自身冲击。 |
| T 至 T+1 | 使用 `label_ret_fwd1 = adj_close[T+1] / adj_close[T] - 1` 计算持有期收益。 |

因此，T 日分组使用的是 T-1 或更早可得信息。唯一因子滞后层位于因子预处理流水线；回测引擎不会再次 shift。`alignment_audit.csv` 用少量股票展示 raw factor date、signal date 和 label end date。

## 3. 股票池与不可交易处理

基础股票池要求 `is_tradable=True`，即价格、成交量和成交额有效，并剔除已识别的 ST、停牌和上市未满配置期限的样本。字段缺失时，数据预处理模块会明确 warning，而不是暗中假定字段存在。

realistic 模式默认采用以下规则：

- 停牌：`suspended_policy=carry` 时不能买卖，延续原持仓。
- 涨停：`limit_move_policy=carry` 时阻止净买入；已有持仓可以卖出。
- 跌停：`limit_move_policy=carry` 时阻止净卖出；可以买入或回补。
- 无法成交：目标权重退回原权重，不把未成交订单计入换手或费用；后续调仓日再根据新目标判断。
- 小额订单：名义交易额低于 `min_trade_amount` 时不执行。
- 标签缺失但仍持仓：当日收益暂按 0 处理，并在 turnover 表记录 `missing_held_returns`，审计报告将其视为需要结合数据源解释的容量/退市风险。

上述涨跌停规则仍是日频近似，不能替代逐笔订单簿和排队成交模拟。

## 4. 分组、调仓、权重与基准

- 分组：每个可分组日按因子值从高到低分 20 组，第 1 组最高，第 20 组最低。
- legacy 调仓：每日重构、组内等权。
- realistic 调仓：支持 `daily`、`weekly`、`monthly`，周/月频使用该周期最后一个实际交易日。
- 权重：组内等权；`max_position_weight` 可限制单票绝对权重，约束生效时未分配部分保留为现金。
- 基准：当日 `is_tradable=True` 且标签有效股票的未来一日收益等权平均。
- Top-Bottom：第 1 组收益减第 20 组收益，作为因子排序能力研究指标。A 股个股做空受到融券标的、券源和成本限制，因此它不等同于可直接实现的实盘策略收益。

## 5. 换手与费用

对权重变化 `delta = target - previous`：

- 买入换手：`sum(max(delta, 0))`；
- 卖出换手：`sum(max(-delta, 0))`；
- 单边换手：`0.5 * (买入换手 + 卖出换手)`；
- 双边换手：`买入换手 + 卖出换手`；
- 佣金与滑点：按买卖双边换手收取；
- 印花税：仅按卖出换手收取。

标准净收益使用 `commission_bps + slippage_bps + stamp_duty_bps`。固定持仓还会输出 0、5、10、20 bps 情景，用来观察成本侵蚀，不用于测试集调参。高换手、低成交额、单票权重过高或小市值集中，均提示容量风险；当前实现不估算精确策略容量或市场冲击函数。

## 6. 指标与稳健性

legacy 与 realistic 均保留组收益、累计超额、Top-Bottom、RankIC、RankIC IR、年化收益、信息比率和最大回撤。新增胜率、分组单调性、有效交易日、每日有效股票数、买卖换手、毛/净收益和成本侵蚀比例。

稳健性接口支持：按年份；使用过去 60 日等权基准累计收益大于 10%、小于 -10% 或介于两者划分牛市、熊市、震荡期；每日市值三分组；行业；调仓频率；成本情景；股票池；以及预先声明的因子参数列。所有测试只用于最终展示，不据此反复修改测试集参数。

## 7. 偏差审计边界

`BacktestAuditReport` 检查未来函数、幸存者偏差证据、事后股票池、复权口径、成交价假设、涨跌停、停牌、新股、标签日期、测试集筛选和交易成本。部分风险只能标记为 warning：例如数据源是否完整保留退市股票、收盘集合竞价能否按假设价格成交，以及日频数据无法刻画的冲击成本。warning 不是自动通过，而是报告解释与人工复核事项。

## 8. 运行方式

```bash
# 原有基础模式，行为保持兼容
python code.py --config configs/demo.yaml

# 显式启用 realistic 模式
python code.py --config configs/demo.yaml --backtest-mode realistic \
  --commission-bps 5 --slippage-bps 5 --stamp-duty-bps 10 \
  --rebalance-frequency weekly --max-position-weight 0.05
```

realistic 结果写入 `artifacts/<run_id>-<factor_or_model>/tables/`、`figures/` 和 `manifest.json`；课程版 legacy 输出仍写入原 `output/` 目录。
