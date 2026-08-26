# QuantFactorLab Factor Catalog

本目录记录全部已注册价量因子。所有公式沿用基线实现；raw factor 在股票内滞后一个交易日后，才进入每日截面预处理、回测和模型。

## 统一处理步骤

`raw calculation -> one-day lag -> daily MAD clipping -> daily median fill -> daily z-score -> optional industry/market-cap neutralization -> residual z-score`

## momentum

| 因子 | 公式 | 经济含义 | 依赖字段 | 回看/最低样本 | 高值预期 | 可能失效场景 | Demo |
|---|---|---|---|---:|---|---|---|
| `mom_5` 5日动量 | `adj_close / adj_close.shift(5) - 1` | 短期价格延续性，捕捉过去5日上涨趋势。 | `adj_close` | 5 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `mom_10` 10日动量 | `adj_close / adj_close.shift(10) - 1` | 中短期动量，衡量过去10日价格趋势。 | `adj_close` | 10 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `mom_20` 20日动量 | `adj_close / adj_close.shift(20) - 1` | 月度动量，反映过去约1个月价格趋势。 | `adj_close` | 20 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `ma5_ma20` 短长均线强弱 | `rolling_mean(adj_close,5) / rolling_mean(adj_close,20) - 1` | 短均线相对长均线强弱，刻画趋势状态。 | `adj_close` | 20 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `close_ma20` 价格偏离20日均线 | `adj_close / rolling_mean(adj_close,20) - 1` | 收盘价相对20日均线偏离，衡量趋势或过热程度。 | `adj_close` | 20 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `high_120_ratio` 距120日高点 | `adj_close / rolling_max(adj_close,120) - 1` | 价格距离120日高点的位置，衡量长期强势或回撤幅度。 | `adj_close` | 120 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |

## reversal

| 因子 | 公式 | 经济含义 | 依赖字段 | 回看/最低样本 | 高值预期 | 可能失效场景 | Demo |
|---|---|---|---|---:|---|---|---|
| `rev_5` 5日反转 | `-mom_5` | 短期反转，近期涨幅过高后可能均值回归。 | `adj_close` | 5 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `rev_20` 20日反转 | `-mom_20` | 月度反转，捕捉阶段性过度涨跌后的修复。 | `adj_close` | 20 | higher_better | adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |

## volatility

| 因子 | 公式 | 经济含义 | 依赖字段 | 回看/最低样本 | 高值预期 | 可能失效场景 | Demo |
|---|---|---|---|---:|---|---|---|
| `neg_vol_10` 负10日波动率 | `-rolling_std(ret_1d,10)` | 低波动偏好，惩罚短期收益波动较高的股票。 | `ret_1d` | 10 | higher_better | ret_1d 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `neg_vol_20` 负20日波动率 | `-rolling_std(ret_1d,20)` | 月度低波动特征，波动越低因子值越高。 | `ret_1d` | 20 | higher_better | ret_1d 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `neg_vol_60` 负60日波动率 | `-rolling_std(ret_1d,60)` | 季度低波动特征，规避高风险股票。 | `ret_1d` | 60 | higher_better | ret_1d 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `neg_range_20` 负20日振幅 | `-rolling_mean((adj_high-adj_low)/adj_close,20)` | 低振幅偏好，日内波动越小因子值越高。 | `adj_high, adj_low, adj_close` | 20 | higher_better | adj_high、adj_low、adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `neg_atr_14` 负ATR14 | `-ATR14 / adj_close` | 低真实波幅偏好，结合跳空风险衡量波动。 | `adj_high, adj_low, adj_close` | 14 | higher_better | adj_high、adj_low、adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `neg_maxret_20` 负20日最大收益 | `-rolling_max(ret_1d,20)` | 惩罚极端单日上涨，刻画 lottery-like 风险暴露。 | `ret_1d` | 20 | higher_better | ret_1d 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `minret_20` 20日最小收益 | `rolling_min(ret_1d,20)` | 过去20日最差收益，反映下行尾部风险。 | `ret_1d` | 20 | higher_better | ret_1d 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `ret_skew_20` 20日收益偏度 | `rolling_skew(ret_1d,20)` | 收益分布偏度，衡量不对称收益形态。 | `ret_1d` | 20 | unknown | ret_1d 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `neg_ret_kurt_20` 负20日收益峰度 | `-rolling_kurt(ret_1d,20)` | 惩罚尖峰厚尾收益分布，偏好尾部风险较低股票。 | `ret_1d` | 20 | higher_better | ret_1d 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |

## liquidity

| 因子 | 公式 | 经济含义 | 依赖字段 | 回看/最低样本 | 高值预期 | 可能失效场景 | Demo |
|---|---|---|---|---:|---|---|---|
| `vol_ratio_5_20` 5/20日成交量比 | `rolling_mean(volume,5) / rolling_mean(volume,20) - 1` | 近期成交量相对月均量放大程度，反映资金关注度变化。 | `volume` | 20 | unknown | volume 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `amount_ratio_5_20` 5/20日成交额比 | `rolling_mean(amount,5) / rolling_mean(amount,20) - 1` | 近期成交额相对月均成交额变化，衡量交易活跃度。 | `amount` | 20 | unknown | amount 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `neg_turnover_20` 负20日换手率 | `-rolling_mean(turnover,20)` | 低换手偏好，规避交易过热或短炒股票。 | `turnover` | 20 | higher_better | turnover 缺失、分母为零或历史窗口不足时输出 NaN。 | 否 |
| `turnover_change_5_20` 5/20日换手率变化 | `rolling_mean(turnover,5) / rolling_mean(turnover,20) - 1` | 短期换手率相对月均换手率变化，衡量活跃度冲击。 | `turnover` | 20 | unknown | turnover 缺失、分母为零或历史窗口不足时输出 NaN。 | 否 |
| `neg_turnover_std_20` 负20日换手率波动 | `-rolling_std(turnover,20)` | 换手率稳定性，偏好交易活跃度波动较小股票。 | `turnover` | 20 | higher_better | turnover 缺失、分母为零或历史窗口不足时输出 NaN。 | 否 |
| `neg_amihud_20` 负Amihud非流动性 | `-rolling_mean(abs(ret_1d) / amount,20)` | 低非流动性偏好，单位成交额带来的价格冲击越小越好。 | `ret_1d, amount` | 20 | higher_better | ret_1d、amount 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `volume_zscore_20` 20日成交量Z分数 | `(volume - rolling_mean(volume,20)) / rolling_std(volume,20)` | 成交量异常度，识别相对自身历史的放量或缩量。 | `volume` | 20 | unknown | volume 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |

## volume_price

| 因子 | 公式 | 经济含义 | 依赖字段 | 回看/最低样本 | 高值预期 | 可能失效场景 | Demo |
|---|---|---|---|---:|---|---|---|
| `ret_vol_corr_20` 收益成交量相关性 | `rolling_corr(ret_1d, volume,20)` | 收益与成交量联动，衡量上涨或下跌是否由成交确认。 | `ret_1d, volume` | 20 | unknown | ret_1d、volume 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `ret_turn_corr_20` 收益换手率相关性 | `rolling_corr(ret_1d, turnover,20)` | 收益与换手率联动，反映交易活跃变化下的价格响应。 | `ret_1d, turnover` | 20 | unknown | ret_1d、turnover 缺失、分母为零或历史窗口不足时输出 NaN。 | 否 |
| `price_vol_corr_20` 价格成交量相关性 | `rolling_corr(adj_close, volume,20)` | 价格水平与成交量关系，刻画量价配合或背离。 | `adj_close, volume` | 20 | unknown | adj_close、volume 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `vwap_deviation` 收盘价偏离VWAP | `adj_close / vwap - 1, vwap=amount/volume` | 收盘价相对日内成交均价偏离，衡量尾盘强弱。 | `adj_close, amount, volume` | 1 | higher_better | adj_close、amount、volume 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `obv_slope_20` 20日OBV斜率 | `slope(OBV over last 20 trading days)` | OBV趋势斜率，捕捉成交量确认的累积买卖压力。 | `ret_1d, volume` | 20 | higher_better | ret_1d、volume 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `volume_weighted_ret_20` 20日成交量加权收益 | `rolling_sum(ret_1d * volume,20) / rolling_sum(volume,20)` | 成交量加权收益，重视放量交易日的价格表现。 | `ret_1d, volume` | 20 | higher_better | ret_1d、volume 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |

## intraday_structure

| 因子 | 公式 | 经济含义 | 依赖字段 | 回看/最低样本 | 高值预期 | 可能失效场景 | Demo |
|---|---|---|---|---:|---|---|---|
| `intraday_ret` 日内收益 | `adj_close / adj_open - 1` | 日内收益，刻画开盘后到收盘的买卖力量。 | `adj_open, adj_close` | 1 | higher_better | adj_open、adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `overnight_gap` 隔夜跳空 | `adj_open / pre_close_adj - 1` | 隔夜跳空，反映非交易时段信息冲击。 | `adj_open, pre_close` | 1 | unknown | adj_open、pre_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `close_position` 收盘位置 | `(adj_close - adj_low) / (adj_high - adj_low)` | 收盘价在日内区间的位置，衡量尾盘强弱。 | `adj_high, adj_low, adj_close` | 1 | higher_better | adj_high、adj_low、adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `upper_shadow` 上影线 | `(adj_high - max(adj_open, adj_close)) / adj_close` | 上影线比例，反映上方抛压。 | `adj_open, adj_high, adj_close` | 1 | lower_better | adj_open、adj_high、adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `lower_shadow` 下影线 | `(min(adj_open, adj_close) - adj_low) / adj_close` | 下影线比例，反映下方承接。 | `adj_open, adj_low, adj_close` | 1 | higher_better | adj_open、adj_low、adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |
| `body_strength` K线实体强度 | `(adj_close - adj_open) / (adj_high - adj_low)` | K线实体强度，衡量日内方向性。 | `adj_open, adj_high, adj_low, adj_close` | 1 | higher_better | adj_open、adj_high、adj_low、adj_close 缺失、分母为零或历史窗口不足时输出 NaN。 | 是 |

## 中性化依赖

因子原始计算均不依赖行业或市值。`industry` 与 `market_cap` 仅用于可选的每日截面中性化；字段缺失时不改变 raw factor 公式。
