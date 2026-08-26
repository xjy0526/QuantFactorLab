# QuantFactorLab 数据契约

## 主行情必需字段

| 字段 | 类型 | 单位 | 允许为空 | 说明 |
|---|---|---|---|---|
| `date` | `datetime64[ns]` | 上海时区交易日 | 否 | 内部保存为不带时区的自然日 |
| `code` | `string` | 证券标识 | 否 | 去空格并转大写；纯数字代码左补零至 6 位 |
| `open/high/low/close` | `float64` | 元/股 | 否 | 输入为未复权价格 |
| `volume` | `float64` | 股 | 否 | 停牌日可以为 0 |
| `amount` | `float64` | 元 | 否 | 停牌日可以为 0 |

缺少任一必需字段、字段无法转换，或日频数据存在重复 `date/code` 键时终止运行。重复记录不会按文件顺序静默保留。

## 可选字段与降级

`adj_factor`、`market_cap`、`industry`、`is_st`、`is_suspended`、`list_date`、`limit_up`、`limit_down`、`announcement_date` 和 `effective_date` 均为可选字段。缺失时采用以下公开规则：

- 缺少复权因子时，复权价格等于原始价格。
- 缺少行业或市值时，跳过对应中性化；缺少市值时也跳过剔小盘检验。
- 缺少 ST、停牌或上市日期时，不执行对应过滤并写入 warning。
- 缺少涨跌停价时，以日收益阈值近似识别并写入 warning。

## 时点与防泄漏规则

- 行业记录以 `max(announcement_date, effective_date)` 作为可用日期，并按股票执行 backward `merge_asof`。
- 市值使用交易日前最近一条记录，禁止同日收盘市值进入同日信号处理。
- 静态股票信息只合并 `list_date/name`；没有时点字段的静态 `is_st` 不回填历史。
- raw factor 在股票内部统一滞后一个交易日；日期 T 的有效因子来自 T-1，标签为 T 至 T+1 收益。
- 不根据研究期末是否仍上市删除股票，尾部缺失不会触发事后存续筛选。

代码中的机器可读定义位于 `src/quantfactorlab/data/schema.py`，字段别名和歧义处理位于 `src/quantfactorlab/data/mapping.py`。
