# Signal Alignment Policy

## 默认时序

QuantFactorLab 当前只有一种兼容基线的信号对齐口径：

| 阶段 | 日期 |
|---|---|
| 原始行情观测 | T-1 收盘后 |
| raw factor 计算 | T-1 收盘后 |
| 信息可用 | T-1 收盘后 |
| 有效信号截面 | T |
| 模拟下单日期 | T |
| 收益标签 | T 收盘至 T+1 收盘 |

实现位于 `src/quantfactorlab/factors/alignment.py`。`apply_factor_lag_once` 会在股票内执行一次 `shift(1)`，并在同一 DataFrame 再次调用时抛出重复滞后错误。主流程唯一调用位置位于 `FactorPreprocessPipeline` 的 `lag` 阶段。

## shift 审计

项目内其他 shift 均不属于第二次因子生效滞后：

- `factors/core.py` 中的 shift 用于动量、ATR 前收盘等 raw factor 公式。
- `data/preprocess.py` 与 `evaluation/labels.py` 中的负向 shift 用于构造未来收益标签。
- `data/preprocess.py` 中的正向 shift 用于缺少 `pre_close` 时补前收盘价。
- `data/loader.py` 中的 shift 用于把同日收盘市值转为下一交易日可用市值。
- `lag_factors_for_prediction` 是公共辅助入口，与主 Pipeline 共用同一重复滞后守卫，但主流程不会额外调用它。

审计未发现基线主流程存在重复因子 shift 或标签错位，因此没有创建 `corrected` 模式，也没有改变默认研究口径。

每次运行会输出 `output/tables/alignment_audit.csv`，其中展示少量股票的 raw factor 日期、信息可用日期、信号/下单日期、标签起止日期以及 raw/effective 数值匹配结果。
