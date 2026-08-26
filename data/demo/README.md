# Synthetic Demo Data

本目录数据由 `scripts/generate_synthetic_market.py` 使用固定随机种子完全合成，仅用于验证数据读取、因子计算、回测、模型和报告流程。

它不是真实 A 股行情，不包含受版权或授权限制的数据，也不能用于陈述真实市场投资收益。文件中的证券代码、价格、行业、停牌、ST、新股和涨跌停记录均为虚构。

重新生成：

```bash
python scripts/generate_synthetic_market.py
```
