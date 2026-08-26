# 使用真实数据运行 QuantFactorLab

本仓库不分发原始 A 股行情、授权数据库导出文件或访问 Token。真实研究需由使用者准备有权使用的本地数据。

## 必需字段

日频主行情至少包含 `date`、`code`、`open`、`high`、`low`、`close`、`volume`、`amount`。日期按中国交易日解释且不附加时区；股票代码统一转为字符串。`date/code` 必须唯一。

建议提供 `pre_close`、`adj_factor`、`market_cap`、`industry`、`is_st`、`is_suspended`、`list_date`、`limit_up`、`limit_down`。缺少复权因子、上市日期、ST、停牌或涨跌停字段时，程序会降级并在数据质量、结果审计和报告中保留限制说明。

## 推荐目录

```text
<LOCAL_DATA_ROOT>/
├── 日行情/
├── 股票市值/
├── 股票行业分类/
└── 股票基本信息/       # 可选
```

分钟数据不进入默认主研究。行业记录应提供公告日或生效日；市值记录应提供交易日期，以便 backward point-in-time 合并。

## 安装与运行

```bash
python -m pip install -r requirements.txt
python code.py --data-dir "<LOCAL_DATA_ROOT>" --strict-data-range \
  --backtest-mode realistic --commission-bps 5 --slippage-bps 5 \
  --stamp-duty-bps 10 --rebalance-frequency daily
```

运行前程序先生成数据字典，随后完整读取真实日行情。Tushare 默认关闭；只有数据使用者明确拥有权限并显式传入 `--auto-download-tushare` 时才允许作为补数工具。

## 结果边界

每次运行写入 `artifacts/<run_id>/`。只有 `manifest.json` 中 `is_real_data=true`、`completed_full_run=true`，且结果审计没有未解释异常时，表现数字才可进入研究结论或简历。Demo 数据仅用于工程 smoke test。
