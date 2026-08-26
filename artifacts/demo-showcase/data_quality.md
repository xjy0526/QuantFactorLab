# Data Quality Report

- Run ID: `demo-showcase`
- Source: `synthetic_demo`
- Files: 4
- Records: 28,363
- Stocks: 80
- Date range: 2017-01-02 to 2018-05-18
- Duplicate date/code keys: 0
- Invalid prices: 0
- OHLC logic errors: 0
- Invalid volume / amount: 109 / 109
- Industry / market-cap coverage: 100.00% / 99.72%

## Filter Attrition

| Step | Before | After | Removed |
|---|---:|---:|---:|
| valid_price | 28363 | 28363 | 0 |
| valid_volume | 28363 | 28254 | 109 |
| valid_amount | 28254 | 28254 | 0 |
| exclude_suspended | 28254 | 28254 | 0 |
| exclude_st | 28254 | 28146 | 108 |
| exclude_new_stock | 28146 | 27802 | 344 |

Missing rates are available in the JSON and CSV outputs.
