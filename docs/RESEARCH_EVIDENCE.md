# QuantFactorLab Research Evidence

This document records only results that can be traced to repository artifacts and configuration.

## Public Demo boundary

- The tracked `demo-showcase` uses fully synthetic data.
- Demo returns, RankIC, information ratios, drawdowns, and model rankings are not evidence of real-market effectiveness.
- Demo artifacts verify data contracts, factor calculation, backtesting, model evaluation, reporting, and interface integration.

## Traceability requirements

Any real-data result must identify:

- `run_id` and Git commit;
- data mode, date range, and universe;
- signal alignment and label interval;
- benchmark and transaction-cost assumptions;
- source table and reproduction command;
- audit status and unresolved warnings.

Until all relevant audit checks pass, performance outputs remain diagnostic and must not be presented as validated research conclusions.
