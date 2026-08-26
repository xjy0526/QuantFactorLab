# QuantFactorLab Model Card

## Model objective

Rank stocks by expected next-day cross-sectional excess return. The score is evaluated as a ranking signal rather than a causal estimate or guaranteed tradable return.

## Models and fallback

- Equal-weight oriented factors, version 1.0.0.
- Ridge Regression, version 1.0.0.
- Nonlinear model, version 1.0.0. LightGBM is preferred; HistGradientBoostingRegressor is the deterministic fallback.
- Backend used for this run: `lightgbm`.

## Inputs

- `oriented_body_strength`
- `oriented_mom_10`
- `oriented_neg_atr_14`
- `oriented_high_120_ratio`
- `oriented_obv_slope_20`
- `oriented_mom_5`
- `oriented_volume_zscore_20`
- `oriented_neg_ret_kurt_20`
- `oriented_lower_shadow`
- `oriented_vol_ratio_5_20`
- `oriented_neg_maxret_20`
- `oriented_neg_amihud_20`
- `oriented_overnight_gap`
- `oriented_mom_20`
- `oriented_price_vol_corr_20`

Input factors are lagged once, winsorized and standardized independently within each trading-date cross section. When configured and available, industry and market-cap neutralization is also same-date only. No full-sample standardization is applied.

## Label and split

- Label: `excess_return` derived from T-close to T+1-close return.
- Train: 2017-01-02 to 2017-10-31.
- Validation: 2017-11-01 to 2018-01-31.
- Test: 2018-02-01 to 2018-05-18.
- Optional walk-forward outputs are separate and never overwrite this fixed coursework split.

## Parameters

- **equal_weight**: `{'aggregation': 'mean of oriented daily cross-sectional z-scores'}`
- **ridge**: `{'alpha': 0.1}`
- **nonlinear**: `{'backend': 'lightgbm', 'max_iter': 20, 'learning_rate': 0.05, 'max_leaf_nodes': 15}`

Random seed: `20260826`.

## Leakage controls

1. Time is never randomly shuffled.
2. Factor screening and orientation use train/validation evidence only.
3. Hyperparameters are selected on validation metrics only.
4. Test labels enter final evaluation only and do not enter fit or parameter selection.
5. Missing factors use constant zero after same-date preprocessing; no test-fitted imputer or scaler is used.
6. The raw factor lag is applied exactly once before modeling.

## Evaluation

Primary evaluation uses RankIC, RankIC IR, 20-group returns, Top-Bottom return and IR, maximum drawdown, turnover, cost-adjusted return, yearly stability, prediction coverage and runtime. MSE is retained as a diagnostic for regressors but is not the primary model-comparison criterion.

## Interpretation boundary

Ridge coefficients and nonlinear feature importance describe predictive association under this sample and model. They do not establish economic causality. Test-year importance is computed on a frozen model and is not used to refit or select factors.

## Limitations and use

- Appropriate for coursework reproduction, research diagnostics and pipeline demonstration.
- Not appropriate as a direct live-trading recommendation, causal analysis or capacity guarantee.
- Top-Bottom is mainly a ranking diagnostic because A-share individual-stock shorting is constrained.
- Daily data do not model queue priority, exact market impact or intraday execution.
- Only synthetic Demo data were used; no real-market conclusion can be drawn.
