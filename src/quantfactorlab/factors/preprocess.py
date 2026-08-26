"""Lagging, cross-sectional normalization, and neutralization of factors."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence, cast

import numpy as np
import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.data.preprocess import _coerce_standard_columns, _ensure_panel_index
from quantfactorlab.factors.alignment import (
    SignalAlignmentPolicy,
    apply_factor_lag_once,
    build_alignment_audit,
    write_alignment_audit,
)
from quantfactorlab.factors.registry import get_factor_registry


def _timestamp(value: object) -> pd.Timestamp:
    """Narrow a pandas group key to the Timestamp accepted by type stubs."""

    return pd.Timestamp(cast(Any, value))


@dataclass(frozen=True)
class FactorPipelineOptions:
    """Independent switches for the causal cross-sectional preprocessing stages."""

    enable_lag: bool = True
    enable_mad: bool = True
    enable_impute: bool = True
    enable_zscore: bool = True
    neutralize_industry: bool = True
    neutralize_market_cap: bool = True
    enable_direction: bool = False
    enable_extreme_check: bool = True

    @classmethod
    def from_config(cls, config: Config) -> "FactorPipelineOptions":
        """Create stage switches from runtime configuration."""

        neutralize = config.neutralize_industry_market_cap
        return cls(
            enable_lag=config.factor_enable_lag,
            enable_mad=config.factor_enable_mad,
            enable_impute=config.factor_enable_impute,
            enable_zscore=config.factor_enable_zscore,
            neutralize_industry=neutralize and config.factor_neutralize_industry,
            neutralize_market_cap=neutralize and config.factor_neutralize_market_cap,
            enable_extreme_check=config.factor_enable_extreme_check,
        )


def lag_factors_for_prediction(factors: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Lag all factor values by one trading day per stock.

    Inputs:
        factors: Raw factor panel indexed by (date, symbol).
        config: factor_lag_days, normally 1.

    Outputs:
        Feature panel indexed by prediction/return date. For date T+1, values
        come from factors computed no later than date T.
    """

    logger = logging.getLogger("alpha_coursework")
    panel = _ensure_panel_index(factors)
    if isinstance(panel, pd.Series):
        panel = panel.to_frame()

    policy = SignalAlignmentPolicy.from_config(config)
    lagged = apply_factor_lag_once(panel, list(panel.columns), policy)
    logger.info(
        "Lagged raw factors by %s trading day(s). Effective factor at date=t uses raw factor from t-%s.",
        config.factor_lag_days,
        config.factor_lag_days,
    )
    return lagged


def winsorize_cross_section(features: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Winsorize factors by trading-date cross section.

    Inputs:
        features: Lagged factor panel indexed by (date, symbol).
        config: winsor_lower and winsor_upper quantiles.

    Outputs:
        Winsorized factor panel with same shape and index.
    """

    panel = _ensure_panel_index(features)
    if isinstance(panel, pd.Series):
        panel = panel.to_frame()

    output = panel.replace([np.inf, -np.inf], np.nan).copy()
    min_count = config.min_factor_cross_section_count
    warning_rows: list[dict[str, Any]] = []

    for date, idx in output.groupby(level="date", sort=True).indices.items():
        for column in output.columns:
            values = output.iloc[idx][column]
            valid_count = int(values.notna().sum())
            if valid_count < min_count:
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                warning_rows.append(
                    {
                        "date": date,
                        "factor": column,
                        "stage": "mad_winsorize",
                        "valid_count": valid_count,
                        "message": f"valid samples fewer than {min_count}",
                    }
                )
                continue

            median = values.median()
            mad = (values - median).abs().median()
            if not np.isfinite(median) or not np.isfinite(mad):
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                continue
            lower = median - 5.0 * mad
            upper = median + 5.0 * mad
            output.iloc[idx, output.columns.get_loc(column)] = values.clip(lower, upper).to_numpy()

    if warning_rows:
        logging.getLogger("alpha_coursework").warning(
            "MAD winsorization skipped %s date-factor slices due to valid samples < %s.",
            len(warning_rows),
            min_count,
        )
    return output


def standardize_cross_section(features: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Z-score factors by trading-date cross section.

    Inputs:
        features: Winsorized factor panel indexed by (date, symbol).
        config: Minimum cross-section count.

    Outputs:
        Standardized factor panel with mean approximately 0 and std 1 per date.
    """

    panel = _ensure_panel_index(features)
    if isinstance(panel, pd.Series):
        panel = panel.to_frame()

    output = panel.replace([np.inf, -np.inf], np.nan).copy()
    min_count = config.min_factor_cross_section_count

    for date, idx in output.groupby(level="date", sort=True).indices.items():
        for column in output.columns:
            values = output.iloc[idx][column]
            valid_count = int(values.notna().sum())
            if valid_count < min_count:
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                continue

            median = values.median()
            filled = values.fillna(median)
            mean = filled.mean()
            std = filled.std(ddof=0)
            if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
                output.iloc[idx, output.columns.get_loc(column)] = np.nan
                continue
            output.iloc[idx, output.columns.get_loc(column)] = ((filled - mean) / std).to_numpy()

    return output


def _mad_fill_zscore_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """MAD clip, median-fill, and z-score raw/effective factors by date."""

    output = df.copy()
    output[list(factor_cols)] = output[list(factor_cols)].replace([np.inf, -np.inf], np.nan)
    min_count = config.min_factor_cross_section_count
    warning_rows: list[dict[str, Any]] = []

    for date, idx in output.groupby("date", sort=True).indices.items():
        for factor in factor_cols:
            values = output.loc[idx, factor].astype(float)
            valid_count = int(values.notna().sum())

            if valid_count < min_count:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "mad_fill_zscore",
                        "valid_count": valid_count,
                        "message": f"valid samples fewer than {min_count}; set to NaN",
                    }
                )
                continue

            median = values.median()
            mad = (values - median).abs().median()
            if not np.isfinite(median) or not np.isfinite(mad):
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "mad_fill_zscore",
                        "valid_count": valid_count,
                        "message": "median or MAD is not finite; set to NaN",
                    }
                )
                continue

            lower = median - 5.0 * mad
            upper = median + 5.0 * mad
            clipped = values.clip(lower, upper)
            fill_value = clipped.median()
            if not np.isfinite(fill_value):
                fill_value = median
            filled = clipped.fillna(fill_value)
            mean = filled.mean()
            std = filled.std(ddof=0)

            if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "mad_fill_zscore",
                        "valid_count": valid_count,
                        "message": "cross-sectional standard deviation is zero or invalid; set to NaN",
                    }
                )
                continue

            output.loc[idx, factor] = ((filled - mean) / std).to_numpy()

    return output, warning_rows


def mad_clip_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply legacy median +/- five-MAD clipping independently by date."""

    output = df.copy()
    warnings_out: list[dict[str, Any]] = []
    for date, idx in output.groupby("date", sort=True).indices.items():
        for factor in factor_cols:
            values = output.loc[idx, factor].astype(float)
            valid_count = int(values.notna().sum())
            if valid_count < config.min_factor_cross_section_count:
                output.loc[idx, factor] = np.nan
                warnings_out.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "mad_clip",
                        "valid_count": valid_count,
                        "message": f"valid samples fewer than {config.min_factor_cross_section_count}; set to NaN",
                    }
                )
                continue
            median = values.median()
            mad = (values - median).abs().median()
            if not np.isfinite(median) or not np.isfinite(mad):
                output.loc[idx, factor] = np.nan
                warnings_out.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "mad_clip",
                        "valid_count": valid_count,
                        "message": "median or MAD is not finite; set to NaN",
                    }
                )
                continue
            output.loc[idx, factor] = values.clip(median - 5.0 * mad, median + 5.0 * mad).to_numpy()
    return output, warnings_out


def fill_missing_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fill factor NaNs with the same-date cross-sectional median."""

    output = df.copy()
    warnings_out: list[dict[str, Any]] = []
    for date, idx in output.groupby("date", sort=True).indices.items():
        for factor in factor_cols:
            values = output.loc[idx, factor].astype(float)
            valid_count = int(values.notna().sum())
            if valid_count < config.min_factor_cross_section_count:
                output.loc[idx, factor] = np.nan
                warnings_out.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "median_fill",
                        "valid_count": valid_count,
                        "message": f"valid samples fewer than {config.min_factor_cross_section_count}; set to NaN",
                    }
                )
                continue
            median = values.median()
            if not np.isfinite(median):
                output.loc[idx, factor] = np.nan
                warnings_out.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "median_fill",
                        "valid_count": valid_count,
                        "message": "median is not finite; set to NaN",
                    }
                )
                continue
            output.loc[idx, factor] = values.fillna(median).to_numpy()
    return output, warnings_out


def zscore_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
    stage: str = "cross_section_zscore",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Standardize each date-factor slice using only that date's observations."""

    output = df.copy()
    warnings_out: list[dict[str, Any]] = []
    for date, idx in output.groupby("date", sort=True).indices.items():
        for factor in factor_cols:
            values = output.loc[idx, factor].astype(float)
            valid = values.notna()
            valid_count = int(valid.sum())
            if valid_count < config.min_factor_cross_section_count:
                output.loc[idx, factor] = np.nan
                warnings_out.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": stage,
                        "valid_count": valid_count,
                        "message": f"valid samples fewer than {config.min_factor_cross_section_count}; set to NaN",
                    }
                )
                continue
            mean = values.loc[valid].mean()
            std = values.loc[valid].std(ddof=0)
            if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
                output.loc[idx, factor] = np.nan
                warnings_out.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": stage,
                        "valid_count": valid_count,
                        "message": "standard deviation is zero or invalid; set to NaN",
                    }
                )
                continue
            output.loc[idx[valid.to_numpy()], factor] = ((values.loc[valid] - mean) / std).to_numpy()
    return output, warnings_out


def _neutralize_factors_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
    include_industry: bool = True,
    include_market_cap: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Neutralize factors against enabled same-date industry/cap controls."""

    output = df.copy()
    warning_rows: list[dict[str, Any]] = []
    min_count = config.min_factor_cross_section_count

    for date, idx in output.groupby("date", sort=True).indices.items():
        date_slice = output.loc[idx]
        controls: list[pd.Series | pd.DataFrame] = [pd.Series(1.0, index=date_slice.index, name="const")]
        if include_market_cap:
            log_cap = date_slice["log_market_cap"].astype(float).replace([np.inf, -np.inf], np.nan)
            finite_cap_count = int(np.isfinite(log_cap).sum())
            if finite_cap_count < min_count:
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": "__all__",
                        "stage": "neutralize_market_cap",
                        "valid_count": finite_cap_count,
                        "message": f"finite log_market_cap samples fewer than {min_count}; keep z-scored factors",
                    }
                )
                continue
            cap = log_cap.fillna(log_cap.median())
            cap_std = cap.std(ddof=0)
            cap = (
                (cap - cap.mean()) / cap_std
                if np.isfinite(cap_std) and cap_std > 0
                else pd.Series(0.0, index=cap.index)
            )
            controls.append(cap.rename("log_market_cap"))
        if include_industry:
            industry = date_slice["industry"].astype("string").fillna("UNKNOWN")
            controls.append(pd.get_dummies(industry, prefix="ind", drop_first=True, dtype=float))
        design = pd.concat(controls, axis=1)

        X = design.to_numpy(dtype=float)
        if X.shape[0] < min_count or X.shape[0] <= X.shape[1]:
            warning_rows.append(
                {
                    "date": _timestamp(date),
                    "factor": "__all__",
                    "stage": "neutralize",
                    "valid_count": int(X.shape[0]),
                    "message": "regression design has too few rows relative to controls; keep z-scored factors",
                }
            )
            continue

        for factor in factor_cols:
            y = date_slice[factor].astype(float)
            valid = np.isfinite(y.to_numpy()) & np.isfinite(X).all(axis=1)
            valid_count = int(valid.sum())
            if valid_count < min_count or valid_count <= X.shape[1]:
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": valid_count,
                        "message": "valid regression samples too few; keep z-scored factor",
                    }
                )
                continue

            X_valid = X[valid]
            y_valid = y.to_numpy(dtype=float)[valid]
            try:
                beta, *_ = np.linalg.lstsq(X_valid, y_valid, rcond=None)
            except np.linalg.LinAlgError as exc:
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": valid_count,
                        "message": f"lstsq failed: {exc}; keep z-scored factor",
                    }
                )
                continue

            if not np.isfinite(beta).all():
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": valid_count,
                        "message": "non-finite regression coefficient; keep z-scored factor",
                    }
                )
                continue

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                predicted = X_valid @ beta
                residual = y_valid - predicted
            finite_residual = np.isfinite(residual)
            finite_residual_count = int(finite_residual.sum())
            if finite_residual_count < min_count:
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": finite_residual_count,
                        "message": "finite residual samples too few; keep z-scored factor",
                    }
                )
                continue
            if finite_residual_count < valid_count:
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "neutralize",
                        "valid_count": finite_residual_count,
                        "message": "some non-finite residuals ignored during neutralization",
                    }
                )

            target_index = date_slice.index[valid][finite_residual]
            output.loc[target_index, factor] = residual[finite_residual]

    return output, warning_rows


def post_neutralize_zscore_by_date(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Median-fill and z-score neutralized residual factors by date."""

    output = df.copy()
    output[list(factor_cols)] = output[list(factor_cols)].replace([np.inf, -np.inf], np.nan)
    min_count = config.min_factor_cross_section_count
    warning_rows: list[dict[str, Any]] = []

    for date, idx in output.groupby("date", sort=True).indices.items():
        for factor in factor_cols:
            values = output.loc[idx, factor].astype(float)
            valid_count = int(values.notna().sum())

            if valid_count < min_count:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "post_neutralize_zscore",
                        "valid_count": valid_count,
                        "message": f"valid neutralized samples fewer than {min_count}; set to NaN",
                    }
                )
                continue

            median = values.median()
            if not np.isfinite(median):
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "post_neutralize_zscore",
                        "valid_count": valid_count,
                        "message": "neutralized median is not finite; set to NaN",
                    }
                )
                continue

            filled = values.fillna(median)
            mean = filled.mean()
            std = filled.std(ddof=0)
            if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
                output.loc[idx, factor] = np.nan
                warning_rows.append(
                    {
                        "date": _timestamp(date),
                        "factor": factor,
                        "stage": "post_neutralize_zscore",
                        "valid_count": valid_count,
                        "message": "neutralized residual standard deviation is zero or invalid; set to NaN",
                    }
                )
                continue

            output.loc[idx, factor] = ((filled - mean) / std).to_numpy()

    return output, warning_rows


def _factor_stage_stats(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    stage: str,
) -> list[dict[str, Any]]:
    """Summarize each stage without pooling dates for transformation."""

    rows: list[dict[str, Any]] = []
    for factor in factor_cols:
        values = pd.to_numeric(df[factor], errors="coerce")
        array = values.to_numpy(dtype=float)
        finite = array[np.isfinite(array)]
        rows.append(
            {
                "stage": stage,
                "factor": factor,
                "rows": int(len(values)),
                "non_null_count": int(values.notna().sum()),
                "nan_count": int(values.isna().sum()),
                "infinite_count": int(np.isinf(array).sum()),
                "mean": float(finite.mean()) if finite.size else np.nan,
                "std": float(finite.std()) if finite.size else np.nan,
                "max_abs": float(np.abs(finite).max()) if finite.size else np.nan,
            }
        )
    return rows


class FactorPreprocessPipeline:
    """Causal, configurable sequence of legacy-equivalent factor transforms."""

    def __init__(self, options: FactorPipelineOptions | None = None) -> None:
        self.options = options or FactorPipelineOptions()

    def run(
        self,
        raw_factor_df: pd.DataFrame,
        factor_cols: Sequence[str],
        config: Config,
        directions: dict[str, int] | None = None,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
        """Run enabled stages and return processed data, warnings, and stage stats."""

        logger = logging.getLogger("alpha_coursework")
        processed = _coerce_standard_columns(raw_factor_df.copy())
        processed = processed.sort_values(["code", "date"]).reset_index(drop=True)
        cols = list(factor_cols)
        processed[cols] = processed[cols].replace([np.inf, -np.inf], np.nan)
        warning_rows: list[dict[str, Any]] = []
        stats = _factor_stage_stats(processed, cols, "raw")

        if self.options.enable_lag:
            policy = SignalAlignmentPolicy.from_config(config)
            effective = apply_factor_lag_once(processed, cols, policy)
            audit = build_alignment_audit(processed, effective, cols, policy)
            write_alignment_audit(audit, config)
            processed = effective
            logger.info(
                "Applied the unique factor lag stage: %s trading day(s); alignment audit rows=%s.",
                policy.factor_lag_days,
                len(audit),
            )
            stats.extend(_factor_stage_stats(processed, cols, "lag"))
        else:
            logger.warning(
                "Factor lag stage is disabled; output is diagnostic and must not enter predictive backtests."
            )

        if "market_cap" in processed.columns:
            cap = processed["market_cap"].astype(float)
            processed["log_market_cap"] = np.where(cap > 0, np.log(cap), np.nan)

        if self.options.enable_mad:
            processed, stage_warnings = mad_clip_by_date(processed, cols, config)
            warning_rows.extend(stage_warnings)
            stats.extend(_factor_stage_stats(processed, cols, "mad_clip"))
        if self.options.enable_impute:
            processed, stage_warnings = fill_missing_by_date(processed, cols, config)
            warning_rows.extend(stage_warnings)
            stats.extend(_factor_stage_stats(processed, cols, "median_fill"))
        if self.options.enable_zscore:
            processed, stage_warnings = zscore_by_date(processed, cols, config)
            warning_rows.extend(stage_warnings)
            stats.extend(_factor_stage_stats(processed, cols, "cross_section_zscore"))

        requested_industry = self.options.neutralize_industry
        requested_cap = self.options.neutralize_market_cap
        industry_available = "industry" in processed.columns
        cap_available = "log_market_cap" in processed.columns
        if requested_industry and requested_cap and not (industry_available and cap_available):
            use_industry = use_cap = False
        else:
            use_industry = requested_industry and industry_available
            use_cap = requested_cap and cap_available

        if use_industry or use_cap:
            logger.info("Neutralizing factors by date: industry=%s, market_cap=%s.", use_industry, use_cap)
            processed, stage_warnings = _neutralize_factors_by_date(
                processed,
                cols,
                config,
                include_industry=use_industry,
                include_market_cap=use_cap,
            )
            warning_rows.extend(stage_warnings)
            stats.extend(_factor_stage_stats(processed, cols, "neutralize"))
            if self.options.enable_zscore:
                processed, stage_warnings = post_neutralize_zscore_by_date(processed, cols, config)
                warning_rows.extend(stage_warnings)
                stats.extend(_factor_stage_stats(processed, cols, "post_neutralize_zscore"))
        else:
            logger.info(
                "Neutralization skipped; requested industry/cap=%s/%s, available=%s/%s.",
                requested_industry,
                requested_cap,
                industry_available,
                cap_available,
            )

        if self.options.enable_direction:
            if directions is None:
                raise ValueError("方向统一已启用，但未提供仅由训练/验证阶段确定的 directions。")
            for factor in cols:
                processed[factor] = processed[factor] * int(directions.get(factor, 1))
            stats.extend(_factor_stage_stats(processed, cols, "direction"))

        processed[cols] = processed[cols].replace([np.inf, -np.inf], np.nan)
        if self.options.enable_extreme_check:
            issues = get_factor_registry().inspect_values(
                processed,
                cols,
                extreme_abs_threshold=config.factor_extreme_abs_threshold,
            )
            for row in issues.loc[issues["extreme_count"].gt(0)].to_dict(orient="records"):
                warning_rows.append(
                    {
                        "date": pd.NaT,
                        "factor": row["factor_name"],
                        "stage": "extreme_check",
                        "valid_count": row["non_null_count"],
                        "message": f"{row['extreme_count']} values exceed abs threshold {config.factor_extreme_abs_threshold}",
                    }
                )
            stats.extend(_factor_stage_stats(processed, cols, "final"))
        return processed, warning_rows, stats


def preprocess_factors(
    raw_factor_df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare factors for IC, backtest, and model training.

    Inputs:
        raw_factor_df:
            DataFrame containing date, code, and raw factor columns.
        factor_cols:
            Raw factor column names to shift and preprocess.
        config:
            Factor lag, cross-sectional minimum sample, and output paths.

    Outputs:
        processed_df:
            DataFrame with effective, MAD-clipped, median-filled, z-scored, and
            optionally neutralized factor columns. Factor column names are kept.
        processed_factor_cols:
            Factor columns that were processed.
    """

    logger = logging.getLogger("alpha_coursework")
    if not factor_cols:
        raise ValueError("factor_cols 为空，无法进行因子预处理。")

    missing_base = [column for column in ("date", "code") if column not in raw_factor_df.columns]
    if missing_base:
        raise ValueError(f"raw_factor_df 缺少必要列: {missing_base}")

    missing_factors = [factor for factor in factor_cols if factor not in raw_factor_df.columns]
    if missing_factors:
        raise ValueError(f"raw_factor_df 缺少以下 raw factor 列: {missing_factors[:20]}")

    processed_factor_cols = list(dict.fromkeys(factor_cols))
    pipeline = FactorPreprocessPipeline(FactorPipelineOptions.from_config(config))
    processed, warning_rows, stage_stats = pipeline.run(
        raw_factor_df,
        processed_factor_cols,
        config,
    )

    stats_path = config.tables_dir / "factor_preprocess_stage_stats.csv"
    pd.DataFrame(stage_stats).to_csv(stats_path, index=False, encoding="utf-8-sig")

    warning_path = config.tables_dir / "factor_preprocess_warnings.csv"
    if warning_rows:
        warning_df = pd.DataFrame(warning_rows)
        warning_df.to_csv(warning_path, index=False, encoding="utf-8-sig")
        counts = warning_df.groupby(["stage", "factor"], dropna=False).size()
        summary = pd.DataFrame(
            {
                "stage": counts.index.get_level_values("stage"),
                "factor": counts.index.get_level_values("factor"),
                "n_events": counts.to_numpy(),
            }
        )
        logger.warning(
            "Factor preprocessing recorded %s warning events; details saved to %s; first summary rows: %s",
            len(warning_rows),
            warning_path,
            summary.head(10).to_dict(orient="records"),
        )
    else:
        pd.DataFrame(columns=["date", "factor", "stage", "valid_count", "message"]).to_csv(
            warning_path,
            index=False,
            encoding="utf-8-sig",
        )
        logger.info("Factor preprocessing completed with no low-sample or neutralization warnings.")

    processed_path = config.tables_dir / "factors_processed.parquet"
    processed.to_parquet(processed_path, index=False)
    non_null_ratio = processed[processed_factor_cols].notna().mean().mean()
    logger.info(
        "Processed factors saved to %s. shape=%s, factor_count=%s, average_non_null_ratio=%.4f",
        processed_path,
        processed.shape,
        len(processed_factor_cols),
        float(non_null_ratio) if np.isfinite(non_null_ratio) else np.nan,
    )
    return processed, processed_factor_cols
