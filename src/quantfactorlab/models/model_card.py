"""Machine-readable and recruiter-readable model card generation."""

from __future__ import annotations

import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from quantfactorlab.config import Config, ModelResult


def _records(frame: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Convert a small metrics table into JSON-safe records."""

    if frame is None or frame.empty:
        return []
    clean = frame.replace({float("inf"): None, float("-inf"): None}).where(frame.notna(), None)
    return [{str(key): value for key, value in record.items()} for record in clean.to_dict(orient="records")]


def build_model_card(
    config: Config,
    selected_factors: Sequence[str],
    model_results: Mapping[str, ModelResult],
    prediction_metrics: pd.DataFrame,
    *,
    backtest_comparison: pd.DataFrame | None = None,
    uses_real_data: bool,
) -> tuple[Path, Path]:
    """Write MODEL_CARD.md and the run-specific JSON model card."""

    model_params = {
        "equal_weight": {"aggregation": "mean of oriented daily cross-sectional z-scores"},
        **{name: dict(result.selected_params) for name, result in model_results.items()},
    }
    nonlinear_backend = str(model_params.get("nonlinear", {}).get("backend", "unknown"))

    def package_version(name: str) -> str:
        try:
            return version(name)
        except PackageNotFoundError:
            return "not installed"

    card: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": str(config.run_id or "manual"),
        "objective": "Rank stocks by expected next-day cross-sectional excess return.",
        "models": ["equal_weight", "ridge", "nonlinear"],
        "model_versions": {"equal_weight": "1.0.0", "ridge": "1.0.0", "nonlinear": "1.0.0"},
        "input_features": list(selected_factors),
        "label": config.model_target_mode,
        "label_interval": "signal-date close to next-trading-date close",
        "research_period": {"start": config.start_date, "end": config.end_date},
        "fixed_split": {
            "train": [config.train_start, config.train_end],
            "validation": [config.valid_start, config.valid_end],
            "test": [config.test_start, config.test_end],
        },
        "split_mode": config.model_split_mode,
        "parameters": model_params,
        "random_state": config.random_state,
        "software_versions": {
            "python": platform.python_version(),
            "pandas": package_version("pandas"),
            "scikit_learn": package_version("scikit-learn"),
            "lightgbm": package_version("lightgbm"),
        },
        "leakage_controls": [
            "No random time-series shuffle.",
            "Factor selection and direction use train/validation only.",
            "Candidates are fitted on train and selected on validation only.",
            "Test labels are used only for final evaluation.",
            "Feature missing values use constant zero after daily cross-sectional preprocessing; no full-sample fitted imputer.",
            "Cross-sectional z-score and neutralization use same-date information only.",
            "Raw factors are lagged once before model input.",
        ],
        "prediction_metrics": _records(prediction_metrics),
        "backtest_metrics": _records(backtest_comparison),
        "evaluation_priority": [
            "RankIC and RankIC IR",
            "grouped out-of-sample returns",
            "turnover and cost-adjusted returns",
            "drawdown, yearly stability, coverage, and runtime",
        ],
        "known_limitations": [
            "Top-Bottom is primarily a ranking diagnostic because unconstrained A-share shorting is not generally available.",
            "Daily data cannot reproduce queue priority, intraday impact, or exact limit-move execution.",
            "Feature importance is predictive association and must not be interpreted as causality.",
            "Capacity and market impact are only approximated by turnover and basic warnings.",
            "Synthetic Demo performance is not evidence of real A-share alpha.",
        ],
        "appropriate_uses": [
            "coursework reproduction",
            "factor research",
            "pipeline demonstration",
            "out-of-sample ranking evaluation",
        ],
        "inappropriate_uses": [
            "direct live trading",
            "causal claims",
            "capacity guarantees",
            "claims based solely on synthetic Demo results",
        ],
        "fallback_behavior": {
            "preferred": "LightGBM LGBMRegressor",
            "fallback": "sklearn HistGradientBoostingRegressor",
            "actual_backend": nonlinear_backend,
        },
        "uses_real_data": uses_real_data,
        "data_statement": (
            "This run used local research data; raw data are not included in Git."
            if uses_real_data
            else "This run used fully synthetic Demo data for functional validation only."
        ),
    }
    json_path = config.project_root / "artifacts" / str(config.run_id or "manual") / "model_card.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(card, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    feature_lines = "\n".join(f"- `{feature}`" for feature in selected_factors)
    params_lines = "\n".join(f"- **{name}**: `{params}`" for name, params in model_params.items())
    markdown = f"""# QuantFactorLab Model Card

## Model objective

Rank stocks by expected next-day cross-sectional excess return. The score is evaluated as a ranking signal rather than a causal estimate or guaranteed tradable return.

## Models and fallback

- Equal-weight oriented factors, version 1.0.0.
- Ridge Regression, version 1.0.0.
- Nonlinear model, version 1.0.0. LightGBM is preferred; HistGradientBoostingRegressor is the deterministic fallback.
- Backend used for this run: `{nonlinear_backend}`.

## Inputs

{feature_lines}

Input factors are lagged once, winsorized and standardized independently within each trading-date cross section. When configured and available, industry and market-cap neutralization is also same-date only. No full-sample standardization is applied.

## Label and split

- Label: `{config.model_target_mode}` derived from T-close to T+1-close return.
- Train: {config.train_start} to {config.train_end}.
- Validation: {config.valid_start} to {config.valid_end}.
- Test: {config.test_start} to {config.test_end}.
- Optional walk-forward outputs are separate and never overwrite this fixed coursework split.

## Parameters

{params_lines}

Random seed: `{config.random_state}`.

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
- {"Local data were used, but raw licensed data are not distributed." if uses_real_data else "Only synthetic Demo data were used; no real-market conclusion can be drawn."}
"""
    docs_path = config.project_root / "docs" / "MODEL_CARD.md"
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    (json_path.parent / "model_card.md").write_text(markdown, encoding="utf-8")
    if not docs_path.exists():
        docs_path.write_text(markdown, encoding="utf-8")
    return docs_path, json_path
