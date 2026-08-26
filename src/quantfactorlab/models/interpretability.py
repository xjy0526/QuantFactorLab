"""Non-causal feature interpretation for already selected and fitted alpha models."""

from __future__ import annotations

from typing import Any, Mapping, Sequence, cast

import numpy as np
import pandas as pd

from quantfactorlab.config import Config
from quantfactorlab.models.protocol import AlphaModel


def calculate_factor_direction_stability(
    model_df: pd.DataFrame,
    factor_cols: Sequence[str],
    config: Config,
) -> pd.DataFrame:
    """Report yearly factor RankIC signs without changing fixed orientations."""

    work = model_df[["date", "model_target", *factor_cols]].copy()
    work["date"] = pd.to_datetime(work["date"])
    work["split"] = np.select(
        [
            work["date"].between(pd.Timestamp(config.train_start), pd.Timestamp(config.train_end)),
            work["date"].between(pd.Timestamp(config.valid_start), pd.Timestamp(config.valid_end)),
            work["date"].between(pd.Timestamp(config.test_start), pd.Timestamp(config.test_end)),
        ],
        ["train", "valid", "test"],
        default="outside",
    )
    work["year"] = work["date"].dt.year
    rows = []
    for (year, split), year_df in work.groupby(["year", "split"], sort=True):
        if split == "outside":
            continue
        for factor in factor_cols:
            daily = pd.Series(
                {
                    pd.Timestamp(cast(Any, date)): (
                        frame[factor].corr(frame["model_target"], method="spearman")
                        if frame[factor].nunique() > 1 and frame["model_target"].nunique() > 1
                        else np.nan
                    )
                    for date, frame in year_df.groupby("date", sort=True)
                },
                dtype=float,
            ).dropna()
            rank_ic = float(daily.mean()) if not daily.empty else np.nan
            rows.append(
                {
                    "year": int(year),
                    "split": str(split),
                    "factor": factor,
                    "rank_ic_mean": rank_ic,
                    "fixed_oriented_direction": 1,
                    "direction_consistent": bool(rank_ic >= 0) if pd.notna(rank_ic) else np.nan,
                    "used_for_selection": str(split) in {"train", "valid"},
                }
            )
    return pd.DataFrame(rows)


def calculate_yearly_feature_importance(
    models: Mapping[str, AlphaModel],
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
    max_samples_per_year: int = 2_000,
) -> pd.DataFrame:
    """Measure fixed-model yearly permutation importance without refitting."""

    rows = []
    years = pd.to_datetime(X.index.get_level_values("date")).year
    for year in sorted(set(years)):
        year_mask = years == year
        year_X = X.loc[year_mask]
        year_y = y.loc[year_mask]
        if len(year_X) > max_samples_per_year:
            sampled = year_X.sample(max_samples_per_year, random_state=random_state + int(year))
            year_X = sampled
            year_y = year_y.reindex(sampled.index)
        for model_name, model in models.items():
            base_score = model.predict(year_X)["score"].to_numpy()
            base_mse = float(np.mean(np.square(base_score - year_y.to_numpy())))
            for feature_number, feature in enumerate(year_X.columns):
                permuted = year_X.copy()
                rng = np.random.default_rng(random_state + int(year) * 1000 + feature_number)
                permuted[feature] = rng.permutation(permuted[feature].to_numpy())
                permuted_score = model.predict(permuted)["score"].to_numpy()
                permuted_mse = float(np.mean(np.square(permuted_score - year_y.to_numpy())))
                rows.append(
                    {
                        "year": int(year),
                        "model_name": model_name,
                        "feature": feature,
                        "permutation_mse_increase": permuted_mse - base_mse,
                        "sample_count": len(year_X),
                        "interpretation": "predictive association, not causality",
                    }
                )
    return pd.DataFrame(rows)


def find_high_correlation_groups(correlation: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    """Find connected components of absolute factor correlation above threshold."""

    columns = list(correlation.columns)
    adjacency: dict[str, set[str]] = {column: set() for column in columns}
    for left_index, left in enumerate(columns):
        for right in columns[left_index + 1 :]:
            value = cast(float, correlation.at[left, right])
            if pd.notna(value) and abs(float(value)) > threshold:
                adjacency[left].add(right)
                adjacency[right].add(left)
    rows = []
    visited: set[str] = set()
    group_id = 0
    for factor in columns:
        if factor in visited or not adjacency[factor]:
            continue
        group_id += 1
        stack = [factor]
        members: list[str] = []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            members.append(current)
            stack.extend(sorted(adjacency[current] - visited))
        rows.append(
            {
                "correlation_group": group_id,
                "factor_count": len(members),
                "factors": ",".join(sorted(members)),
                "threshold": threshold,
            }
        )
    return pd.DataFrame(rows, columns=["correlation_group", "factor_count", "factors", "threshold"])


def build_model_contribution_comparison(
    models: Mapping[str, AlphaModel],
    single_factor_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compare single-factor evidence with non-causal model contribution measures."""

    frames = []
    for model_name, model in models.items():
        importance = model.get_feature_importance().copy()
        importance["model_name"] = model_name
        frames.append(importance)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["original_factor_name"] = combined["feature"].str.removeprefix("oriented_")
    if single_factor_summary is not None and not single_factor_summary.empty:
        columns = [
            column
            for column in ("factor_name", "RankIC_mean", "RankIC_IR", "top_bottom_ann_return", "top_bottom_ir")
            if column in single_factor_summary.columns
        ]
        combined = combined.merge(
            single_factor_summary[columns].rename(columns={"factor_name": "original_factor_name"}),
            on="original_factor_name",
            how="left",
        )
    combined["causal_interpretation_allowed"] = False
    return combined
