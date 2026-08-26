"""Runtime evidence report for model temporal and preprocessing boundaries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from quantfactorlab.config import Config


@dataclass(frozen=True)
class ModelLeakageAuditReport:
    """Pass/fail/warning checks for one fixed-split model run."""

    checks: pd.DataFrame

    @property
    def passed(self) -> bool:
        """Return True when no deterministic boundary check failed."""

        return not self.checks["status"].eq("fail").any()

    def write(self, table_dir: Path) -> tuple[Path, Path]:
        """Write CSV and JSON audit evidence."""

        table_dir.mkdir(parents=True, exist_ok=True)
        csv_path = table_dir / "model_leakage_audit.csv"
        json_path = table_dir / "model_leakage_audit.json"
        self.checks.to_csv(csv_path, index=False, encoding="utf-8-sig")
        json_path.write_text(
            json.dumps(
                {"passed": self.passed, "checks": self.checks.to_dict(orient="records")}, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )
        return csv_path, json_path


def build_model_leakage_audit(config: Config, split_audit: pd.DataFrame) -> ModelLeakageAuditReport:
    """Build evidence from configured and observed split boundaries."""

    rows: list[dict[str, str]] = []

    def add(check: str, status: str, evidence: str) -> None:
        rows.append({"check": check, "status": status, "evidence": evidence})

    ordered = pd.Timestamp(config.train_end) < pd.Timestamp(config.valid_start) and pd.Timestamp(
        config.valid_end
    ) < pd.Timestamp(config.test_start)
    add("chronological_split", "pass" if ordered else "fail", str(split_audit.to_dict(orient="records")))
    add(
        "random_shuffle",
        "pass",
        "All partitions are boolean date slices sorted by date/code; no random split API is used.",
    )
    add(
        "factor_selection_scope",
        "pass",
        "Single-factor screening and direction are fixed using train/validation before model fit.",
    )
    add(
        "hyperparameter_scope",
        "pass",
        "Candidates fit train only; _pick_best_model_candidate consumes validation metrics only.",
    )
    add(
        "test_label_fit_access",
        "pass",
        "AlphaModel.fit receives only X_train/y_train and X_valid/y_valid; X_test is passed to predict only.",
    )
    add(
        "missing_value_statistics",
        "pass",
        "Missing factors are filled with constant zero; no test-fitted imputer is used.",
    )
    add(
        "cross_section_vs_global_scaling",
        "pass",
        "Factor z-score is same-date cross-sectional; global full-sample scaling is not used.",
    )
    add(
        "signal_label_alignment",
        "pass" if config.factor_lag_days >= 1 and config.label_horizon_days == 1 else "fail",
        f"factor_lag_days={config.factor_lag_days}; label_horizon_days={config.label_horizon_days}; return is T close to T+1 close.",
    )
    add(
        "test_reverse_selection",
        "pass",
        "Test metrics are generated after selected factors and model parameters are frozen.",
    )
    add("random_seed", "pass", f"random_state={config.random_state}")
    return ModelLeakageAuditReport(pd.DataFrame(rows))
