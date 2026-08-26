"""Small, auditable stage profiler for CLI research runs."""

from __future__ import annotations

import csv
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from quantfactorlab.utils.logging import log_pipeline_event


PROFILE_COLUMNS = [
    "run_id",
    "pipeline_stage",
    "status",
    "elapsed_seconds",
    "rows",
    "columns",
    "error_type",
    "fallback_status",
]


@dataclass
class StageObservation:
    """Mutable scale and fallback metadata supplied by one measured stage."""

    rows: int | None = None
    columns: int | None = None
    fallback_status: str | None = None


class PipelineProfiler:
    """Record stage timing to both structured logs and a compact CSV."""

    def __init__(self, logger: logging.Logger, run_id: str, output_path: Path) -> None:
        self.logger = logger
        self.run_id = run_id
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8", newline="") as stream:
            csv.DictWriter(stream, fieldnames=PROFILE_COLUMNS).writeheader()

    def _write(
        self,
        stage: str,
        status: str,
        elapsed_seconds: float,
        observation: StageObservation,
        error_type: str | None = None,
    ) -> None:
        rounded_elapsed = round(elapsed_seconds, 6)
        row = {
            "run_id": self.run_id,
            "pipeline_stage": stage,
            "status": status,
            "elapsed_seconds": rounded_elapsed,
            "rows": observation.rows,
            "columns": observation.columns,
            "error_type": error_type,
            "fallback_status": observation.fallback_status,
        }
        with self.output_path.open("a", encoding="utf-8", newline="") as stream:
            csv.DictWriter(stream, fieldnames=PROFILE_COLUMNS).writerow(row)
        log_pipeline_event(
            self.logger,
            run_id=self.run_id,
            pipeline_stage=stage,
            status=status,
            elapsed_seconds=rounded_elapsed,
            rows=observation.rows,
            columns=observation.columns,
            error_type=error_type,
            fallback_status=observation.fallback_status,
        )

    @contextmanager
    def stage(self, name: str) -> Iterator[StageObservation]:
        """Measure one stage, recording failures before re-raising them."""

        observation = StageObservation()
        started = time.perf_counter()
        log_pipeline_event(
            self.logger,
            run_id=self.run_id,
            pipeline_stage=name,
            status="started",
        )
        try:
            yield observation
        except Exception as exc:
            self._write(
                name,
                "failed",
                time.perf_counter() - started,
                observation,
                type(exc).__name__,
            )
            raise
        self._write(name, "completed", time.perf_counter() - started, observation)


__all__ = ["PROFILE_COLUMNS", "PipelineProfiler", "StageObservation"]
