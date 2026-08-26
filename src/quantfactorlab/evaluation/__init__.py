"""Factor selection, model comparison, robustness, and report generation."""

from quantfactorlab.evaluation.model_comparison import compare_models_on_test, run_model_robustness_tests
from quantfactorlab.evaluation.reporting import final_checklist, generate_report_material
from quantfactorlab.evaluation.single_factor import (
    apply_factor_directions,
    determine_factor_directions,
    evaluate_single_factor_batch,
    select_factors_from_summary,
)

__all__ = [
    "apply_factor_directions",
    "compare_models_on_test",
    "determine_factor_directions",
    "evaluate_single_factor_batch",
    "final_checklist",
    "generate_report_material",
    "run_model_robustness_tests",
    "select_factors_from_summary",
]
