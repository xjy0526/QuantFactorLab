"""Canonical report generation and submission-check APIs."""

from quantfactorlab.evaluation.report import (
    build_report_docx,
    final_checklist,
    final_submission_checklist,
    generate_report_material,
)

__all__ = [
    "build_report_docx",
    "final_checklist",
    "final_submission_checklist",
    "generate_report_material",
]
