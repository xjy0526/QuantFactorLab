#!/usr/bin/env python3
"""Generate the final submission checklist for the coursework project."""

from __future__ import annotations

import argparse
import html
import re
import zipfile
from pathlib import Path


AI_KEYWORDS = ("AI辅助说明", "AI工具辅助生成")
REPORT_FORBIDDEN_TOKENS = (
    "TO" + "DO",
    "待" + "补充",
    "待" + "填入",
    "草稿",
    "正式" + "提交前",
    "自动" + "生成",
    "16.1",
)
CODE_REQUIRED_TOKENS = (
    "determine_factor_directions",
    "factor_direction.csv",
    "run_model_robustness_tests",
    "model_backtest_comparison_robust.csv",
    "validate_actual_data_range",
    "actual_data_range.csv",
    "supplemental_merge_audit.csv",
    "final_checklist",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write output/final_submission_checklist.txt.")
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1], type=Path)
    parser.add_argument("--output-dir", default="output", type=Path)
    return parser.parse_args()


def resolve_path(project_root: Path, path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else (project_root / path).resolve()


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def read_docx_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        with zipfile.ZipFile(path) as docx_zip:
            xml = docx_zip.read("word/document.xml").decode("utf-8", errors="ignore")
    except Exception:
        return ""
    text = re.sub(r"<[^>]+>", "", xml)
    return html.unescape(text)


def contains_ai_assistance(text: str) -> bool:
    return all(keyword in text for keyword in AI_KEYWORDS)


def final_submission_checklist(project_root: Path, output_dir: Path) -> Path:
    tables_dir = output_dir / "tables"
    report_material = output_dir / "report_material.md"
    report_docx = output_dir / "report.docx"
    report_pdf = output_dir / "report.pdf"
    checklist_path = output_dir / "final_submission_checklist.txt"
    output_dir.mkdir(parents=True, exist_ok=True)

    code_path = project_root / "code.py"
    source_paths = [code_path, *sorted((project_root / "src" / "quantfactorlab").rglob("*.py"))]
    code_text = "\n".join(read_text(path) for path in source_paths)
    report_text = read_docx_text(report_docx)
    report_material_text = read_text(report_material)
    forbidden_hits = [token for token in REPORT_FORBIDDEN_TOKENS if token in report_text]
    missing_code_tokens = [token for token in CODE_REQUIRED_TOKENS if token not in code_text]

    checks: list[tuple[str, Path, bool]] = [
        ("code.py 是否存在", code_path, code_path.exists()),
        ("report.docx 是否存在", report_docx, report_docx.exists()),
        ("report.pdf 是否存在", report_pdf, report_pdf.exists()),
        (
            "data_dictionary.csv 是否存在",
            tables_dir / "data_dictionary.csv",
            (tables_dir / "data_dictionary.csv").exists(),
        ),
        (
            "single_factor_summary.csv 是否存在",
            tables_dir / "single_factor_summary.csv",
            (tables_dir / "single_factor_summary.csv").exists(),
        ),
        (
            "model_backtest_comparison.csv 是否存在",
            tables_dir / "model_backtest_comparison.csv",
            (tables_dir / "model_backtest_comparison.csv").exists(),
        ),
        (
            "factor_direction.csv 是否存在",
            tables_dir / "factor_direction.csv",
            (tables_dir / "factor_direction.csv").exists(),
        ),
        ("report.docx 是否含 AI 辅助说明", report_docx, contains_ai_assistance(report_text)),
        ("report_material.md 是否含 AI 辅助说明", report_material, contains_ai_assistance(report_material_text)),
        ("报告占位和草稿类字样检查", report_docx, len(forbidden_hits) == 0),
        (
            "项目源码是否包含因子方向和稳健性等模块",
            project_root / "src" / "quantfactorlab",
            len(missing_code_tokens) == 0,
        ),
    ]

    lines = [
        "量化投资课程作业最终提交检查清单",
        "",
        "课程要求提交结构：",
        "学号+姓名/",
        "├── report.docx 或 report.pdf",
        "└── code.py 或 code.ipynb",
        "",
        "本项目已生成的建议文件：",
        f"- Word报告：{report_docx}",
        f"- PDF报告：{report_pdf}",
        f"- 代码文件：{code_path}",
        "",
        "检查结果：",
    ]
    for name, path, passed in checks:
        status = "PASS" if passed else "WARN"
        lines.append(f"- [{status}] {name}: {path}")

    if forbidden_hits:
        lines.append("")
        lines.append("报告禁用字样命中：")
        lines.extend(f"- {token}" for token in forbidden_hits)
    if missing_code_tokens:
        lines.append("")
        lines.append("项目源码缺少关键实现标识：")
        lines.extend(f"- {token}" for token in missing_code_tokens)

    lines.extend(
        [
            "",
            "提交建议：",
            "- 最终提交文件夹命名为“学号+姓名”。",
            "- 文件夹内只需放入 report.docx 或 report.pdf，以及 code.py 或 code.ipynb。",
            "- 不要提交原始数据目录，也不要提交 output 全量中间结果。",
            "- 提交前人工检查姓名、学号、页码、图片和表格排版。",
        ]
    )

    checklist_path.write_text("\n".join(lines), encoding="utf-8")
    return checklist_path


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = resolve_path(project_root, args.output_dir)
    path = final_submission_checklist(project_root=project_root, output_dir=output_dir)
    print(f"最终提交检查清单已生成: {path}")


if __name__ == "__main__":
    main()
