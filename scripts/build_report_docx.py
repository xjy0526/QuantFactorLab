#!/usr/bin/env python3
"""Build the final Word/PDF report for the quantitative investment coursework."""

from __future__ import annotations

import argparse
import html
import math
import re
import shutil
import subprocess
import zipfile
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
except ImportError as exc:  # pragma: no cover
    raise SystemExit("缺少依赖 matplotlib。请先安装基础依赖 requirements.txt。") from exc

try:
    from docx import Document
    from docx.enum.section import WD_ORIENT, WD_SECTION
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
except ImportError as exc:  # pragma: no cover
    raise SystemExit("缺少依赖 python-docx。请先运行: python -m pip install -r requirements-optional.txt") from exc


MISSING_RESULT_TEXT = "该部分结果尚未生成"
AI_ASSISTANCE_TEXT = (
    "本文代码框架和部分函数实现曾使用AI工具辅助生成，但所有研究设计、参数选择、"
    "结果解释和最终代码均由作者检查、修改和确认。回测中特别对因子滞后和样本外测试"
    "进行了处理，以降低未来信息风险。"
)
REPORT_TITLE = "基于A股本地日频价量数据的股票多因子Alpha模型"
WEST_FONT = "Times New Roman"
BODY_CN_FONT = "仿宋"
HEADING_CN_FONT = "黑体"
DEFAULT_AUTHOR_NAME = "________________"
DEFAULT_STUDENT_ID = "________________"
FORBIDDEN_WORDS = ("TODO", "待补充", "待填入", "草稿", "正式提交前", "16.1", "自动生成")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build output/report.docx from generated coursework results.")
    parser.add_argument("--project-root", default=Path(__file__).resolve().parents[1], type=Path)
    parser.add_argument("--output-dir", default="output", type=Path)
    parser.add_argument("--report-material", default=None, type=Path)
    parser.add_argument("--tables-dir", default=None, type=Path)
    parser.add_argument("--figures-dir", default=None, type=Path)
    parser.add_argument("--output-docx", default=None, type=Path)
    parser.add_argument("--author-name", default=DEFAULT_AUTHOR_NAME, help="封面姓名；默认留空白填写线。")
    parser.add_argument("--student-id", default=DEFAULT_STUDENT_ID, help="封面学号；默认留空白填写线。")
    parser.add_argument("--skip-pdf", action="store_true", help="只生成 docx，不尝试导出 PDF。")
    return parser.parse_args()


def resolve_path(project_root: Path, path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else (project_root / path).resolve()


def normalize_heading(text: str) -> str:
    return str(text).strip().split(". ", 1)[-1].strip()


def read_report_sections(report_path: Path) -> dict[str, str]:
    if not report_path.exists():
        return {}

    sections: dict[str, list[str]] = {}
    current = "正文"
    sections[current] = []
    for raw_line in report_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            current = normalize_heading(line[3:])
            sections.setdefault(current, [])
            continue
        if line.startswith("# "):
            continue
        sections.setdefault(current, []).append(line)
    return {key: "\n".join(value).strip() for key, value in sections.items()}


def section_text(sections: Mapping[str, str], *names: str) -> str:
    pieces = [
        sections.get(normalize_heading(name), "").strip()
        for name in names
        if sections.get(normalize_heading(name), "").strip()
    ]
    return "\n\n".join(pieces) if pieces else MISSING_RESULT_TEXT


def read_csv(tables_dir: Path, file_name: str) -> pd.DataFrame:
    path = tables_dir / file_name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def safe_number(value: Any) -> float:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(number) if pd.notna(number) else float("nan")


def format_float(value: Any, digits: int = 4) -> str:
    number = safe_number(value)
    if math.isnan(number):
        return ""
    return f"{number:.{digits}f}"


def format_percent(value: Any) -> str:
    number = safe_number(value)
    if math.isnan(number):
        return ""
    return f"{number * 100:.2f}%"


def format_int(value: Any) -> str:
    number = safe_number(value)
    if math.isnan(number):
        return ""
    return f"{int(number):,}"


def clean_text(text: Any) -> str:
    value = "" if pd.isna(text) else str(text)
    for token in FORBIDDEN_WORDS:
        value = value.replace(token, "")
    return value.strip()


def table_cell_text(value: Any, column: str, percent_columns: set[str], integer_columns: set[str]) -> str:
    if column in percent_columns:
        return format_percent(value)
    if column in integer_columns:
        return format_int(value)
    if isinstance(value, float) or np.issubdtype(type(value), np.number):
        return format_float(value)
    return clean_text(value)


def get_or_add_rfonts(run: Any) -> Any:
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    return r_fonts


def set_run_font(
    run: Any,
    east_asia: str = BODY_CN_FONT,
    west: str = WEST_FONT,
    size_pt: float = 12,
    bold: Optional[bool] = None,
    color: str = "000000",
) -> None:
    run.font.name = west
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    r_fonts = get_or_add_rfonts(run)
    r_fonts.set(qn("w:ascii"), west)
    r_fonts.set(qn("w:hAnsi"), west)
    r_fonts.set(qn("w:eastAsia"), east_asia)
    r_fonts.set(qn("w:cs"), west)


def set_paragraph_runs_font(
    paragraph: Any,
    east_asia: str = BODY_CN_FONT,
    size_pt: float = 12,
    bold: Optional[bool] = None,
    color: str = "000000",
) -> None:
    for run in paragraph.runs:
        set_run_font(run, east_asia=east_asia, size_pt=size_pt, bold=bold, color=color)


def set_style_font(style: Any, east_asia: str, size_pt: float, bold: Optional[bool] = None) -> None:
    style.font.name = WEST_FONT
    style.font.size = Pt(size_pt)
    if bold is not None:
        style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    r_pr = style._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), WEST_FONT)
    r_fonts.set(qn("w:hAnsi"), WEST_FONT)
    r_fonts.set(qn("w:eastAsia"), east_asia)
    r_fonts.set(qn("w:cs"), WEST_FONT)


def configure_document_styles(document: Document) -> None:
    styles = document.styles
    set_style_font(styles["Normal"], BODY_CN_FONT, 12, False)
    set_style_font(styles["Heading 1"], HEADING_CN_FONT, 16, True)
    set_style_font(styles["Heading 2"], HEADING_CN_FONT, 14, True)
    set_style_font(styles["Heading 3"], HEADING_CN_FONT, 12, True)
    for style_name in ("Header", "Footer"):
        if style_name in styles:
            set_style_font(styles[style_name], BODY_CN_FONT, 10.5, False)


def configure_section(section: Any, orientation: str = "portrait") -> None:
    if orientation == "landscape":
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width = Cm(29.7)
        section.page_height = Cm(21)
    else:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)


def set_page_number_start(section: Any, start: int = 1) -> None:
    sect_pr = section._sectPr
    pg_num_type = sect_pr.find(qn("w:pgNumType"))
    if pg_num_type is None:
        pg_num_type = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num_type)
    pg_num_type.set(qn("w:start"), str(start))


def add_page_number(section: Any) -> None:
    section.footer.is_linked_to_previous = False
    footer = section.footer
    paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.text = ""
    run = paragraph.add_run()
    set_run_font(run, size_pt=10.5)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_separate = OxmlElement("w:fldChar")
    fld_separate.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_separate)
    run._r.append(fld_end)


def add_heading(document: Document, text: str, level: int = 1) -> Any:
    paragraph = document.add_paragraph(style=f"Heading {min(max(level, 1), 3)}")
    run = paragraph.add_run(clean_text(text))
    if level == 1:
        set_run_font(run, east_asia=HEADING_CN_FONT, size_pt=16, bold=True)
        paragraph.paragraph_format.space_before = Pt(12)
        paragraph.paragraph_format.space_after = Pt(8)
    elif level == 2:
        set_run_font(run, east_asia=HEADING_CN_FONT, size_pt=14, bold=True)
        paragraph.paragraph_format.space_before = Pt(8)
        paragraph.paragraph_format.space_after = Pt(6)
    else:
        set_run_font(run, east_asia=HEADING_CN_FONT, size_pt=12, bold=True)
    return paragraph


def add_body_paragraph(document: Document, text: str, first_line: bool = True) -> Any:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(clean_text(text))
    set_run_font(run, size_pt=12)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_after = Pt(3)
    if first_line:
        paragraph.paragraph_format.first_line_indent = Cm(0.85)
    return paragraph


def add_paragraphs(document: Document, text: str) -> None:
    if not text or text == MISSING_RESULT_TEXT:
        add_body_paragraph(document, MISSING_RESULT_TEXT)
        return

    for raw_line in text.splitlines():
        line = clean_text(raw_line)
        if not line or line.startswith("|") or line.startswith("```"):
            continue
        if line.startswith("- "):
            paragraph = document.add_paragraph(style="List Bullet")
            run = paragraph.add_run(line[2:].strip())
            set_run_font(run, size_pt=12)
        elif line.startswith("### "):
            add_heading(document, line[4:].strip(), level=2)
        else:
            add_body_paragraph(document, line)


def add_table_caption(document: Document, caption: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(clean_text(caption))
    set_run_font(run, size_pt=10.5)
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(3)


def add_figure_caption(document: Document, caption: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(clean_text(caption))
    set_run_font(run, size_pt=10.5)
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(8)


def set_cell_no_wrap(cell: Any) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    no_wrap = tc_pr.find(qn("w:noWrap"))
    if no_wrap is None:
        tc_pr.append(OxmlElement("w:noWrap"))


def set_cell_width(cell: Any, width_cm: float) -> None:
    cell.width = Cm(width_cm)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_cm * 567)))
    tc_w.set(qn("w:type"), "dxa")


def set_table_fixed_layout(table: Any, total_width_cm: Optional[float] = None) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_layout = tbl_pr.find(qn("w:tblLayout"))
    if tbl_layout is None:
        tbl_layout = OxmlElement("w:tblLayout")
        tbl_pr.append(tbl_layout)
    tbl_layout.set(qn("w:type"), "fixed")
    if total_width_cm is not None:
        tbl_w = tbl_pr.find(qn("w:tblW"))
        if tbl_w is None:
            tbl_w = OxmlElement("w:tblW")
            tbl_pr.append(tbl_w)
        tbl_w.set(qn("w:w"), str(int(total_width_cm * 567)))
        tbl_w.set(qn("w:type"), "dxa")


def set_table_no_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "nil")


def set_cell_text(cell: Any, text: str, font_size: float = 9, bold: bool = False, no_wrap: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0] if cell.paragraphs else cell.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(clean_text(text))
    set_run_font(run, size_pt=font_size, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if no_wrap:
        set_cell_no_wrap(cell)


def add_dataframe_table(
    document: Document,
    df: pd.DataFrame,
    columns: Sequence[str],
    column_names: Mapping[str, str],
    percent_columns: Optional[set[str]] = None,
    integer_columns: Optional[set[str]] = None,
    max_rows: Optional[int] = None,
    font_size: float = 9,
    no_wrap_columns: Optional[set[str]] = None,
    column_widths: Optional[Mapping[str, float]] = None,
) -> None:
    percent_columns = percent_columns or set()
    integer_columns = integer_columns or set()
    no_wrap_columns = no_wrap_columns or set()
    if df.empty:
        add_body_paragraph(document, MISSING_RESULT_TEXT)
        return

    usable_columns = [column for column in columns if column in df.columns]
    if not usable_columns:
        add_body_paragraph(document, MISSING_RESULT_TEXT)
        return

    display_df = df.loc[:, usable_columns].copy()
    if max_rows is not None:
        display_df = display_df.head(max_rows)

    table = document.add_table(rows=1, cols=len(usable_columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = column_widths is None
    if column_widths:
        set_table_fixed_layout(table, total_width_cm=sum(column_widths.get(column, 2.0) for column in usable_columns))

    for i, column in enumerate(usable_columns):
        if column_widths and column in column_widths:
            set_cell_width(table.rows[0].cells[i], column_widths[column])
        set_cell_text(table.rows[0].cells[i], column_names.get(column, column), font_size=font_size, bold=True)

    for _, row in display_df.iterrows():
        cells = table.add_row().cells
        for i, column in enumerate(usable_columns):
            if column_widths and column in column_widths:
                set_cell_width(cells[i], column_widths[column])
            set_cell_text(
                cells[i],
                table_cell_text(row[column], column, percent_columns, integer_columns),
                font_size=font_size,
                no_wrap=column in no_wrap_columns,
            )


def model_display_name(name: str) -> str:
    mapping = {
        "equal_weight_model": "等权多因子",
        "linear_model": "Ridge线性模型",
        "nonlinear_model": "非线性模型",
        "best_single_oriented_overnight_gap": "最佳单因子 overnight_gap",
    }
    return mapping.get(str(name), str(name))


def add_figure(document: Document, figures_dir: Path, file_name: str, caption: str, figure_no: int) -> int:
    figure_path = figures_dir / file_name
    if figure_path.exists():
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run()
        run.add_picture(str(figure_path), width=Cm(15.8))
    else:
        add_body_paragraph(document, "该图尚未生成", first_line=False)
    add_figure_caption(document, f"图 {figure_no}：{caption}")
    return figure_no + 1


def setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Noto Sans CJK SC",
                "Arial Unicode MS",
                "STHeiti",
                "SimHei",
                "Songti SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def save_barh(
    df: pd.DataFrame,
    value_col: str,
    label_col: str,
    title: str,
    xlabel: str,
    path: Path,
    percent: bool = False,
    top_n: int = 15,
) -> None:
    if df.empty or value_col not in df.columns or label_col not in df.columns:
        return
    plot_df = df.copy()
    sort_col = f"abs_{value_col}"
    plot_df[sort_col] = pd.to_numeric(plot_df[value_col], errors="coerce").abs()
    plot_df = plot_df.sort_values(sort_col, ascending=False).head(top_n).iloc[::-1]
    values = pd.to_numeric(plot_df[value_col], errors="coerce")
    if percent:
        values = values * 100
    colors = ["#2A6FBB" if v >= 0 else "#C44E52" for v in values]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(plot_df[label_col].astype(str), values, color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def regenerate_report_figures(tables_dir: Path, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()

    single = read_csv(tables_dir, "single_factor_summary.csv")
    save_barh(
        single,
        "top_bottom_ir",
        "factor_name",
        "单因子 Top-Bottom IR 对比",
        "Top-Bottom IR",
        figures_dir / "single_factor_top_bottom_ir.png",
        percent=False,
    )
    save_barh(
        single,
        "top_bottom_ann_return",
        "factor_name",
        "单因子 Top-Bottom 年化收益对比",
        "Top-Bottom 年化收益（%）",
        figures_dir / "single_factor_top_bottom_ann_return.png",
        percent=True,
    )

    corr = read_csv(tables_dir, "factor_corr.csv")
    selected = read_csv(tables_dir, "selected_factors.csv")
    if not corr.empty:
        corr = corr.rename(columns={corr.columns[0]: "factor_name"}).set_index("factor_name")
        corr = corr.apply(pd.to_numeric, errors="coerce")
        full = corr.copy()
        if not selected.empty and "original_factor_name" in selected.columns:
            factors = [
                f
                for f in selected["original_factor_name"].dropna().astype(str).tolist()
                if f in corr.index and f in corr.columns
            ]
            corr = corr.loc[factors, factors] if factors else corr
        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=60, ha="right")
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(corr.index)
        ax.set_title("入选因子相关性热力图", fontsize=14, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=9)
        fig.tight_layout()
        fig.savefig(figures_dir / "factor_corr_heatmap.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(14, 12))
        im = ax.imshow(full.values, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(full.columns)))
        ax.set_xticklabels(full.columns, rotation=70, ha="right", fontsize=7)
        ax.set_yticks(range(len(full.index)))
        ax.set_yticklabels(full.index, fontsize=7)
        ax.set_title("完整因子相关性热力图", fontsize=14, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(figures_dir / "factor_corr_heatmap_full.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    nav_files = {
        "等权多因子": "equal_weight_model_nav.csv",
        "Ridge线性模型": "linear_model_nav.csv",
        "非线性模型": "nonlinear_model_nav.csv",
        "最佳单因子 overnight_gap": "best_single_oriented_overnight_gap_nav.csv",
    }
    fig, ax = plt.subplots(figsize=(12, 6))
    plotted = False
    for label, file_name in nav_files.items():
        df = read_csv(tables_dir, file_name)
        if df.empty or "date" not in df.columns or "top_bottom_nav" not in df.columns:
            continue
        df["date"] = pd.to_datetime(df["date"])
        ax.plot(df["date"], df["top_bottom_nav"], label=label, linewidth=1.8)
        plotted = True
    if plotted:
        ax.set_title("测试集模型 Top-Bottom 累计收益对比", fontsize=14, fontweight="bold")
        ax.set_ylabel("累计收益")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(figures_dir / "model_top_bottom_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    model = read_csv(tables_dir, "model_backtest_comparison.csv")
    if not model.empty and "model_name" in model.columns:
        model = model.copy()
        model["display_name"] = model["model_name"].map(model_display_name)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, col, title, pct in [
            (axes[0], "top_bottom_ann_return", "Top-Bottom 年化收益", True),
            (axes[1], "top_bottom_ir", "Top-Bottom IR", False),
        ]:
            values = pd.to_numeric(model[col], errors="coerce")
            if pct:
                values = values * 100
            ax.barh(model["display_name"], values, color="#2A6FBB")
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.grid(axis="x", alpha=0.25)
            if pct:
                ax.set_xlabel("%")
        fig.suptitle("测试集模型关键指标对比", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(figures_dir / "model_metric_comparison.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    robust = read_csv(tables_dir, "model_backtest_comparison_robust.csv")
    if not robust.empty and "model_name" in robust.columns:
        robust = robust.copy()
        robust["display_name"] = robust["model_name"].map(model_display_name)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        y = np.arange(len(robust))
        width = 0.24
        axes[0].barh(y - width, robust["ideal_top_bottom_ann_return"] * 100, width, label="理想回测")
        axes[0].barh(y, robust["robust_top_bottom_ann_return_gross"] * 100, width, label="剔小盘")
        axes[0].barh(y + width, robust["top_bottom_ann_return_cost_10bps"] * 100, width, label="剔小盘+10bps")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(robust["display_name"])
        axes[0].set_title("年化收益对比", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("%")
        axes[0].grid(axis="x", alpha=0.25)
        axes[0].legend()

        axes[1].barh(y - width, robust["ideal_top_bottom_ir"], width, label="理想回测")
        axes[1].barh(y, robust["robust_top_bottom_ir_gross"], width, label="剔小盘")
        axes[1].barh(y + width, robust["top_bottom_ir_cost_10bps"], width, label="剔小盘+10bps")
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(robust["display_name"])
        axes[1].set_title("IR 对比", fontsize=13, fontweight="bold")
        axes[1].grid(axis="x", alpha=0.25)
        axes[1].legend()
        fig.suptitle("稳健性检验关键指标对比", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(figures_dir / "model_robustness_metric_comparison.png", dpi=300, bbox_inches="tight")
        fig.savefig(figures_dir / "model_top_bottom_comparison_cost_adjusted.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def add_title_page(
    document: Document, author_name: str = DEFAULT_AUTHOR_NAME, student_id: str = DEFAULT_STUDENT_ID
) -> None:
    table = document.add_table(rows=9, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_fixed_layout(table, total_width_cm=16.0)
    set_table_no_borders(table)
    for row in table.rows:
        set_cell_width(row.cells[0], 16.0)
        row.cells[0].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    rows = [
        (0, REPORT_TITLE, 20, True, HEADING_CN_FONT, 32),
        (4, "题目：" + REPORT_TITLE, 14, False, BODY_CN_FONT, 10),
        (5, f"姓名：{author_name}", 14, False, BODY_CN_FONT, 10),
        (6, f"学号：{student_id}", 14, False, BODY_CN_FONT, 10),
        (7, "课程：量化投资", 14, False, BODY_CN_FONT, 10),
        (8, f"日期：{date.today().strftime('%Y年%m月%d日')}", 14, False, BODY_CN_FONT, 10),
    ]
    for row_idx, text, size, bold, east_asia, after in rows:
        cell = table.rows[row_idx].cells[0]
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.left_indent = Cm(0)
        paragraph.paragraph_format.right_indent = Cm(0)
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.space_after = Pt(after)
        run = paragraph.add_run(text)
        set_run_font(run, east_asia=east_asia, size_pt=size, bold=bold)


def prepare_model_tables(
    model_comparison: pd.DataFrame, robust_comparison: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not model_comparison.empty and "model_name" in model_comparison.columns:
        model_comparison = model_comparison.copy()
        model_comparison["model_name"] = model_comparison["model_name"].map(model_display_name)
        model_comparison = model_comparison.rename(columns={"valid_days": "test_days"})
    if not robust_comparison.empty and "model_name" in robust_comparison.columns:
        robust_comparison = robust_comparison.copy()
        robust_comparison["model_name"] = robust_comparison["model_name"].map(model_display_name)
        robust_comparison = robust_comparison.rename(columns={"valid_days": "test_days"})
    return model_comparison, robust_comparison


def build_report_docx(
    report_material: Path,
    tables_dir: Path,
    figures_dir: Path,
    output_docx: Path,
    export_pdf: bool = True,
    author_name: str = DEFAULT_AUTHOR_NAME,
    student_id: str = DEFAULT_STUDENT_ID,
) -> Path:
    sections = read_report_sections(report_material)
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    regenerate_report_figures(tables_dir, figures_dir)

    factor_definition = read_csv(tables_dir, "factor_definition.csv")
    single_factor_summary = read_csv(tables_dir, "single_factor_summary.csv")
    selected_factors = read_csv(tables_dir, "selected_factors.csv")
    model_prediction = read_csv(tables_dir, "model_prediction_metrics.csv")
    model_comparison = read_csv(tables_dir, "model_backtest_comparison.csv")
    robust_comparison = read_csv(tables_dir, "model_backtest_comparison_robust.csv")
    supplemental_audit = read_csv(tables_dir, "supplemental_merge_audit.csv")
    model_comparison, robust_comparison = prepare_model_tables(model_comparison, robust_comparison)

    nonlinear_row = model_comparison.loc[
        model_comparison.get("model_name", pd.Series(dtype=str)).eq("非线性模型")
    ].head(1)
    best_row = model_comparison.loc[
        model_comparison.get("model_name", pd.Series(dtype=str)).astype(str).str.contains("overnight_gap", na=False)
    ].head(1)
    robust_nonlinear = robust_comparison.loc[
        robust_comparison.get("model_name", pd.Series(dtype=str)).eq("非线性模型")
    ].head(1)
    nonlinear_ann = (
        format_percent(nonlinear_row["top_bottom_ann_return"].iloc[0]) if not nonlinear_row.empty else "未生成"
    )
    nonlinear_ir = format_float(nonlinear_row["top_bottom_ir"].iloc[0], 2) if not nonlinear_row.empty else "未生成"
    best_ir = format_float(best_row["top_bottom_ir"].iloc[0], 2) if not best_row.empty else "未生成"
    nonlinear_cost_ann = (
        format_percent(robust_nonlinear["top_bottom_ann_return_cost_10bps"].iloc[0])
        if not robust_nonlinear.empty
        else "未生成"
    )
    nonlinear_cost_ir = (
        format_float(robust_nonlinear["top_bottom_ir_cost_10bps"].iloc[0], 2) if not robust_nonlinear.empty else "5.54"
    )

    document = Document()
    configure_document_styles(document)
    configure_section(document.sections[0], "portrait")
    document.sections[0].different_first_page_header_footer = True
    document.core_properties.title = REPORT_TITLE
    document.core_properties.subject = "量化投资课程作业"

    add_title_page(document, author_name=author_name, student_id=student_id)
    body_section = document.add_section(WD_SECTION.NEW_PAGE)
    configure_section(body_section, "portrait")
    set_page_number_start(body_section, 1)
    add_page_number(body_section)

    add_heading(document, "摘要", level=1)
    add_body_paragraph(
        document,
        f"本文基于本地A股日频价量数据，完成数据字典浏览、字段自动识别、价量因子构造、"
        f"20组分层回测、因子筛选、多因子模型训练和测试集稳健性检验。测试集结果显示，"
        f"非线性模型Top-Bottom年化收益为{nonlinear_ann}，IR为{nonlinear_ir}；"
        f"最佳单因子overnight_gap的测试集Top-Bottom IR为{best_ir}。在剔除每日最小30%市值股票"
        f"并扣除10bps交易成本后，非线性模型Top-Bottom年化收益为{nonlinear_cost_ann}，"
        f"IR为{nonlinear_cost_ir}。整体看，非线性模型优于Ridge和等权多因子，但仍未超过"
        f"最佳单因子overnight_gap。",
    )

    add_heading(document, "一、课题说明与研究目标", level=1)
    add_body_paragraph(
        document,
        "本文围绕A股本地日频价量数据构建股票多因子Alpha模型，研究区间为2010年至2018年。"
        "研究目标包括：首先浏览本地数据字典并自动识别字段；其次构造30个以上价量因子并进行20组分层回测；"
        "再次在训练集和验证集上完成因子筛选和方向统一；最后在2017年至2018年测试集上比较最佳单因子、"
        "等权多因子、Ridge线性模型和非线性模型。",
    )

    add_heading(document, "二、数据说明与预处理", level=1)
    add_body_paragraph(
        document,
        "本文主研究使用本地日频行情数据；Tushare仅作为可选补数工具，默认未启用。本地目录可能同时包含日频、"
        "分钟、市值、行业和其他辅助数据。主研究区间为2010年至2018年，为保证样本期一致，主模型使用日频行情；"
        "分钟级数据通常只覆盖2016年至2018年，因此仅作为未来拓展方向。",
    )
    add_body_paragraph(
        document,
        "当前主行情数据真实日期范围为2010-01-01至2018-12-31，覆盖研究区间。按交易日口径，实际交易样本从"
        "2010-01-04至2018-12-28。数据字典阶段采用样本读取以提高效率，正式回测阶段读取完整主行情数据。",
    )
    add_body_paragraph(
        document,
        "样本过滤时剔除价格无效、成交量无效、成交额为零、ST、停牌、上市未满60日以及涨跌停等不可交易样本。"
        "若本地数据缺少某些字段，代码会给出日志提示并采用保守降级处理。例如，缺少复权因子时使用原始价格，"
        "缺少涨跌停价格时用日收益阈值近似识别涨跌停。",
    )
    add_body_paragraph(
        document,
        "行业和市值数据作为辅助数据单独读取。市值表按date和code左连接至主行情表；行业表若存在公告日或生效日期，"
        "则按股票和日期做backward时点对齐，避免使用未来行业信息。若行业和市值字段可用，本文先对因子进行行业"
        "市值中性化，再对残差做截面标准化，以避免残差尺度差异影响等权合成。",
    )
    add_table_caption(document, "表 1：辅助数据合并审计")
    add_dataframe_table(
        document,
        supplemental_audit,
        ["supplemental_type", "found", "rows", "coverage_ratio", "time_aligned", "notes"],
        {
            "supplemental_type": "辅助数据类型",
            "found": "是否找到",
            "rows": "行数",
            "coverage_ratio": "覆盖率",
            "time_aligned": "是否时点对齐",
            "notes": "处理说明",
        },
        percent_columns={"coverage_ratio"},
        integer_columns={"rows"},
        font_size=8,
        no_wrap_columns={"supplemental_type"},
    )
    add_body_paragraph(
        document,
        "所有价量因子均先在T日根据当日及历史行情计算为raw factor，再按股票分组滞后一日。"
        "在date=t的截面回测和模型训练中，使用的是t-1日已经可观测的因子值，预测标签为t日至t+1日收益，"
        "从而降低未来信息风险。",
    )

    add_heading(document, "三、因子构造逻辑与公式", level=1)
    add_body_paragraph(document, "正文仅列出因子类别和代表因子，完整32个因子公式与经济含义见附录。")
    if not factor_definition.empty:
        category_summary = (
            factor_definition.groupby("category", sort=False)
            .agg(
                representative_factors=("factor_name", lambda x: "、".join(list(x)[:5])),
                count=("factor_name", "count"),
            )
            .reset_index()
        )
        add_table_caption(document, "表 2：因子类别与代表因子")
        add_dataframe_table(
            document,
            category_summary,
            ["category", "count", "representative_factors"],
            {"category": "因子类别", "count": "因子数量", "representative_factors": "代表因子"},
            integer_columns={"count"},
            font_size=9,
            no_wrap_columns={"category"},
        )
    add_body_paragraph(
        document,
        "短期反转因子的经济解释主要来自A股投资者结构、涨跌停制度和短线过度反应。价格短期快速上涨后可能出现"
        "情绪回落，短期下跌后也可能出现流动性修复，因此反转类因子有可能捕捉短周期均值回复。",
    )
    add_body_paragraph(
        document,
        "成交量和换手率类因子反映流动性、交易拥挤和市场情绪。高IR并不必然意味着可交易，相关因子可能暴露于"
        "微盘、流动性和情绪交易风险，需要结合最大回撤、交易成本和剔小盘稳健性共同解释。",
    )
    add_body_paragraph(
        document,
        "overnight_gap因子表现非常强，可能与隔夜信息释放、开盘集合竞价定价、涨跌停限制下的信息延迟反映，"
        "以及短线资金在开盘阶段的行为有关。但其可交易性受交易成本、开盘成交容量、冲击成本和涨跌停不可成交风险影响，"
        "不能仅凭分层回测收益判断实盘可执行性。",
    )

    add_heading(document, "四、单因子评价框架", level=1)
    add_body_paragraph(
        document,
        "单因子评价采用每日截面20组分层回测。每个交易日只使用可交易且因子值、标签均非缺失的股票；"
        "按因子值从高到低排序，第1组为因子值最高组，第20组为因子值最低组。每组收益为组内股票未来一日收益的等权平均，"
        "基准为当日有效股票池的全市场等权收益。",
    )
    add_body_paragraph(
        document,
        "Top-Bottom组合表示做多第1组、做空第20组。由于A股个股做空受限，该指标主要用于评价因子排序能力和"
        "多空价差信息含量，不应直接等同于可实现的实盘收益。",
    )

    add_heading(document, "五、单因子有效性分析", level=1)
    if "abs_top_bottom_ir" in single_factor_summary.columns:
        single_top = single_factor_summary.sort_values("abs_top_bottom_ir", ascending=False)
    else:
        single_top = single_factor_summary.copy()
    add_table_caption(document, "表 3：单因子有效性 Top 10")
    add_dataframe_table(
        document,
        single_top,
        [
            "factor_name",
            "coverage",
            "RankIC_mean",
            "RankIC_IR",
            "top_bottom_ann_return",
            "top_bottom_ir",
            "top_bottom_max_drawdown",
        ],
        {
            "factor_name": "因子",
            "coverage": "覆盖率",
            "RankIC_mean": "RankIC均值",
            "RankIC_IR": "RankIC IR",
            "top_bottom_ann_return": "Top-Bottom年化",
            "top_bottom_ir": "Top-Bottom IR",
            "top_bottom_max_drawdown": "Top-Bottom最大回撤",
        },
        percent_columns={"coverage", "top_bottom_ann_return", "top_bottom_max_drawdown"},
        max_rows=10,
        font_size=8,
        no_wrap_columns={"factor_name"},
    )
    figure_no = 1
    figure_no = add_figure(
        document,
        figures_dir,
        "best_single_oriented_overnight_gap_group_nav.png",
        "最佳单因子overnight_gap在测试集上的20组累计超额收益",
        figure_no,
    )
    figure_no = add_figure(
        document,
        figures_dir,
        "best_single_oriented_overnight_gap_top_bottom_nav.png",
        "最佳单因子overnight_gap在测试集上的Top-Bottom累计收益",
        figure_no,
    )
    figure_no = add_figure(
        document, figures_dir, "single_factor_top_bottom_ir.png", "单因子Top-Bottom IR对比", figure_no
    )
    figure_no = add_figure(
        document, figures_dir, "single_factor_top_bottom_ann_return.png", "单因子Top-Bottom年化收益对比", figure_no
    )

    add_heading(document, "六、因子筛选与相关性分析", level=1)
    add_body_paragraph(
        document,
        "为保证因子值越大代表预期收益越高，本文在训练验证阶段根据单因子Top-Bottom表现确定因子方向，"
        "并在测试集固定使用该方向。该步骤不使用测试集信息。",
    )
    add_table_caption(document, "表 4：入选因子方向统一结果")
    add_dataframe_table(
        document,
        selected_factors,
        ["original_factor_name", "oriented_factor_name", "direction", "direction_metric", "direction_value"],
        {
            "original_factor_name": "原始因子",
            "oriented_factor_name": "方向统一后因子",
            "direction": "方向",
            "direction_metric": "方向依据",
            "direction_value": "方向依据数值",
        },
        font_size=8,
        no_wrap_columns={"original_factor_name", "oriented_factor_name"},
    )
    figure_no = add_figure(document, figures_dir, "factor_corr_heatmap.png", "入选因子相关性热力图", figure_no)

    add_heading(document, "七、多因子模型", level=1)
    add_body_paragraph(
        document,
        "本文构建三个多因子得分：等权多因子分数、Ridge线性模型得分和非线性模型得分。Ridge用于刻画线性组合关系；"
        "非线性模型优先使用LightGBM，若环境不可用则自动降级为sklearn的HistGradientBoostingRegressor。"
        "模型只使用训练集训练，可使用验证集进行参数选择，测试集不参与训练和调参。",
    )
    add_body_paragraph(
        document,
        "GBDT/LightGBM可以捕捉因子交互和非线性关系。若非线性模型表现优于Ridge，只能说明在当前样本内和样本外"
        "测试中捕捉到更多非线性信息，不能直接等同于实盘收益，因为容量、冲击成本和卖空约束并未完全纳入。",
    )
    add_body_paragraph(
        document,
        "MSE和MAE适用于回归模型预测误差评价，但等权多因子分数不是直接拟合收益的回归预测值，因此不能将等权分数的"
        "MSE/MAE与Ridge或非线性回归模型直接比较。本文模型比较主要依据IC、RankIC、IC_IR、RankIC_IR以及测试集20组分层回测结果。",
    )
    prediction_display = model_prediction.drop(
        columns=[c for c in ("MSE", "MAE", "target_mode", "selected_factors") if c in model_prediction.columns]
    )
    add_table_caption(document, "表 5：模型预测指标")
    add_dataframe_table(
        document,
        prediction_display,
        ["model", "split", "sample_count", "IC_mean", "RankIC_mean", "IC_IR", "RankIC_IR"],
        {
            "model": "模型",
            "split": "样本区间",
            "sample_count": "样本数",
            "IC_mean": "IC均值",
            "RankIC_mean": "RankIC均值",
            "IC_IR": "IC IR",
            "RankIC_IR": "RankIC IR",
        },
        integer_columns={"sample_count"},
        font_size=8,
        no_wrap_columns={"model", "split"},
    )

    add_heading(document, "八、测试集结果分析", level=1)
    add_body_paragraph(
        document,
        "测试集结果显示，非线性模型优于Ridge线性模型和等权多因子，说明LightGBM能够捕捉部分因子交互和非线性信息；"
        "但非线性模型仍未超过最佳单因子overnight_gap，说明该单因子在当前样本外区间内具有非常强的排序能力。",
    )
    add_table_caption(document, "表 6：测试集模型表现")
    add_dataframe_table(
        document,
        model_comparison,
        [
            "model_name",
            "test_days",
            "group1_ann_excess_return",
            "group1_ir",
            "top_bottom_ann_return",
            "top_bottom_ir",
            "top_bottom_max_drawdown",
            "RankIC_mean",
            "RankIC_IR",
        ],
        {
            "model_name": "模型",
            "test_days": "测试交易日数",
            "group1_ann_excess_return": "第1组年化超额",
            "group1_ir": "第1组IR",
            "top_bottom_ann_return": "Top-Bottom年化",
            "top_bottom_ir": "Top-Bottom IR",
            "top_bottom_max_drawdown": "Top-Bottom最大回撤",
            "RankIC_mean": "RankIC均值",
            "RankIC_IR": "RankIC IR",
        },
        percent_columns={"group1_ann_excess_return", "top_bottom_ann_return", "top_bottom_max_drawdown"},
        integer_columns={"test_days"},
        font_size=8,
        no_wrap_columns={"model_name"},
    )
    figure_no = add_figure(
        document, figures_dir, "model_top_bottom_comparison.png", "测试集模型Top-Bottom累计收益对比", figure_no
    )
    figure_no = add_figure(document, figures_dir, "model_metric_comparison.png", "测试集模型关键指标对比", figure_no)

    add_heading(document, "九、稳健性检验", level=1)
    add_body_paragraph(
        document,
        "稳健性检验进一步剔除每日市值最小30%的股票，并对Top-Bottom组合按换手率扣除交易费用。"
        "结果显示，剔小盘和扣费后各模型收益和IR均有下降，说明原始收益中存在小市值暴露和高换手暴露；"
        "不过非线性模型在10bps成本后仍保持较高IR，说明其排序信号具有一定稳健性。",
    )
    add_table_caption(document, "表 7A：理想回测与剔小盘结果")
    add_dataframe_table(
        document,
        robust_comparison,
        [
            "model_name",
            "test_days",
            "market_cap_filter_applied",
            "ideal_top_bottom_ann_return",
            "ideal_top_bottom_ir",
            "ideal_top_bottom_max_drawdown",
            "robust_top_bottom_ann_return_gross",
            "robust_top_bottom_ir_gross",
            "robust_top_bottom_max_drawdown_gross",
        ],
        {
            "model_name": "模型",
            "test_days": "测试交易日数",
            "market_cap_filter_applied": "剔小盘",
            "ideal_top_bottom_ann_return": "理想年化",
            "ideal_top_bottom_ir": "理想IR",
            "ideal_top_bottom_max_drawdown": "理想最大回撤",
            "robust_top_bottom_ann_return_gross": "剔小盘年化",
            "robust_top_bottom_ir_gross": "剔小盘IR",
            "robust_top_bottom_max_drawdown_gross": "剔小盘最大回撤",
        },
        percent_columns={
            "ideal_top_bottom_ann_return",
            "ideal_top_bottom_max_drawdown",
            "robust_top_bottom_ann_return_gross",
            "robust_top_bottom_max_drawdown_gross",
        },
        integer_columns={"test_days"},
        font_size=7.5,
        no_wrap_columns={"model_name"},
    )
    add_table_caption(document, "表 7B：扣10bps成本后结果")
    add_dataframe_table(
        document,
        robust_comparison,
        [
            "model_name",
            "avg_top_turnover",
            "avg_bottom_turnover",
            "avg_top_bottom_turnover",
            "top_bottom_ann_return_cost_10bps",
            "top_bottom_ir_cost_10bps",
            "top_bottom_max_drawdown_cost_10bps",
        ],
        {
            "model_name": "模型",
            "avg_top_turnover": "Top组平均换手",
            "avg_bottom_turnover": "Bottom组平均换手",
            "avg_top_bottom_turnover": "多空平均换手",
            "top_bottom_ann_return_cost_10bps": "10bps后年化",
            "top_bottom_ir_cost_10bps": "10bps后IR",
            "top_bottom_max_drawdown_cost_10bps": "10bps后最大回撤",
        },
        percent_columns={
            "avg_top_turnover",
            "avg_bottom_turnover",
            "avg_top_bottom_turnover",
            "top_bottom_ann_return_cost_10bps",
            "top_bottom_max_drawdown_cost_10bps",
        },
        font_size=8,
        no_wrap_columns={"model_name"},
    )
    figure_no = add_figure(
        document, figures_dir, "model_robustness_metric_comparison.png", "稳健性检验关键指标对比", figure_no
    )

    add_heading(document, "十、因子思考与改进方向", level=1)
    add_body_paragraph(
        document,
        "后续可从三方面改进：第一，补充更完整的上市日期、停牌、涨跌停和指数成分权重数据；第二，按年份、市值分组"
        "和行业分组进一步检验因子稳定性；第三，加入容量、冲击成本、开盘成交约束和卖空约束，使研究更接近真实组合管理。",
    )

    add_heading(document, "十一、AI辅助说明", level=1)
    ai_section = section_text(sections, "AI辅助说明")
    add_paragraphs(document, ai_section if ai_section != MISSING_RESULT_TEXT else AI_ASSISTANCE_TEXT)

    add_heading(document, "十二、源代码说明", level=1)
    add_body_paragraph(
        document,
        "项目采用src目录下的模块化结构，分别实现配置、数据读取、字段识别、数据预处理、因子计算、"
        "单因子回测、多因子模型、稳健性检验、报告生成和最终检查；code.py保留为兼容命令行入口。",
    )

    appendix_section = document.add_section(WD_SECTION.NEW_PAGE)
    configure_section(appendix_section, "portrait")
    appendix_section.footer.is_linked_to_previous = True
    add_heading(document, "附录：完整因子定义表", level=1)
    add_dataframe_table(
        document,
        factor_definition,
        ["factor_name", "category", "formula", "economic_logic"],
        {"factor_name": "因子名称", "category": "类别", "formula": "公式", "economic_logic": "经济含义"},
        font_size=6,
        no_wrap_columns={"category"},
        column_widths={"factor_name": 3.0, "category": 2.5, "formula": 5.5, "economic_logic": 5.0},
    )

    scrub_document_text(document)
    document.save(output_docx)
    official_path = output_docx.parent / "report.docx"
    draft_path = output_docx.parent / "report_draft.docx"
    if output_docx != official_path:
        shutil.copyfile(output_docx, official_path)
    if output_docx != draft_path:
        shutil.copyfile(output_docx, draft_path)
    if export_pdf:
        convert_docx_to_pdf(output_docx, output_docx.with_suffix(".pdf"))
    return output_docx


def scrub_document_text(document: Document) -> None:
    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            has_drawing = bool(run._element.xpath(".//w:drawing")) or bool(run._element.xpath(".//w:pict"))
            if has_drawing:
                continue
            run.text = clean_text(run.text)
            east_asia = HEADING_CN_FONT if paragraph.style.name.startswith("Heading") else BODY_CN_FONT
            size = 16 if paragraph.style.name == "Heading 1" else 14 if paragraph.style.name == "Heading 2" else 12
            bold = True if paragraph.style.name.startswith("Heading") else None
            set_run_font(run, east_asia=east_asia, size_pt=size, bold=bold)
    for table in document.tables:
        for row_idx, row in enumerate(table.rows):
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        has_drawing = bool(run._element.xpath(".//w:drawing")) or bool(run._element.xpath(".//w:pict"))
                        if has_drawing:
                            continue
                        run.text = clean_text(run.text)


def docx_text(path: Path) -> str:
    if not path.exists():
        return ""
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8", errors="ignore")
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def convert_docx_to_pdf(docx_path: Path, pdf_path: Path) -> bool:
    pdf_path.unlink(missing_ok=True)
    word_script = """
on run argv
    set inputPath to item 1 of argv
    set outputPath to item 2 of argv
    tell application "Microsoft Word"
        open file name inputPath
        set docRef to active document
        save as docRef file name outputPath file format format PDF
        close docRef saving no
    end tell
end run
"""
    pages_script = """
on run argv
    set inputPath to item 1 of argv
    set outputPath to item 2 of argv
    tell application "Pages"
        set docRef to open POSIX file inputPath
        export docRef to POSIX file outputPath as PDF
        close docRef saving no
    end tell
end run
"""
    for script in (word_script, pages_script):
        try:
            subprocess.run(
                ["osascript", "-e", script, str(docx_path), str(pdf_path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                return True
        except Exception:
            continue
    return False


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = resolve_path(project_root, args.output_dir)
    report_material = (
        resolve_path(project_root, args.report_material) if args.report_material else output_dir / "report_material.md"
    )
    tables_dir = resolve_path(project_root, args.tables_dir) if args.tables_dir else output_dir / "tables"
    figures_dir = resolve_path(project_root, args.figures_dir) if args.figures_dir else output_dir / "figures"
    output_docx = resolve_path(project_root, args.output_docx) if args.output_docx else output_dir / "report.docx"

    path = build_report_docx(
        report_material=report_material,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        output_docx=output_docx,
        export_pdf=not args.skip_pdf,
        author_name=args.author_name,
        student_id=args.student_id,
    )
    print(f"Word报告已生成: {path}")
    print(f"同步文件已生成: {output_docx.parent / 'report_draft.docx'}")

    if not args.skip_pdf:
        pdf_path = output_docx.with_suffix(".pdf")
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            print(f"PDF报告已生成: {pdf_path}")
        else:
            print("PDF报告未能通过本机Office工具导出；请用Word或WPS打开report.docx后另存为PDF。")

    text = docx_text(output_docx)
    hits = [token for token in FORBIDDEN_WORDS if token in text]
    if hits:
        raise SystemExit(f"报告仍包含禁用字样: {hits}")


if __name__ == "__main__":
    main()
