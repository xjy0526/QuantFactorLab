"""Shared Streamlit presentation helpers for the QuantFactorLab workbench."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from quantfactorlab.app.artifacts import (  # noqa: E402
    RunRecord,
    choose_default_run,
    discover_runs,
    get_run,
    list_run_figures,
    read_run_json,
    read_run_markdown,
    read_run_table,
)


ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
PRODUCT_NAME = "QuantFactorLab｜A股多因子研究与策略评估平台"

MODEL_LABELS = {
    "best_single_factor": "最佳单因子",
    "equal_weight": "等权多因子",
    "equal_weight_model": "等权多因子",
    "equal_weight_score": "等权多因子",
    "ridge": "Ridge",
    "linear_model": "Ridge",
    "linear_score": "Ridge",
    "nonlinear": "LightGBM / Fallback",
    "nonlinear_model": "LightGBM / Fallback",
    "nonlinear_score": "LightGBM / Fallback",
}


def configure_page(title: str) -> None:
    """Apply consistent page metadata and restrained workbench styling."""

    st.set_page_config(
        page_title=f"{title} | QuantFactorLab",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root { --qf-border: #d9dee7; --qf-ink: #172033; --qf-muted: #5f6b7a; }
        .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1500px; }
        h1, h2, h3 { color: var(--qf-ink); letter-spacing: 0; }
        div[data-testid="stMetric"] { border: 1px solid var(--qf-border); padding: 0.8rem; border-radius: 6px; }
        .qf-mode { border-left: 5px solid #d18b00; background: #fff8e6; padding: 0.75rem 0.9rem; margin: 0.2rem 0 1rem; }
        .qf-mode.real { border-left-color: #17795b; background: #edf8f3; }
        .qf-mode.failed { border-left-color: #b83b3b; background: #fff1f1; }
        .qf-kicker { color: var(--qf-muted); font-size: 0.92rem; margin-bottom: 0.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=30, show_spinner=False)
def cached_run_catalog() -> list[RunRecord]:
    """Cache the lightweight run catalog while allowing new runs to appear."""

    return discover_runs(ARTIFACTS_ROOT, PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def cached_table(run_id: str, filename: str) -> pd.DataFrame:
    """Cache one immutable CSV artifact by run ID and filename."""

    record = get_run(discover_runs(ARTIFACTS_ROOT, PROJECT_ROOT), run_id)
    return read_run_table(record, filename) if record is not None else pd.DataFrame()


@st.cache_data(show_spinner=False)
def cached_json(run_id: str, filename: str) -> dict[str, object]:
    """Cache one sanitized JSON artifact."""

    record = get_run(discover_runs(ARTIFACTS_ROOT, PROJECT_ROOT), run_id)
    return read_run_json(record, filename, PROJECT_ROOT) if record is not None else {}


@st.cache_data(show_spinner=False)
def cached_markdown(run_id: str, filename: str) -> str:
    """Cache one sanitized Markdown artifact."""

    record = get_run(discover_runs(ARTIFACTS_ROOT, PROJECT_ROOT), run_id)
    return read_run_markdown(record, filename, PROJECT_ROOT) if record is not None else ""


def _run_label(record: RunRecord) -> str:
    mode = "DEMO" if record.demo_only else "REAL"
    status = "完成" if record.completed_full_run else record.status
    return f"[{mode}] {record.run_id} · {status}"


def select_run() -> RunRecord:
    """Render the global run selector and return a discovered parent run."""

    records = cached_run_catalog()
    if not records:
        st.error("未发现可读取的 artifact run。请先运行 Demo：`python code.py --config configs/demo.yaml`。")
        st.stop()
    default = choose_default_run(records)
    default_id = default.run_id if default is not None else records[0].run_id
    current_id = st.session_state.get("qf_run_id", default_id)
    if get_run(records, current_id) is None:
        current_id = default_id
    run_ids = [record.run_id for record in records]
    selected = st.sidebar.selectbox(
        "研究运行",
        options=run_ids,
        index=run_ids.index(current_id),
        format_func=lambda run_id: _run_label(get_run(records, run_id) or records[0]),
    )
    st.session_state["qf_run_id"] = selected
    record = get_run(records, selected)
    if record is None:
        st.error("所选运行已不存在，请刷新页面。")
        st.stop()
    st.sidebar.caption(f"Git：{record.git_commit[:12] if record.git_commit else 'unknown'}")
    st.sidebar.caption(f"数据指纹：{record.data_fingerprint[:12] if record.data_fingerprint else '未生成'}")
    return record


def render_run_context(record: RunRecord) -> None:
    """Make Demo/Real status and audit boundaries unmistakable on every page."""

    if record.demo_only:
        st.markdown(
            f'<div class="qf-mode"><strong>DEMO 模式</strong> · run_id={record.run_id}<br>'
            "当前为完全合成数据，只用于验证产品和工程流程，不代表真实 A 股表现。</div>",
            unsafe_allow_html=True,
        )
    elif not record.all_audit_checks_passed:
        st.markdown(
            f'<div class="qf-mode failed"><strong>REAL 模式，审计未全部通过</strong> · run_id={record.run_id}<br>'
            "结果可追溯，但收益、IR 和回撤在问题关闭前不得作为外部有效性结论。</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="qf-mode real"><strong>REAL 模式</strong> · run_id={record.run_id}<br>'
            "该运行已完成并通过当前审计；仍不等同于实盘业绩。</div>",
            unsafe_allow_html=True,
        )


def render_page_header(record: RunRecord, title: str, description: str) -> None:
    """Render a compact operational page heading and run context."""

    st.markdown(f'<div class="qf-kicker">{PRODUCT_NAME}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)
    render_run_context(record)


def get_parameter(record: RunRecord, key: str, default: object = None) -> object:
    """Read one resolved public parameter from a run manifest."""

    parameters = record.manifest.get("parameters", {})
    return parameters.get(key, default) if isinstance(parameters, dict) else default


def find_figure(record: RunRecord, candidates: Sequence[str]) -> Path | None:
    """Find the first available artifact figure from a preferred name list."""

    figures = list_run_figures(record)
    return next((figures[name] for name in candidates if name in figures), None)


def show_figure(record: RunRecord, candidates: Sequence[str], caption: str) -> None:
    """Display an existing research figure without recomputing its logic."""

    path = find_figure(record, candidates)
    if path is None:
        st.info(f"该 run 尚未生成图表：{caption}")
        return
    st.image(str(path), caption=caption, use_column_width=True)


def show_table(frame: pd.DataFrame, columns: Iterable[str] | None = None) -> None:
    """Display a result table with stable sizing and optional column selection."""

    view = frame
    if columns is not None:
        available = [column for column in columns if column in frame.columns]
        view = frame[available]
    st.dataframe(view, hide_index=True, use_container_width=True)


def download_csv(frame: pd.DataFrame, filename: str, label: str = "下载 CSV") -> None:
    """Offer a CSV export for the currently displayed artifact table."""

    if frame.empty:
        return
    st.download_button(
        label,
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
    )


def download_report(record: RunRecord) -> None:
    """Offer the sanitized run report as Markdown."""

    report = cached_markdown(record.run_id, "report.md")
    if report:
        st.download_button(
            "下载本次研究报告",
            data=report.encode("utf-8"),
            file_name=f"{record.run_id}_report.md",
            mime="text/markdown",
        )


def format_number(value: object, digits: int = 3) -> str:
    """Format one numeric metric without inventing a missing value."""

    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return "-" if pd.isna(number) else f"{float(number):.{digits}f}"


def format_percent(value: object, digits: int = 2) -> str:
    """Format one decimal return or ratio as a percentage."""

    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return "-" if pd.isna(number) else f"{float(number):.{digits}%}"


def model_label(value: object) -> str:
    """Translate canonical model identifiers for display."""

    text = str(value)
    if text.startswith("best_single") or text.startswith("oriented_"):
        return "最佳单因子"
    return MODEL_LABELS.get(text, text)


def performance_caption(record: RunRecord) -> str:
    """Return the mandatory interpretation boundary for performance panels."""

    if record.demo_only:
        return "合成 Demo 指标仅用于界面和流水线验证，不支持真实市场有效性结论。"
    if not record.all_audit_checks_passed:
        return "该 Real run 存在未关闭审计项，表现数字仅供诊断，不建议用于简历或投资决策。"
    return "历史样本外研究结果不构成收益保证；Top-Bottom 主要用于排序能力评价。"


__all__ = [
    "ARTIFACTS_ROOT",
    "MODEL_LABELS",
    "PRODUCT_NAME",
    "PROJECT_ROOT",
    "cached_json",
    "cached_markdown",
    "cached_run_catalog",
    "cached_table",
    "configure_page",
    "download_csv",
    "download_report",
    "find_figure",
    "format_number",
    "format_percent",
    "get_parameter",
    "model_label",
    "performance_caption",
    "render_page_header",
    "render_run_context",
    "select_run",
    "show_figure",
    "show_table",
]
