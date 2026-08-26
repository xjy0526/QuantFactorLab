"""Run history and provenance page for the QuantFactorLab workbench."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from shared import (  # noqa: E402
    cached_json,
    cached_run_catalog,
    cached_table,
    configure_page,
    download_report,
    model_label,
    render_page_header,
    select_run,
    show_table,
)
from quantfactorlab.app.artifacts import compare_run_compatibility, get_run  # noqa: E402


configure_page("运行记录")
run = select_run()
render_page_header(
    run,
    "运行记录",
    "通过 run_id 追溯 Git、完整配置、数据指纹、审计状态和研究输出。",
)

manifest = dict(run.manifest)
fingerprint = cached_json(run.run_id, "data_fingerprint.json")
audit = cached_table(run.run_id, "result_anomaly_audit.csv")

summary_columns = st.columns(6)
summary_columns[0].metric("模式", run.mode.upper())
summary_columns[1].metric("状态", run.status)
summary_columns[2].metric("完整运行", "是" if run.completed_full_run else "否")
summary_columns[3].metric("审计通过", "是" if run.all_audit_checks_passed else "否")
summary_columns[4].metric("Git", run.git_commit[:12])
summary_columns[5].metric("数据指纹", run.data_fingerprint[:12] if run.data_fingerprint else "-")

st.subheader("配置与数据身份")
config_tab, fingerprint_tab, output_tab = st.tabs(["完整配置", "数据指纹", "输出文件"])
with config_tab:
    st.json(manifest.get("parameters", {}), expanded=False)
with fingerprint_tab:
    st.json(fingerprint, expanded=False)
with output_tab:
    outputs = manifest.get("outputs", [])
    workbench_tables = manifest.get("workbench_tables", [])
    output_frame = pd.DataFrame(
        [{"类型": "核心产物", "文件": value} for value in outputs]
        + [{"类型": "工作台表", "文件": value} for value in workbench_tables]
    )
    if output_frame.empty:
        st.info("manifest 未列出输出文件。")
    else:
        show_table(output_frame)

st.subheader("审计结果")
if audit.empty:
    st.info("该 run 未生成结果审计。")
else:
    status_filter = st.multiselect(
        "审计状态",
        options=sorted(audit["status"].dropna().astype(str).unique().tolist()),
        default=sorted(audit["status"].dropna().astype(str).unique().tolist()),
    )
    audit_view = audit.loc[audit["status"].astype(str).isin(status_filter)]
    show_table(audit_view, ["check", "status", "evidence", "required_action"])

download_report(run)
st.download_button(
    "下载脱敏 manifest",
    data=json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
    file_name=f"{run.run_id}_manifest.json",
    mime="application/json",
)

st.subheader("历史 run 对比")
records = cached_run_catalog()
run_ids = [record.run_id for record in records]
selected_ids = st.multiselect("选择 2 个或更多 run", run_ids, default=[run.run_id])
selected_records = [record for run_id in selected_ids if (record := get_run(records, run_id)) is not None]

metadata = pd.DataFrame(
    [
        {
            "run_id": record.run_id,
            "模式": record.mode,
            "状态": record.status,
            "完整运行": record.completed_full_run,
            "审计通过": record.all_audit_checks_passed,
            "Git": record.git_commit[:12],
            "数据指纹": record.data_fingerprint[:12],
        }
        for record in selected_records
    ]
)
if not metadata.empty:
    show_table(metadata)

compatibility_warnings = compare_run_compatibility(selected_records)
if len(selected_records) >= 2 and compatibility_warnings:
    for warning in compatibility_warnings:
        st.warning(warning)
    st.info("因数据或研究口径不同，工作台只展示运行元数据，不生成表现横向排名。")
elif len(selected_records) >= 2:
    comparisons: list[pd.DataFrame] = []
    for record in selected_records:
        frame = cached_table(record.run_id, "model_backtest_comparison.csv").copy()
        if frame.empty:
            continue
        frame.insert(0, "run_id", record.run_id)
        frame["模型"] = frame["model_name"].map(model_label)
        comparisons.append(frame)
    if comparisons:
        comparison = pd.concat(comparisons, ignore_index=True)
        show_table(
            comparison,
            [
                "run_id",
                "模型",
                "RankIC_mean",
                "top_bottom_net_ann_return",
                "top_bottom_net_ir",
                "top_bottom_net_max_drawdown",
            ],
        )
    else:
        st.info("所选 run 没有可比较的模型结果表。")
else:
    st.caption("选择至少两个 run 后，系统会先检查数据指纹和研究配置，再决定是否展示表现比较。")
