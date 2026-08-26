"""Data quality page for the QuantFactorLab workbench."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from shared import (  # noqa: E402
    cached_json,
    cached_table,
    configure_page,
    download_csv,
    format_percent,
    render_page_header,
    select_run,
    show_table,
)


configure_page("数据质量")
run = select_run()
render_page_header(
    run,
    "数据质量",
    "查看字段覆盖、样本过滤、主辅数据时点合并和可解释的数据质量告警。",
)

quality = cached_json(run.run_id, "data_quality.json")
if not quality:
    st.error("该 run 缺少 `data_quality.json`，无法展示数据质量结果。")
    st.stop()

top = st.columns(5)
top[0].metric("记录数", f"{int(quality.get('record_count', 0) or 0):,}")
top[1].metric("股票数", f"{int(quality.get('stock_count', 0) or 0):,}")
top[2].metric("起始日期", str(quality.get("actual_min_date", "-")))
top[3].metric("结束日期", str(quality.get("actual_max_date", "-")))
top[4].metric("重复 date/code", f"{int(quality.get('duplicate_key_count', 0) or 0):,}")

st.subheader("字段覆盖与缺失率")
field_mapping = cached_table(run.run_id, "field_mapping.csv")
missing_rate = quality.get("missing_rate", {})
missing_frame = (
    pd.DataFrame([{"字段": field, "缺失率": value} for field, value in missing_rate.items()]).sort_values(
        "缺失率", ascending=False
    )
    if isinstance(missing_rate, dict)
    else pd.DataFrame()
)
left, right = st.columns([1, 1.35])
with left:
    if missing_frame.empty:
        st.info("该 run 未记录逐字段缺失率。")
    else:
        st.bar_chart(missing_frame.set_index("字段")["缺失率"])
        download_csv(missing_frame, f"{run.run_id}_missing_rate.csv")
with right:
    if field_mapping.empty:
        st.info("该 run 未沉淀字段映射表。")
    else:
        show_table(
            field_mapping,
            ["standard_field", "source_column", "dtype", "unit", "required", "nullable"],
        )

st.subheader("样本过滤漏斗")
filter_steps = quality.get("filter_steps", [])
filter_frame = pd.DataFrame(filter_steps) if isinstance(filter_steps, list) else pd.DataFrame()
if filter_frame.empty:
    st.info("该 run 未记录过滤步骤。")
else:
    funnel_left, funnel_right = st.columns([1.15, 1])
    with funnel_left:
        st.bar_chart(filter_frame.set_index("step")["after"])
    with funnel_right:
        show_table(filter_frame, ["step", "before", "after", "removed"])

st.subheader("异常与交易状态样本")
counts = [
    ("非法价格", "invalid_price_count"),
    ("OHLC 逻辑异常", "ohlc_logic_error_count"),
    ("成交量异常", "invalid_volume_count"),
    ("成交额异常", "invalid_amount_count"),
    ("ST", "st_count"),
    ("停牌", "suspended_count"),
    ("新股", "new_stock_count"),
    ("涨停", "limit_up_count"),
    ("跌停", "limit_down_count"),
]
count_columns = st.columns(5)
for index, (label, key) in enumerate(counts):
    count_columns[index % 5].metric(label, f"{int(quality.get(key, 0) or 0):,}")

st.subheader("行业与市值数据")
coverage_columns = st.columns(2)
coverage_columns[0].metric("行业覆盖率", format_percent(quality.get("industry_coverage")))
coverage_columns[1].metric("市值覆盖率", format_percent(quality.get("market_cap_coverage")))
supplemental = cached_table(run.run_id, "supplemental_merge_audit.csv")
if supplemental.empty:
    st.info("该 run 未沉淀辅助数据合并审计表。")
else:
    show_table(
        supplemental,
        ["supplemental_type", "found", "rows", "coverage_ratio", "time_aligned", "merge_method", "notes"],
    )

st.subheader("数据质量告警")
audit = cached_table(run.run_id, "result_anomaly_audit.csv")
if audit.empty:
    st.info("该 run 未生成结果审计表。")
else:
    quality_checks = {
        "duplicate_daily_keys",
        "adjustment_source",
        "return_label_adjustment_consistency",
        "tradability_field_coverage",
        "point_in_time_supplemental_merge",
        "signal_label_alignment",
    }
    view = audit.loc[audit["check"].isin(quality_checks)].copy()
    show_table(view, ["check", "status", "evidence", "required_action"])
    if view.get("status", pd.Series(dtype=str)).eq("fail").any():
        st.error("存在数据口径 fail。相关收益表现不得进入外部结论。")
    elif view.get("status", pd.Series(dtype=str)).ne("pass").any():
        st.warning("存在需要解释的数据质量 warning。")

download_csv(pd.DataFrame([quality]), f"{run.run_id}_data_quality.csv", "下载数据质量摘要")
