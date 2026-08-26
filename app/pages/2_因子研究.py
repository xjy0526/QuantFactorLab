"""Factor research page for the QuantFactorLab workbench."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from shared import (  # noqa: E402
    cached_table,
    configure_page,
    download_csv,
    format_number,
    format_percent,
    performance_caption,
    render_page_header,
    select_run,
    show_figure,
    show_table,
)


configure_page("因子研究")
run = select_run()
render_page_header(
    run,
    "因子研究",
    "查询因子元数据、处理轨迹、训练验证期单因子证据和相关性结构。",
)

definitions = cached_table(run.run_id, "factor_definition.csv")
summary = cached_table(run.run_id, "single_factor_summary.csv")
stage_stats = cached_table(run.run_id, "factor_preprocess_stage_stats.csv")
if definitions.empty:
    st.error("该 run 缺少 `factor_definition.csv`。")
    st.stop()

category_options = ["全部", *sorted(definitions["category"].dropna().astype(str).unique().tolist())]
category = st.selectbox("因子类别", category_options)
available = definitions if category == "全部" else definitions.loc[definitions["category"].astype(str).eq(category)]
display_names = (
    available.set_index(available["factor_name"].astype(str))["display_name"].astype(str).to_dict()
    if "display_name" in available.columns
    else {}
)
factor_name = st.selectbox(
    "选择因子",
    available["factor_name"].astype(str).tolist(),
    format_func=lambda name: f"{name} · {display_names.get(name, name)}",
)
factor = definitions.loc[definitions["factor_name"].astype(str).eq(factor_name)].iloc[0]

st.subheader("因子定义")
definition_columns = st.columns([1, 1, 1, 1])
definition_columns[0].metric("类别", str(factor.get("category", "-")))
definition_columns[1].metric("回看窗口", str(factor.get("lookback_window", "-")))
definition_columns[2].metric("最低有效样本", str(factor.get("min_valid_samples", "-")))
definition_columns[3].metric("原始方向", str(factor.get("direction", "-")))
st.code(str(factor.get("formula", "未记录公式")), language=None)
st.write(str(factor.get("economic_logic", factor.get("description", "未记录经济含义"))))
details = pd.DataFrame(
    [
        {"项目": "所需字段", "内容": str(factor.get("required_columns", "-"))},
        {"项目": "频率", "内容": str(factor.get("expected_frequency", "-"))},
        {"项目": "版本", "内容": str(factor.get("version", "-"))},
        {"项目": "可能失效场景", "内容": str(factor.get("failure_scenarios", "-"))},
        {"项目": "Demo 可验证", "内容": str(factor.get("demo_validatable", "-"))},
    ]
)
show_table(details)

st.subheader("分布与预处理轨迹")
factor_stages = stage_stats.loc[stage_stats.get("factor", pd.Series(dtype=str)).astype(str).eq(factor_name)].copy()
if factor_stages.empty:
    st.info("该 run 未沉淀因子处理阶段统计；页面不会读取全量股票面板临时重算。")
else:
    factor_stages["missing_rate"] = pd.to_numeric(factor_stages["nan_count"], errors="coerce").div(
        pd.to_numeric(factor_stages["rows"], errors="coerce").replace(0, pd.NA)
    )
    stage_left, stage_right = st.columns([1, 1.35])
    with stage_left:
        chart = factor_stages.set_index("stage")[["std", "max_abs"]].apply(pd.to_numeric, errors="coerce")
        st.bar_chart(chart)
        st.caption("图中展示各处理阶段的截面尺度摘要，不是逐股票原始数据直方图。")
    with stage_right:
        show_table(
            factor_stages,
            ["stage", "non_null_count", "missing_rate", "infinite_count", "mean", "std", "max_abs"],
        )
        download_csv(factor_stages, f"{run.run_id}_{factor_name}_preprocess.csv")

st.subheader("单因子训练验证证据")
st.caption(performance_caption(run))
factor_summary = summary.loc[summary.get("factor_name", pd.Series(dtype=str)).astype(str).eq(factor_name)].copy()
if factor_summary.empty:
    st.info("该因子没有单因子评价结果。")
else:
    row = factor_summary.iloc[0]
    metrics = st.columns(5)
    metrics[0].metric("覆盖率", format_percent(row.get("coverage")))
    metrics[1].metric("RankIC 均值", format_number(row.get("RankIC_mean"), 4))
    metrics[2].metric("RankIC IR", format_number(row.get("RankIC_IR")))
    metrics[3].metric("Top-Bottom 年化", format_percent(row.get("top_bottom_ann_return")))
    metrics[4].metric("Top-Bottom IR", format_number(row.get("top_bottom_ir")))
    download_csv(factor_summary, f"{run.run_id}_{factor_name}_summary.csv", "导出该因子结果")

rank_metric = st.selectbox("因子横截面对比指标", ["RankIC_mean", "RankIC_IR", "top_bottom_ir"])
if not summary.empty and rank_metric in summary.columns:
    ranking = summary[["factor_name", rank_metric]].copy()
    ranking[rank_metric] = pd.to_numeric(ranking[rank_metric], errors="coerce")
    ranking = ranking.dropna().sort_values(rank_metric, key=lambda values: values.abs(), ascending=False).head(15)
    st.bar_chart(ranking.set_index("factor_name")[rank_metric])

st.subheader("因子相关性")
show_figure(run, ["factor_corr_heatmap.png"], "入选因子训练期相关性热力图")

st.subheader("分年份稳定性")
annual = cached_table(run.run_id, "annual_stability.csv")
best_factor_rows = annual.loc[
    annual.get("model_name", pd.Series(dtype=str)).astype(str).str.contains("best_single", case=False, na=False)
].copy()
if best_factor_rows.empty:
    st.info("该 run 未生成当前因子的逐年切片；分年份结果不会在前端临时重算。")
else:
    st.caption("现有 artifact 仅沉淀最佳单因子的逐年切片。")
    show_table(best_factor_rows)

download_csv(
    definitions.loc[definitions["factor_name"].astype(str).eq(factor_name)],
    f"{factor_name}_definition.csv",
    "导出因子定义",
)
