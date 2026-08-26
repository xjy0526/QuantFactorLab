"""Grouped backtest page for the QuantFactorLab workbench."""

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
    get_parameter,
    model_label,
    performance_caption,
    render_page_header,
    select_run,
    show_figure,
    show_table,
)


configure_page("分层回测")
run = select_run()
render_page_header(
    run,
    "分层回测",
    "读取既有 20 组与 realistic 回测产物，核对收益、换手、成本和不可交易约束。",
)

comparison = cached_table(run.run_id, "model_backtest_comparison.csv")
if comparison.empty:
    st.error("该 run 缺少模型/信号比较表，无法选择回测对象。")
    st.stop()

entities = comparison["score_column"].dropna().astype(str).tolist()
entity = st.selectbox("因子或模型分数", entities, format_func=model_label)
row = comparison.loc[comparison["score_column"].astype(str).eq(entity)].iloc[0]

recorded_groups = int(get_parameter(run, "n_groups", 20) or 20)
recorded_frequency = str(get_parameter(run, "rebalance_frequency", "daily"))
recorded_limit_policy = str(get_parameter(run, "limit_move_policy", "carry"))
recorded_suspended_policy = str(get_parameter(run, "suspended_policy", "carry"))

st.subheader("研究口径")
controls = st.columns(6)
universe = controls[0].selectbox("股票池", ["每日可交易股票池", "剔除最小 30% 市值"])
group_options = sorted({5, 10, 20, recorded_groups})
group_num = controls[1].selectbox("分组数", group_options, index=group_options.index(recorded_groups))
frequency_options = ["daily", "weekly", "monthly"]
frequency = controls[2].selectbox(
    "调仓频率",
    frequency_options,
    index=frequency_options.index(recorded_frequency) if recorded_frequency in frequency_options else 0,
)
cost_bps = controls[3].selectbox("双边费率情景", [0, 5, 10, 20], index=2)
limit_policy = controls[4].selectbox(
    "涨跌停策略",
    ["carry", "ignore"],
    index=0 if recorded_limit_policy == "carry" else 1,
)
suspended_policy = controls[5].selectbox(
    "停牌策略",
    ["carry", "ignore"],
    index=0 if recorded_suspended_policy == "carry" else 1,
)

matches_recorded = (
    group_num == recorded_groups
    and frequency == recorded_frequency
    and limit_policy == recorded_limit_policy
    and suspended_policy == recorded_suspended_policy
)
if not matches_recorded:
    st.warning(
        "当前控件组合与所选 run 的已记录配置不同。工作台不会在前端临时重跑研究；"
        "请通过 CLI 生成新 run 后再比较，以保留配置和审计证据。"
    )

st.caption(performance_caption(run))
metrics = st.columns(6)
metrics[0].metric("RankIC", format_number(row.get("RankIC_mean"), 4))
metrics[1].metric("RankIC IR", format_number(row.get("RankIC_IR")))
metrics[2].metric("Top 组年化超额", format_percent(row.get("top_group_ann_excess")))
metrics[3].metric("毛 Top-Bottom 年化", format_percent(row.get("top_bottom_gross_ann_return")))
metrics[4].metric("净 Top-Bottom 年化", format_percent(row.get("top_bottom_net_ann_return")))
metrics[5].metric("净最大回撤", format_percent(row.get("top_bottom_net_max_drawdown")))

if universe == "剔除最小 30% 市值":
    st.subheader("剔小盘稳健性")
    robust = cached_table(run.run_id, "market_cap_filter_robustness.csv")
    source_name = entity
    robust_view = robust.loc[robust.get("source_column", pd.Series(dtype=str)).astype(str).eq(source_name)].copy()
    if robust_view.empty:
        st.info("该 run 未生成此对象的剔小盘回测。")
    else:
        show_table(robust_view)
        download_csv(robust_view, f"{run.run_id}_{entity}_market_cap_robustness.csv")
    show_figure(run, ["model_robustness_metric_comparison.png"], "剔小盘稳健性指标")
else:
    st.subheader(f"{recorded_groups} 组累计超额")
    legacy_prefix = {
        "equal_weight_score": "equal_weight_model",
        "linear_score": "linear_model",
        "nonlinear_score": "nonlinear_model",
    }.get(entity, f"best_single_{entity}")
    show_figure(
        run,
        [f"{entity}_group_cumulative_excess.png", f"{legacy_prefix}_group_nav.png"],
        f"{model_label(entity)}分组累计超额收益",
    )

    top_left, top_right = st.columns(2)
    with top_left:
        st.subheader("Top-Bottom")
        show_figure(
            run,
            [f"{entity}_top_bottom_cumulative_return.png", f"{legacy_prefix}_top_bottom_nav.png"],
            f"{model_label(entity)} Top-Bottom 累计收益",
        )
    with top_right:
        st.subheader("最大回撤")
        show_figure(run, [f"{entity}_drawdown_curve.png"], f"{model_label(entity)}净值回撤")

    turnover_left, turnover_right = st.columns(2)
    with turnover_left:
        st.subheader("换手率")
        show_figure(run, [f"{entity}_turnover_series.png"], f"{model_label(entity)}双边换手率")
    with turnover_right:
        st.subheader("成本前后")
        show_figure(run, [f"{entity}_gross_vs_net_return.png"], f"{model_label(entity)}成本前后累计收益")

st.subheader(f"{cost_bps} bps 成本情景")
cost = cached_table(run.run_id, "cost_sensitivity.csv")
cost_view = cost.loc[
    cost.get("model_name", pd.Series(dtype=str)).astype(str).eq(entity)
    & pd.to_numeric(cost.get("cost_bps", pd.Series(dtype=float)), errors="coerce").eq(cost_bps)
].copy()
if cost_view.empty:
    st.info("所选成本情景未在该 run 中生成。")
else:
    show_table(cost_view)

group_returns = cached_table(run.run_id, "realistic_group_returns.csv")
group_view = group_returns.loc[group_returns.get("model_name", pd.Series(dtype=str)).astype(str).eq(entity)].copy()
download_csv(group_view, f"{run.run_id}_{entity}_group_returns.csv", "下载分组收益表")

st.info(
    "研究假设：信号使用已滞后一日的因子；收益区间为信号日收盘至下一交易日收盘。"
    "Top-Bottom 用于排序能力诊断，个股做空和涨跌停排队约束使其不等同于可直接执行的 A 股策略。"
)
