"""Robustness analysis page for the QuantFactorLab workbench."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from shared import (  # noqa: E402
    cached_table,
    configure_page,
    download_csv,
    get_parameter,
    model_label,
    performance_caption,
    render_page_header,
    select_run,
    show_figure,
    show_table,
)


configure_page("稳健性分析")
run = select_run()
render_page_header(
    run,
    "稳健性分析",
    "按年份、市值、市场状态、成本和研究配置检查结果对特定样本口径的敏感性。",
)
st.caption(performance_caption(run))

year_tab, size_tab, industry_tab, regime_tab, cost_tab, frequency_tab, parameter_tab = st.tabs(
    ["分年份", "分市值", "分行业", "市场状态", "交易成本", "调仓频率", "参数敏感性"]
)

with year_tab:
    annual = cached_table(run.run_id, "annual_stability.csv")
    if annual.empty:
        st.info("该 run 未生成年度稳定性表。")
    else:
        view = annual.copy()
        view["模型"] = view["model_name"].map(model_label)
        chart = view.pivot_table(index="slice", columns="模型", values="ann_return", aggfunc="first")
        st.bar_chart(chart)
        show_table(view, ["模型", "slice", "days", "ann_return", "ir", "max_drawdown", "win_rate"])
        download_csv(view, f"{run.run_id}_annual_stability.csv")
        show_figure(run, ["nonlinear_score_yearly_performance.png"], "非线性模型分年份表现")

with size_tab:
    market_cap = cached_table(run.run_id, "market_cap_filter_robustness.csv")
    if market_cap.empty:
        st.info("该 run 未生成市值过滤稳健性结果。")
    else:
        market_cap = market_cap.copy()
        market_cap["模型"] = market_cap["model_name"].map(model_label)
        show_table(
            market_cap,
            [
                "模型",
                "market_cap_filter_quantile",
                "ideal_top_bottom_ann_return",
                "robust_top_bottom_ann_return_gross",
                "robust_top_bottom_ir_gross",
                "top_bottom_ann_return_cost_10bps",
                "top_bottom_ir_cost_10bps",
            ],
        )
        download_csv(market_cap, f"{run.run_id}_market_cap_robustness.csv")
        show_figure(run, ["model_robustness_metric_comparison.png"], "剔除小市值股票后的稳健性")

with industry_tab:
    industry = cached_table(run.run_id, "industry_stability.csv")
    if industry.empty:
        st.info("该 run 未生成分行业回测。工作台不会用当前截面行业标签临时回填历史结果。")
    else:
        show_table(industry)
        download_csv(industry, f"{run.run_id}_industry_stability.csv")

with regime_tab:
    regime = cached_table(run.run_id, "market_regime_stability.csv")
    if regime.empty:
        st.info("该 run 未生成透明规则下的牛市、熊市和震荡期切片。")
    else:
        regime = regime.copy()
        regime["模型"] = regime["model_name"].map(model_label)
        show_table(regime)
        download_csv(regime, f"{run.run_id}_market_regime_stability.csv")

with cost_tab:
    cost = cached_table(run.run_id, "cost_sensitivity.csv")
    if cost.empty:
        st.info("该 run 未生成成本敏感性表。")
    else:
        metric = st.selectbox("成本指标", ["ann_return", "ir", "max_drawdown"], key="cost_metric")
        cost_view = cost.copy()
        cost_view["模型"] = cost_view["model_name"].map(model_label)
        chart = cost_view.pivot_table(index="cost_bps", columns="模型", values=metric, aggfunc="first")
        st.line_chart(chart)
        show_table(cost_view, ["模型", "cost_bps", "ann_return", "ir", "max_drawdown"])
        st.caption(
            f"本 run 的印花税参数为 {get_parameter(run, 'stamp_duty_bps', 0)} bps；"
            "表中 cost_bps 为额外情景费率，解释时必须与印花税一并披露。"
        )
        download_csv(cost_view, f"{run.run_id}_cost_sensitivity.csv")
        show_figure(run, ["model_top_bottom_comparison_cost_adjusted.png"], "成本调整后 Top-Bottom 对比")

with frequency_tab:
    frequency = cached_table(run.run_id, "rebalance_frequency_sensitivity.csv")
    recorded = get_parameter(run, "rebalance_frequency", "unknown")
    st.metric("当前 run 调仓频率", str(recorded))
    if frequency.empty:
        st.info("该 run 只沉淀了当前调仓频率。需要通过 CLI 分别生成 daily、weekly、monthly run 后再做同口径比较。")
    else:
        show_table(frequency)
        download_csv(frequency, f"{run.run_id}_rebalance_frequency_sensitivity.csv")

with parameter_tab:
    sensitivity = cached_table(run.run_id, "factor_parameter_sensitivity.csv")
    if sensitivity.empty:
        st.info("该 run 未生成因子参数网格结果；避免在测试集上事后调窗口以追求更好表现。")
    else:
        factor_options = sensitivity["factor_name"].dropna().astype(str).unique().tolist()
        selected_factor = st.selectbox("因子", factor_options, key="sensitivity_factor")
        view = sensitivity.loc[sensitivity["factor_name"].astype(str).eq(selected_factor)]
        show_table(view)
        download_csv(view, f"{run.run_id}_{selected_factor}_parameter_sensitivity.csv")

st.warning(
    "稳健性结果只用于最终展示和解释，不参与因子筛选、方向判断或模型调参。发现某个切片表现更好，不应反向修改测试期参数。"
)
