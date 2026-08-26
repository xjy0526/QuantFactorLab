"""Model comparison page for the QuantFactorLab workbench."""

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
    model_label,
    performance_caption,
    render_page_header,
    select_run,
    show_figure,
    show_table,
)


configure_page("模型比较")
run = select_run()
render_page_header(
    run,
    "模型比较",
    "在共同股票池、同一标签和同一交易假设下比较最佳单因子、等权、Ridge 与非线性模型。",
)
st.caption(performance_caption(run))

comparison = cached_table(run.run_id, "model_backtest_comparison.csv")
if comparison.empty:
    st.error("该 run 缺少 `model_backtest_comparison.csv`。")
    st.stop()

comparison_view = comparison.copy()
comparison_view.insert(0, "模型", comparison_view["model_name"].map(model_label))
core_columns = [
    "模型",
    "RankIC_mean",
    "RankIC_IR",
    "top_group_ann_excess",
    "top_bottom_gross_ann_return",
    "top_bottom_net_ann_return",
    "top_bottom_net_ir",
    "top_bottom_net_max_drawdown",
    "average_two_way_turnover",
    "prediction_coverage",
    "fit_seconds",
    "backtest_seconds",
]
show_table(comparison_view, core_columns)
download_csv(comparison_view, f"{run.run_id}_model_comparison.csv")

metric = st.selectbox(
    "对比指标",
    [
        "RankIC_mean",
        "RankIC_IR",
        "top_group_ann_excess",
        "top_bottom_net_ann_return",
        "top_bottom_net_ir",
        "top_bottom_net_max_drawdown",
        "average_two_way_turnover",
    ],
)
metric_frame = comparison_view[["模型", metric]].copy()
metric_frame[metric] = pd.to_numeric(metric_frame[metric], errors="coerce")
st.bar_chart(metric_frame.set_index("模型")[metric])

figure_left, figure_right = st.columns(2)
with figure_left:
    st.subheader("累计收益比较")
    show_figure(run, ["model_top_bottom_comparison.png"], "模型 Top-Bottom 累计收益")
with figure_right:
    st.subheader("关键指标")
    show_figure(run, ["model_metric_comparison.png"], "模型关键指标比较")

st.subheader("模型预测指标")
prediction = cached_table(run.run_id, "model_prediction_metrics.csv")
if prediction.empty:
    st.info("该 run 未沉淀模型预测指标。")
else:
    show_table(
        prediction,
        ["model", "split", "sample_count", "IC_mean", "RankIC_mean", "IC_IR", "RankIC_IR", "target_mode"],
    )
    st.caption("MSE/MAE 不用于比较等权分数与回归模型；主要依据为 IC、RankIC、分层收益、回撤与换手。")

st.subheader("特征解释")
importance_type = (
    st.segmented_control(
        "模型",
        options=["Ridge 标准化系数", "非线性特征重要性"],
        default="Ridge 标准化系数",
    )
    if hasattr(st, "segmented_control")
    else st.radio(
        "模型",
        ["Ridge 标准化系数", "非线性特征重要性"],
        horizontal=True,
    )
)
importance_file = (
    "ridge_standardized_coefficients.csv"
    if importance_type == "Ridge 标准化系数"
    else "nonlinear_feature_importance.csv"
)
importance = cached_table(run.run_id, importance_file)
if importance.empty:
    st.info("该 run 未沉淀所选模型的特征重要性。")
else:
    importance = importance.sort_values("absolute_importance", ascending=False).head(15)
    chart_column = "importance" if "importance" in importance.columns else "absolute_importance"
    st.bar_chart(importance.set_index("feature")[chart_column])
    show_table(importance)
    download_csv(importance, f"{run.run_id}_{importance_file}")

st.subheader("分年份稳定性")
annual = cached_table(run.run_id, "annual_stability.csv")
if annual.empty:
    st.info("该 run 未生成年度切片。")
else:
    annual_view = annual.copy()
    annual_view["模型"] = annual_view["model_name"].map(model_label)
    show_table(annual_view, ["模型", "slice", "days", "ann_return", "ir", "max_drawdown", "win_rate"])

st.subheader("模型限制")
model_card = cached_json(run.run_id, "model_card.json")
limitations = model_card.get("known_limitations", model_card.get("limitations", []))
if isinstance(limitations, list) and limitations:
    st.markdown("\n".join(f"- {item}" for item in limitations))
else:
    st.markdown(
        "- 特征重要性表示预测关联，不代表因果关系。\n"
        "- LightGBM 缺失时使用 HistGradientBoostingRegressor，后端必须随 run 一并披露。\n"
        "- 测试集只用于最终评价；不得根据本页结果反向筛选因子。\n"
        "- Top-Bottom 不等同于可直接交易的 A 股多空组合。"
    )
