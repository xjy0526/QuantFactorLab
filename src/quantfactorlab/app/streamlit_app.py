"""Streamlit dashboard for the sanitized public research artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

MODEL_LABELS = {
    "best_single_factor": "最佳单因子",
    "equal_weight_model": "等权多因子",
    "linear_model": "Ridge",
    "nonlinear_model": "LightGBM",
}


@st.cache_data
def read_result(name: str) -> pd.DataFrame:
    """Read a sanitized result table from docs/results."""

    path = RESULTS_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def show_image(name: str, caption: str) -> None:
    """Render a result chart when available."""

    path = FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"图表尚未生成：{name}")


def percent(value: object) -> str:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return "-" if pd.isna(number) else f"{number:.2%}"


def number(value: object) -> str:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return "-" if pd.isna(parsed) else f"{parsed:.2f}"


def overview_page() -> None:
    comparison = read_result("model_backtest_comparison.csv")
    st.header("研究概览")
    st.caption("本地 A 股日频数据｜32 个价量因子｜20 组截面回测｜2017-2018 样本外测试")
    if comparison.empty:
        st.warning("未找到公开模型比较结果。")
        return

    ir_values = pd.to_numeric(comparison["top_bottom_ir"], errors="coerce")
    best = comparison.loc[ir_values.idxmax()]
    cols = st.columns(4)
    cols[0].metric("测试交易日", int(best.get("valid_days", 0)))
    cols[1].metric("最高 Top-Bottom IR", number(best.get("top_bottom_ir")))
    cols[2].metric("对应年化收益", percent(best.get("top_bottom_ann_return")))
    rank_ic = pd.to_numeric(pd.Series([best.get("RankIC_mean")]), errors="coerce").iloc[0]
    cols[3].metric("RankIC 均值", "-" if pd.isna(rank_ic) else f"{rank_ic:.4f}")
    show_image("model_top_bottom_comparison.png", "测试集模型 Top-Bottom 累计收益对比")


def factor_page() -> None:
    summary = read_result("single_factor_summary.csv")
    selected = read_result("selected_factors.csv")
    st.header("因子研究")
    if not summary.empty:
        metric = st.selectbox(
            "排序指标",
            ["top_bottom_ir", "top_bottom_ann_return", "RankIC_mean", "RankIC_IR"],
            index=0,
        )
        view = summary.copy()
        view[metric] = pd.to_numeric(view[metric], errors="coerce")
        view = view.sort_values(metric, key=lambda values: values.abs(), ascending=False).head(15)
        st.bar_chart(view.set_index("factor_name")[metric], horizontal=True)
        st.dataframe(
            view[["factor_name", "coverage", "RankIC_mean", "RankIC_IR", "top_bottom_ann_return", "top_bottom_ir"]],
            hide_index=True,
            width="stretch",
        )
    if not selected.empty:
        st.subheader("入选因子与方向")
        st.dataframe(
            selected[["original_factor_name", "oriented_factor_name", "direction", "direction_value"]],
            hide_index=True,
            width="stretch",
        )
    show_image("factor_corr_heatmap.png", "入选因子相关性热力图")


def model_page() -> None:
    comparison = read_result("model_backtest_comparison.csv")
    predictions = read_result("model_prediction_metrics.csv")
    st.header("模型比较")
    if not comparison.empty:
        view = comparison.copy()
        view["model"] = view["model_name"].map(MODEL_LABELS).fillna(view["model_name"])
        display = view[
            ["model", "top_bottom_ann_return", "top_bottom_ir", "top_bottom_max_drawdown", "RankIC_mean", "RankIC_IR"]
        ]
        st.dataframe(display, hide_index=True, width="stretch")
    if not predictions.empty:
        st.subheader("预测指标")
        st.dataframe(predictions, hide_index=True, width="stretch")
    show_image("model_metric_comparison.png", "测试集模型关键指标")


def robustness_page() -> None:
    robust = read_result("model_backtest_comparison_robust.csv")
    st.header("稳健性检验")
    st.caption("剔除每日市值最小 30% 股票，并按组合换手扣除交易费用。")
    if not robust.empty:
        view = robust.copy()
        view["model"] = view["model_name"].map(MODEL_LABELS).fillna(view["model_name"])
        cols = [
            "model",
            "ideal_top_bottom_ann_return",
            "ideal_top_bottom_ir",
            "robust_top_bottom_ann_return_gross",
            "robust_top_bottom_ir_gross",
            "top_bottom_ann_return_cost_10bps",
            "top_bottom_ir_cost_10bps",
        ]
        st.dataframe(view[cols], hide_index=True, width="stretch")
    show_image("model_robustness_metric_comparison.png", "剔小盘与交易成本稳健性比较")


def main() -> None:
    st.set_page_config(page_title="QuantFactorLab", layout="wide")
    st.title("QuantFactorLab")
    st.write("A 股多因子研究与策略评估平台")
    page = st.sidebar.radio("研究模块", ["研究概览", "因子研究", "模型比较", "稳健性检验"])
    {
        "研究概览": overview_page,
        "因子研究": factor_page,
        "模型比较": model_page,
        "稳健性检验": robustness_page,
    }[page]()


if __name__ == "__main__":
    main()
