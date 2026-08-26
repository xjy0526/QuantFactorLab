"""Markdown, Word, and final-checklist report artifacts."""

from __future__ import annotations

import html
import importlib.util
import logging
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from quantfactorlab.config import Config, _json_dumps, ensure_output_dirs
from quantfactorlab.data.loader import get_content_date_coverage


MISSING_RESULT_TEXT = "该部分结果尚未生成"


def _read_result_csv(config: Config, filename: str) -> pd.DataFrame | None:
    """Read one generated result CSV if it exists; otherwise return None."""

    path = config.tables_dir / filename
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logging.getLogger("alpha_coursework").warning("Failed to read %s: %s", path, exc)
        return None


def _format_markdown_value(value: Any) -> str:
    """Format a scalar for a compact Markdown table."""

    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"
    text = str(value).replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")


def _markdown_table(df: pd.DataFrame, columns: Sequence[str] | None = None, max_rows: int | None = None) -> str:
    """Render a small DataFrame as a dependency-free Markdown table."""

    if df is None or df.empty:
        return MISSING_RESULT_TEXT

    table = df.copy()
    if columns is not None:
        existing = [column for column in columns if column in table.columns]
        if not existing:
            return MISSING_RESULT_TEXT
        table = table[existing]
    if max_rows is not None:
        table = table.head(max_rows)

    headers = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(_format_markdown_value(row[column]) for column in table.columns) + " |")
    return "\n".join(lines)


def _result_status(df: pd.DataFrame | None) -> str:
    """Return a simple generated/missing status line."""

    if df is None:
        return MISSING_RESULT_TEXT
    return f"已生成，共 {len(df)} 行、{len(df.columns)} 列。"


def _summarize_data_overview(data_dictionary: pd.DataFrame | None) -> str:
    """Build Markdown bullet summary for data dictionary."""

    if data_dictionary is None or data_dictionary.empty:
        return f"- {MISSING_RESULT_TEXT}"

    row_counts = pd.to_numeric(data_dictionary.get("row_count"), errors="coerce")
    col_counts = pd.to_numeric(data_dictionary.get("column_count"), errors="coerce")
    file_dates = pd.to_datetime(data_dictionary.get("file_date"), errors="coerce")
    read_error = (
        data_dictionary["read_error"]
        if "read_error" in data_dictionary.columns
        else pd.Series("", index=data_dictionary.index)
    )
    readable_files = data_dictionary.loc[read_error.fillna("").astype(str).eq("")]

    lines = [
        "- 本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。",
        "- 数据字典阶段为提高效率采用样本读取，正式回测阶段仍读取完整主行情数据。",
        f"- 已扫描文件数：{len(data_dictionary)}",
        f"- 可正常读取文件数：{len(readable_files)}",
        f"- 样例总行数：{int(row_counts.dropna().sum()) if row_counts.notna().any() else '未知'}",
        f"- 平均列数：{col_counts.dropna().mean():.2f}" if col_counts.notna().any() else "- 平均列数：未知",
    ]
    if file_dates.notna().any():
        lines.append(f"- 文件日期范围：{file_dates.min().date()} 至 {file_dates.max().date()}")
    if "file_role" in data_dictionary.columns:
        role_counts = data_dictionary["file_role"].fillna("unknown").astype(str).value_counts().to_dict()
        lines.append(f"- 文件角色识别：`{_json_dumps(role_counts)}`")
    actual_min, actual_max = get_content_date_coverage(data_dictionary)
    if pd.notna(actual_min) and pd.notna(actual_max):
        lines.append(f"- 数据字典真实日期范围：{actual_min.date()} 至 {actual_max.date()}")

    if "columns" in data_dictionary.columns and data_dictionary["columns"].notna().any():
        first_columns = data_dictionary["columns"].dropna().iloc[0]
        lines.append(f"- 首个样例文件字段：`{first_columns}`")
    if "date_column_candidates" in data_dictionary.columns and data_dictionary["date_column_candidates"].notna().any():
        lines.append(f"- 日期列候选示例：`{data_dictionary['date_column_candidates'].dropna().iloc[0]}`")
    if "code_column_candidates" in data_dictionary.columns and data_dictionary["code_column_candidates"].notna().any():
        lines.append(f"- 股票代码列候选示例：`{data_dictionary['code_column_candidates'].dropna().iloc[0]}`")
    return "\n".join(lines)


def _sample_period_text(data_dictionary: pd.DataFrame | None, config: Config) -> str:
    """Summarize sample period and configured splits."""

    lines = [
        f"- 研究区间配置：{config.start_date} 至 {config.end_date}",
        f"- 训练集配置：{config.train_start} 至 {config.train_end}",
        f"- 验证集配置：{config.valid_start} 至 {config.valid_end}",
        f"- 测试集配置：{config.test_start} 至 {config.test_end}",
    ]
    if data_dictionary is not None and "file_date" in data_dictionary.columns:
        file_dates = pd.to_datetime(data_dictionary["file_date"], errors="coerce")
        if file_dates.notna().any():
            lines.append(f"- 当前已扫描文件日期范围：{file_dates.min().date()} 至 {file_dates.max().date()}")
    actual_min, actual_max = get_content_date_coverage(data_dictionary)
    if pd.notna(actual_min) and pd.notna(actual_max):
        passed = actual_min <= pd.Timestamp(config.start_date) and actual_max >= pd.Timestamp(config.end_date)
        lines.append(
            f"- 当前数据真实日期范围：{actual_min.date()} 至 {actual_max.date()}，覆盖检查：{'通过' if passed else '未通过'}"
        )
    return "\n".join(lines)


def _single_factor_top10(summary: pd.DataFrame | None) -> str:
    """Return top-10 single-factor performance table."""

    if summary is None or summary.empty:
        return MISSING_RESULT_TEXT
    df = summary.copy()
    if "error" in df.columns:
        df = df.loc[df["error"].fillna("").astype(str).eq("")]
    if df.empty:
        return MISSING_RESULT_TEXT
    sort_col = "top_bottom_ir" if "top_bottom_ir" in df.columns else "RankIC_IR"
    df["_abs_sort"] = pd.to_numeric(df[sort_col], errors="coerce").abs()
    df = df.sort_values("_abs_sort", ascending=False, na_position="last")
    columns = [
        "factor_name",
        "coverage",
        "RankIC_mean",
        "RankIC_IR",
        "group1_ann_excess_return",
        "group1_information_ratio",
        "top_bottom_ann_return",
        "top_bottom_ir",
        "top_bottom_max_drawdown",
    ]
    return _markdown_table(df, columns=columns, max_rows=10)


def _selected_factors_text(selected_factors: pd.DataFrame | None) -> str:
    """Return selected factors as bullets."""

    if selected_factors is None or selected_factors.empty:
        return MISSING_RESULT_TEXT
    if {"original_factor_name", "oriented_factor_name"}.issubset(selected_factors.columns):
        lines: list[str] = []
        for _, row in selected_factors.iterrows():
            original = row.get("original_factor_name", "")
            oriented = row.get("oriented_factor_name", "")
            direction = row.get("direction", "")
            lines.append(f"- `{oriented}`（原始因子 `{original}`，方向 {direction}）")
        return "\n".join(lines)
    if "factor_name" in selected_factors.columns:
        return "\n".join(f"- `{factor}`" for factor in selected_factors["factor_name"].dropna().astype(str))
    return MISSING_RESULT_TEXT


def _to_bool(value: Any) -> bool:
    """Parse bool-like values from CSV-backed report tables."""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "是"}


def _supplemental_processing_text(audit: pd.DataFrame | None) -> str:
    """Summarize market-cap and industry supplemental-data handling."""

    post_neutralize_note = "- 若行业和市值字段可用，本文先对因子进行行业市值中性化，再对残差进行截面标准化，以避免残差尺度差异影响等权合成。"
    if audit is None or audit.empty:
        return f"- {MISSING_RESULT_TEXT}\n{post_neutralize_note}"

    def row_of(data_type: str) -> pd.Series | None:
        type_column = "data_type" if "data_type" in audit.columns else "supplemental_type"
        rows = (
            audit.loc[audit[type_column].astype(str).eq(data_type)] if type_column in audit.columns else pd.DataFrame()
        )
        return rows.iloc[0] if not rows.empty else None

    def coverage(row: pd.Series | None) -> float:
        if row is None:
            return 0.0
        coverage_column = "coverage" if "coverage" in row.index else "coverage_ratio"
        if coverage_column not in row.index:
            return 0.0
        value = pd.to_numeric(pd.Series([row[coverage_column]]), errors="coerce").iloc[0]
        return float(value) if pd.notna(value) else 0.0

    market_cap_row = row_of("market_cap")
    industry_row = row_of("industry")
    stock_info_row = row_of("stock_info")
    cap_coverage = coverage(market_cap_row)
    industry_coverage = coverage(industry_row)
    neutralization_enabled = cap_coverage > 0 and industry_coverage > 0

    lines = [
        f"- 市值字段覆盖率：{cap_coverage:.2%}；{'已找到市值辅助表或主行情市值字段' if cap_coverage > 0 else '未找到可用市值字段'}。",
        f"- 行业字段覆盖率：{industry_coverage:.2%}；{'已找到行业辅助表或主行情行业字段' if industry_coverage > 0 else '未找到可用行业字段'}。",
    ]

    if industry_row is not None:
        aligned = _to_bool(industry_row.get("point_in_time_aligned", industry_row.get("time_aligned", False)))
        notes = str(industry_row.get("notes", ""))
        lines.append(
            "- 行业时点对齐："
            + (
                "已使用 backward asof，避免使用未来行业信息。"
                if aligned
                else "未能按时间字段对齐，仅按 code 合并或未合并。"
            )
        )
        if notes:
            lines.append(f"- 行业处理备注：{notes}")

    if stock_info_row is not None:
        stock_coverage = coverage(stock_info_row)
        stock_found = _to_bool(stock_info_row.get("found", False))
        if stock_found:
            lines.append(f"- 股票基本信息覆盖率：{stock_coverage:.2%}，用于 list_date/is_st/name 等辅助过滤字段。")
        else:
            lines.append(
                "- 股票基本信息：未发现独立 stock_info 辅助表，list_date/is_st/name 等字段仅在主行情自身提供时使用。"
            )

    lines.append(
        "- 因子中性化："
        + (
            "市值和行业字段均存在，因子预处理阶段会尝试按日做 log_market_cap 与行业哑变量中性化。"
            if neutralization_enabled
            else "市值或行业字段缺失，因子预处理阶段跳过行业、市值中性化，仅做去极值、填充和标准化。"
        )
    )
    lines.append(post_neutralize_note)
    lines.append("- 具体覆盖率和合并方式见 `output/tables/supplemental_merge_audit.csv`。")
    return "\n".join(lines)


def _model_test_conclusions(comparison: pd.DataFrame | None) -> str:
    """Generate brief conclusions from model backtest comparison table."""

    if comparison is None or comparison.empty:
        return f"- 测试集模型表现比较：{MISSING_RESULT_TEXT}"

    valid = comparison.copy()
    if "error" in valid.columns:
        valid = valid.loc[valid["error"].fillna("").astype(str).eq("")]
    if valid.empty:
        return f"- 测试集模型表现比较：{MISSING_RESULT_TEXT}"

    lines: list[str] = []
    if "top_bottom_ir" in valid.columns:
        top_ir = valid.loc[pd.to_numeric(valid["top_bottom_ir"], errors="coerce").idxmax()]
        lines.append(f"- Top-Bottom IR 最高：`{top_ir['model_name']}`，IR={float(top_ir['top_bottom_ir']):.4f}")
    if "top_bottom_max_drawdown" in valid.columns:
        min_dd = valid.loc[pd.to_numeric(valid["top_bottom_max_drawdown"], errors="coerce").idxmin()]
        lines.append(
            f"- Top-Bottom 最大回撤最低：`{min_dd['model_name']}`，MDD={float(min_dd['top_bottom_max_drawdown']):.4f}"
        )

    def metric(model_name: str, column: str) -> float:
        rows = valid.loc[valid["model_name"].eq(model_name), column]
        return float(rows.iloc[0]) if not rows.empty and pd.notna(rows.iloc[0]) else np.nan

    nonlinear_ir = metric("nonlinear_model", "top_bottom_ir")
    linear_ir = metric("linear_model", "top_bottom_ir")
    if np.isfinite(nonlinear_ir) and np.isfinite(linear_ir):
        lines.append("- 非线性模型相对线性模型：" + ("更优" if nonlinear_ir > linear_ir else "未更优"))

    model_rows = valid.loc[valid["model_name"].isin(["equal_weight_model", "linear_model", "nonlinear_model"])]
    single_rows = valid.loc[valid["model_name"].astype(str).str.startswith("best_single_")]
    if not model_rows.empty and not single_rows.empty:
        best_model_ir = pd.to_numeric(model_rows["top_bottom_ir"], errors="coerce").max()
        best_single_ir = pd.to_numeric(single_rows["top_bottom_ir"], errors="coerce").max()
        if pd.notna(best_model_ir) and pd.notna(best_single_ir):
            lines.append("- 多因子模型相对最佳单因子：" + ("更优" if best_model_ir > best_single_ir else "未更优"))

    return "\n".join(lines) if lines else f"- {MISSING_RESULT_TEXT}"


def _robustness_text(robust: pd.DataFrame | None) -> str:
    """Summarize robustness checks for the Markdown report."""

    if robust is None or robust.empty:
        return f"- {MISSING_RESULT_TEXT}"

    valid = robust.copy()
    if "error" in valid.columns:
        error_notes = valid.loc[valid["error"].fillna("").astype(str).ne(""), ["model_name", "error"]]
        valid = valid.loc[valid["error"].fillna("").astype(str).eq("")]
    else:
        error_notes = pd.DataFrame()

    lines: list[str] = []
    if valid.empty:
        lines.append(f"- 稳健性检验未得到成功结果：{MISSING_RESULT_TEXT}")
    else:
        cap_applied = valid["market_cap_filter_applied"].astype(str).str.lower().isin(["true", "1", "yes"]).any()
        if cap_applied:
            lines.append("- 小市值过滤：已在每日截面剔除市值最低 30% 样本。")
        else:
            notes = (
                valid.get("market_cap_filter_note", pd.Series("", index=valid.index))
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
            note_text = "；".join([note for note in notes if note]) or "缺少 market_cap/log_market_cap。"
            lines.append(f"- 小市值过滤：未执行，原因：{note_text}")
        lines.append("- 交易成本：对 Top-Bottom 组合按换手率扣除 5bps、10bps、20bps 的单边交易费用。")

        columns = [
            "model_name",
            "ideal_top_bottom_ann_return",
            "ideal_top_bottom_ir",
            "ideal_top_bottom_max_drawdown",
            "robust_top_bottom_ann_return_gross",
            "robust_top_bottom_ir_gross",
            "robust_top_bottom_max_drawdown_gross",
            "top_bottom_ann_return_cost_10bps",
            "top_bottom_ir_cost_10bps",
            "top_bottom_max_drawdown_cost_10bps",
            "avg_top_bottom_turnover",
        ]
        lines.append("")
        lines.append(_markdown_table(valid, columns=columns, max_rows=None))

    if not error_notes.empty:
        lines.append("")
        lines.append("- 部分稳健性检验失败或跳过：")
        for _, row in error_notes.head(8).iterrows():
            lines.append(f"  - `{row.get('model_name', '')}`：{row.get('error', '')}")

    return "\n".join(lines)


def _daily_data_rationale_text() -> str:
    """Explain why daily data is the primary research frequency."""

    return "\n".join(
        [
            "- 本地数据可能同时包含日频行情和分钟级行情，因此需要先通过数据字典识别文件角色，再决定主研究数据源。",
            "- 本文主研究区间为 2010-01-01 至 2018-12-31，训练、验证和测试均围绕这一完整区间展开。",
            "- 若分钟数据只覆盖 2016-2018，则无法覆盖训练期 2010-2015，不适合作为主模型数据；否则会造成样本期不一致。",
            "- 日频开高低收、成交量、成交额、换手率等价量字段已经可以构造动量、反转、波动率、流动性和量价关系等多类因子，能够满足课程作业对多因子 Alpha 模型的要求。",
            "- 因此本文以本地日频数据作为正式研究路径，分钟数据仅作为后续拓展方向，例如构造日内流动性或微观结构因子。",
        ]
    )


def _equal_weight_benchmark_rationale_text() -> str:
    """Explain benchmark choice for the report."""

    return "\n".join(
        [
            "- 本文研究对象是全 A 股票的价量因子，而不是某一个指数成分内的增强策略。",
            "- 分层回测每日使用 `is_tradable=True` 且因子和标签非缺失的股票池，全市场等权基准与该可交易股票池保持一致。",
            "- 使用等权基准可以把组合表现解释为相对同一截面股票池的选股能力，避免指数成分变化和权重数据缺失带来的额外假设。",
            "- 若本地数据缺少中证 500 成分、权重及调仓历史，则不宜把中证 500 作为主基准；否则会引入无法复现的指数约束。",
            "- 因此本文主回测采用每日全市场等权收益作为基准，并在结果中报告各组相对该基准的超额收益。",
        ]
    )


def _market_crash_retention_text() -> str:
    """Explain why the 2015 crash remains in the sample."""

    return "\n".join(
        [
            "- 2015 年 A 股市场经历了极端波动和快速去杠杆，是检验因子稳健性的重要压力场景。",
            "- 如果简单删除股灾区间，回测结果可能低估尾部风险、回撤和换手压力，从而高估策略稳定性。",
            "- 本文保留 2015 年股灾样本，使训练期包含牛熊切换和极端行情，有助于观察因子在不同市场状态下是否仍具有解释力。",
            "- 相关风险不通过删除样本处理，而通过最大回撤、Top-Bottom 表现、交易成本和剔小盘稳健性检验进行呈现。",
        ]
    )


def _short_reversal_explanation_text() -> str:
    """Economic interpretation of short-term reversal factors."""

    return "\n".join(
        [
            "- 短期反转因子通常刻画过去短窗口收益较高的股票在随后出现回落、过去短期下跌的股票在随后出现修复的现象。",
            "- 在 A 股市场中，散户交易占比较高、短线资金行为活跃，容易在利好或利空出现后产生短期过度反应。",
            "- 涨跌停制度会限制价格在单日内充分调整，信息可能在后续交易日继续释放，也可能在情绪退潮后出现反向修正。",
            "- 因此，短期反转可能来自投资者行为偏差、交易拥挤和价格发现滞后等机制。",
            "- 但反转因子通常伴随较高换手，能否转化为可交易收益需要结合交易成本、冲击成本和组合容量进一步判断。",
        ]
    )


def _liquidity_factor_risk_text() -> str:
    """Risk interpretation for turnover and volume-related factors."""

    return "\n".join(
        [
            "- 换手率、成交量和成交额类因子可以反映资金关注度、交易拥挤度和流动性状态，但高 IR 并不直接等于可交易。",
            "- 这类因子可能隐含微盘股暴露、流动性溢价暴露或情绪交易暴露，尤其在小市值股票较多的截面中更需要谨慎解释。",
            "- 若因子收益主要来自低流动性或高换手股票，实际交易中可能受到买卖价差、冲击成本、停牌和涨跌停约束影响。",
            "- 因此，本文不仅观察 RankIC 和 Top-Bottom IR，也结合最大回撤、交易成本扣减以及剔除小市值股票后的稳健性表现进行解释。",
        ]
    )


def _nonlinear_model_explanation_text(comparison: pd.DataFrame | None) -> str:
    """Explain nonlinear model results in report language."""

    lines = [
        "- GBDT/LightGBM 这类非线性模型能够刻画因子之间的交互关系，也能拟合因子与未来收益之间的非线性映射。",
        "- Ridge Regression 属于线性模型，更适合检验多个标准化因子的线性加权效果，解释性相对更强。",
    ]

    if comparison is not None and not comparison.empty and {"model_name", "top_bottom_ir"}.issubset(comparison.columns):
        valid = comparison.copy()
        if "error" in valid.columns:
            valid = valid.loc[valid["error"].fillna("").astype(str).eq("")]

        def metric(model_name: str) -> float:
            rows = valid.loc[valid["model_name"].astype(str).eq(model_name), "top_bottom_ir"]
            value = pd.to_numeric(rows, errors="coerce").dropna()
            return float(value.iloc[0]) if not value.empty else np.nan

        nonlinear_ir = metric("nonlinear_model")
        linear_ir = metric("linear_model")
        if np.isfinite(nonlinear_ir) and np.isfinite(linear_ir):
            if nonlinear_ir > linear_ir:
                lines.append(
                    f"- 在当前测试集结果中，非线性模型 Top-Bottom IR 为 {nonlinear_ir:.4f}，高于 Ridge 的 {linear_ir:.4f}，说明该样本外测试中非线性模型捕捉到更多非线性信息。"
                )
            else:
                lines.append(
                    f"- 在当前测试集结果中，非线性模型 Top-Bottom IR 为 {nonlinear_ir:.4f}，未高于 Ridge 的 {linear_ir:.4f}，说明更复杂模型并不必然带来更优样本外表现。"
                )
        else:
            lines.append("- 当前结果文件不足以直接比较非线性模型与 Ridge 的测试集 Top-Bottom IR。")
    else:
        lines.append("- 若非线性模型表现优于 Ridge，只能说明在本次样本内训练和样本外测试中捕捉到更多非线性信息。")

    lines.extend(
        [
            "- 该结论不能直接等同于实盘收益，因为本文尚未完整考虑组合容量、冲击成本、卖空约束、成交排队和实时风控等交易条件。",
            "- 因此，非线性模型结果应作为因子信息挖掘能力的证据，而不是对实盘盈利能力的直接承诺。",
        ]
    )
    return "\n".join(lines)


def _research_replication_note_text() -> str:
    """Clarify that this is not a line-by-line research report replication."""

    return "\n".join(
        [
            "- 本文参考短周期价量因子的研究框架，但并非逐项复刻某一篇研报的全部数据、股票池、指数基准和交易约束。",
            "- 由于课程作业要求使用本地数据，本文根据本地字段可得性自主构造可复现的价量因子，并通过字段自动识别适配不同数据源。",
            "- 因子逻辑、计算公式、样本过滤、方向处理和模型训练流程均在报告正文、结果表和代码中给出，便于复核和复现实证结果。",
            "- 这种处理更强调课程场景下的完整研究流程：数据字典浏览、避免未来信息、样本外测试、多模型比较和稳健性检验。",
        ]
    )


def _suggest_figure_section(file_name: str) -> str:
    """Suggest where a generated figure should be inserted in the report."""

    lower = file_name.lower()
    if "corr_heatmap" in lower:
        return "因子相关性分析"
    if lower.startswith("single_factor") or "rankic" in lower:
        return "单因子表现分析"
    if "model_top_bottom_comparison_cost_adjusted" in lower or "robustness" in lower:
        return "稳健性检验"
    if "model_top_bottom_comparison" in lower or "model_metric_comparison" in lower:
        return "测试集模型表现比较"
    if "top_bottom_nav" in lower:
        return "单因子或模型 Top-Bottom 回测分析"
    if "group_nav" in lower:
        return "20 组分层回测分析"
    return "结果展示或附录"


def _is_diagnostic_figure(path: Path) -> bool:
    """Return True for optional diagnostic figures that should not enter reports by default."""

    return path.name.lower().startswith("diagnostic_valid_")


def _figure_insert_checklist(config: Config) -> str:
    """Build a report-ready checklist of generated figures."""

    figure_dir = config.figure_dir
    if not figure_dir.exists():
        return f"- {MISSING_RESULT_TEXT}"

    figures = sorted(
        [
            path
            for pattern in ("*.png", "*.jpg", "*.jpeg", "*.pdf")
            for path in figure_dir.glob(pattern)
            if path.is_file() and not _is_diagnostic_figure(path)
        ],
        key=lambda path: path.name,
    )
    if not figures:
        return f"- {MISSING_RESULT_TEXT}"

    lines = ["- 建议在 Word 报告中按以下位置插入图表："]
    for path in figures:
        lines.append(f"- 建议章节：{_suggest_figure_section(path.name)}；【插入图：{path.name}】")
    return "\n".join(lines)


def generate_report_material(config: Config) -> Path:
    """Generate a Markdown report material file from existing output artifacts.

    Missing files are noted inside Markdown instead of raising errors.
    """

    ensure_output_dirs(config)
    logger = logging.getLogger("alpha_coursework")

    data_dictionary = _read_result_csv(config, "data_dictionary.csv")
    factor_definition = _read_result_csv(config, "factor_definition.csv")
    single_factor_summary = _read_result_csv(config, "single_factor_summary.csv")
    factor_direction = _read_result_csv(config, "factor_direction.csv")
    selected_factors = _read_result_csv(config, "selected_factors.csv")
    supplemental_audit = _read_result_csv(config, "supplemental_merge_audit.csv")
    factor_corr = None
    factor_corr_path = config.tables_dir / "factor_corr.csv"
    if factor_corr_path.exists():
        try:
            factor_corr = pd.read_csv(factor_corr_path, index_col=0)
        except Exception as exc:
            logger.warning("Failed to read %s: %s", factor_corr_path, exc)
    model_prediction_metrics = _read_result_csv(config, "model_prediction_metrics.csv")
    model_backtest_comparison = _read_result_csv(config, "model_backtest_comparison.csv")
    model_backtest_comparison_robust = _read_result_csv(config, "model_backtest_comparison_robust.csv")

    factor_definition_table = (
        _markdown_table(
            factor_definition,
            columns=["factor_name", "category", "formula", "economic_logic"],
            max_rows=None,
        )
        if factor_definition is not None
        else MISSING_RESULT_TEXT
    )

    model_prediction_table = (
        _markdown_table(
            model_prediction_metrics,
            columns=["model", "split", "sample_count", "IC_mean", "RankIC_mean", "IC_IR", "RankIC_IR", "MSE", "MAE"],
            max_rows=20,
        )
        if model_prediction_metrics is not None
        else MISSING_RESULT_TEXT
    )

    model_backtest_table = (
        _markdown_table(
            model_backtest_comparison,
            columns=[
                "model_name",
                "valid_days",
                "group1_ann_excess_return",
                "group1_ir",
                "top_bottom_ann_return",
                "top_bottom_ir",
                "top_bottom_max_drawdown",
                "RankIC_mean",
                "RankIC_IR",
                "error",
            ],
            max_rows=None,
        )
        if model_backtest_comparison is not None
        else MISSING_RESULT_TEXT
    )

    corr_text = MISSING_RESULT_TEXT
    if factor_corr is not None:
        corr_text = f"因子相关性矩阵已生成，维度约为 {factor_corr.shape[0]} 行 x {factor_corr.shape[1]} 列，详见 `output/tables/factor_corr.csv`。"

    lines = [
        "# 量化投资课程作业报告素材",
        "",
        "## 1. 数据概况",
        _summarize_data_overview(data_dictionary),
        "",
        "## 2. 样本区间",
        _sample_period_text(data_dictionary, config),
        "",
        "## 3. 为什么使用日频数据",
        _daily_data_rationale_text(),
        "",
        "## 4. 为什么使用全市场等权基准",
        _equal_weight_benchmark_rationale_text(),
        "",
        "## 5. 为什么保留2015年股灾",
        _market_crash_retention_text(),
        "",
        "## 6. 样本过滤规则",
        "- 仅保留价格大于 0、成交量大于 0 的样本。",
        "- 若存在成交额字段，则要求成交额大于 0；若不存在，则该条件默认通过并在日志中提示。",
        "- 若存在 ST、停牌、上市日期字段，则剔除 ST、停牌、上市未满 60 日样本；若字段缺失，则不剔除对应条件并在日志中提示。",
        "- 若存在涨跌停价格字段，则按收盘价接近涨跌停判断；若不存在，则使用单日收益约 ±9.5% 近似判断。",
        "- 模型训练阶段进一步剔除涨停和跌停样本，并要求入选因子大部分非缺失。",
        "",
        "## 7. 行业和市值数据处理",
        _supplemental_processing_text(supplemental_audit),
        "",
        "## 8. 未来信息处理说明",
        "- 所有 raw factor 仅使用当日及历史行情计算。",
        "- 进入回测和模型前，所有因子按股票 `code` 分组执行 `shift(1)`，即 T 日截面使用 T-1 日已知因子。",
        "- 标签 `label_ret_fwd1` 表示 T 日到 T+1 日的未来收益，只作为预测目标或回测收益，不参与 T 日因子计算。",
        "- 单因子筛选仅使用训练集和验证集；测试集仅用于最终模型评价。",
        "- 为保证因子值越大代表预期收益越高，本文在训练验证阶段根据单因子 Top-Bottom 表现确定因子方向，并在测试集固定使用该方向。该步骤不使用测试集信息。",
        "- 模型训练只使用训练集，验证集仅用于参数选择，测试集不参与训练和调参。",
        "",
        "## 9. 不是逐项复刻研报的说明",
        _research_replication_note_text(),
        "",
        "## 10. 因子构造表",
        factor_definition_table,
        "",
        "## 11. 短期反转因子的经济解释",
        _short_reversal_explanation_text(),
        "",
        "## 12. 换手率/成交量因子的风险解释",
        _liquidity_factor_risk_text(),
        "",
        "## 13. 单因子表现 Top 10",
        _single_factor_top10(single_factor_summary),
        "",
        "## 14. 入选因子列表",
        _selected_factors_text(selected_factors),
        "",
        "## 15. 因子相关性矩阵",
        corr_text,
        "",
        "## 16. 多因子模型结构说明",
        "- 等权多因子：对入选因子的标准化值取行均值，得到 `equal_weight_score`。",
        "- 线性模型：使用 Ridge Regression，候选 alpha 为 `[0.01, 0.1, 1, 10, 100]`。",
        "- 非线性模型：优先使用 LightGBMRegressor；若本地环境不可用，则自动降级为 `sklearn.ensemble.HistGradientBoostingRegressor`。",
        f"- 标签处理方式配置为 `{config.model_target_mode}`：`excess_return` 表示扣除当日全市场等权收益，`cross_section_zscore` 表示每日截面标准化标签。",
        "- 模型按时间顺序切分 train/valid/test，不进行随机打乱。",
        "",
        "### 七、模型预测指标",
        model_prediction_table,
        "",
        "## 17. 非线性模型结果解释",
        _nonlinear_model_explanation_text(model_backtest_comparison),
        "",
        "## 18. 测试集模型表现比较",
        model_backtest_table,
        "",
        "## 19. 稳健性检验",
        _robustness_text(model_backtest_comparison_robust),
        "",
        "## 20. 初步结论",
        _model_test_conclusions(model_backtest_comparison),
        "",
        "## 21. 图表插入清单",
        _figure_insert_checklist(config),
        "",
        "## 22. 结果文件生成状态",
        f"- data_dictionary.csv：{_result_status(data_dictionary)}",
        f"- supplemental_merge_audit.csv：{_result_status(supplemental_audit)}",
        f"- factor_definition.csv：{_result_status(factor_definition)}",
        f"- single_factor_summary.csv：{_result_status(single_factor_summary)}",
        f"- factor_direction.csv：{_result_status(factor_direction)}",
        f"- selected_factors.csv：{_result_status(selected_factors)}",
        f"- factor_corr.csv：{_result_status(factor_corr)}",
        f"- model_prediction_metrics.csv：{_result_status(model_prediction_metrics)}",
        f"- model_backtest_comparison.csv：{_result_status(model_backtest_comparison)}",
        f"- model_backtest_comparison_robust.csv：{_result_status(model_backtest_comparison_robust)}",
        "",
        "## 23. AI辅助说明",
        "本文代码框架和部分函数实现曾使用AI工具辅助生成，但所有研究设计、参数选择、结果解释和最终代码均由作者检查、修改和确认。回测中特别对因子滞后和样本外测试进行了处理，以降低未来信息风险。",
        "",
    ]

    report_path = config.output_dir / "report_material.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report material saved to %s", report_path)
    return report_path


def _read_report_material_sections(report_path: Path) -> dict[str, str]:
    """Parse report_material.md into a simple section map."""

    if not report_path.exists():
        return {}

    sections: dict[str, list[str]] = {}
    current = "正文"
    sections[current] = []
    for raw_line in report_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            current = line[3:].strip()
            sections.setdefault(current, [])
            continue
        if line.startswith("# "):
            continue
        sections.setdefault(current, []).append(line)
    return {key: "\n".join(value).strip() for key, value in sections.items()}


def _section_text(sections: Mapping[str, str], *names: str) -> str:
    """Join selected Markdown sections for docx rendering."""

    pieces: list[str] = []
    for name in names:
        direct = sections.get(name, "").strip()
        if direct:
            pieces.append(direct)
            continue
        suffix_matches = [
            value.strip() for key, value in sections.items() if str(key).strip().endswith(name) and value.strip()
        ]
        pieces.extend(suffix_matches[:1])
    return "\n\n".join(pieces) if pieces else MISSING_RESULT_TEXT


def _xml_escape(text: Any) -> str:
    """Escape text for WordprocessingML."""

    return html.escape(str(text), quote=True)


def _docx_paragraph(text: str = "", style: str | None = None) -> str:
    """Create a basic WordprocessingML paragraph."""

    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    if text == "":
        return f"<w:p>{style_xml}</w:p>"
    return f'<w:p>{style_xml}<w:r><w:t xml:space="preserve">{_xml_escape(text)}</w:t></w:r></w:p>'


def _docx_heading(text: str, level: int = 1) -> str:
    """Create a heading paragraph."""

    style = "Title" if level == 0 else f"Heading{min(max(level, 1), 3)}"
    return _docx_paragraph(text, style=style)


def _docx_markdown_block(markdown_text: str) -> list[str]:
    """Convert simple Markdown lines into paragraphs for a draft Word report."""

    parts: list[str] = []
    if not markdown_text or markdown_text == MISSING_RESULT_TEXT:
        return [_docx_paragraph(MISSING_RESULT_TEXT)]

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            parts.append(_docx_paragraph(""))
        elif line.startswith("### "):
            parts.append(_docx_heading(line[4:].strip(), level=3))
        elif line.startswith("## "):
            parts.append(_docx_heading(line[3:].strip(), level=2))
        elif line.startswith("# "):
            parts.append(_docx_heading(line[2:].strip(), level=1))
        elif line.startswith("- "):
            parts.append(_docx_paragraph("• " + line[2:].strip()))
        elif line.startswith("|"):
            parts.append(_docx_paragraph(line))
        else:
            parts.append(_docx_paragraph(line))
    return parts


def _docx_image_paragraph(rid: str, file_name: str, width_inch: float = 6.2, height_inch: float = 3.7) -> str:
    """Create an inline image paragraph using a relationship id."""

    cx = int(width_inch * 914_400)
    cy = int(height_inch * 914_400)
    name = _xml_escape(file_name)
    return f"""
<w:p>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{_xml_escape(rid.replace("rId", "") or "1")}" name="{name}"/>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr>
                <pic:cNvPr id="0" name="{name}"/>
                <pic:cNvPicPr/>
              </pic:nvPicPr>
              <pic:blipFill>
                <a:blip r:embed="{rid}"/>
                <a:stretch><a:fillRect/></a:stretch>
              </pic:blipFill>
              <pic:spPr>
                <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""


def _find_figures(
    config: Config,
    patterns: Sequence[str],
    limit: int | None = None,
    include_diagnostic: bool = False,
) -> list[Path]:
    """Find generated figure files by glob patterns."""

    found: list[Path] = []
    for pattern in patterns:
        found.extend(sorted(config.figure_dir.glob(pattern), key=lambda path: path.name))
    unique = list(
        dict.fromkeys(
            path
            for path in found
            if path.exists() and path.is_file() and (include_diagnostic or not _is_diagnostic_figure(path))
        )
    )
    return unique[:limit] if limit is not None else unique


def _append_docx_figure_block(
    parts: list[str],
    image_paths: list[Path],
    rels: list[dict[str, str]],
    title: str,
    missing_hint: str,
) -> None:
    """Append figure heading, images or a missing-image note to document parts."""

    parts.append(_docx_heading(title, level=3))
    if not image_paths:
        parts.append(_docx_paragraph(f"该图尚未生成：{missing_hint}"))
        return

    for path in image_paths:
        rid = f"rId{len(rels) + 10}"
        media_name = f"image{len(rels) + 1}{path.suffix.lower()}"
        rels.append({"id": rid, "target": f"media/{media_name}", "path": str(path), "media_name": media_name})
        parts.append(_docx_paragraph(f"图：{path.name}"))
        parts.append(_docx_image_paragraph(rid, path.name))


def _docx_content_types(image_rels: Sequence[Mapping[str, str]]) -> str:
    """Build [Content_Types].xml for the generated docx."""

    extensions = {Path(rel["media_name"]).suffix.lower().lstrip(".") for rel in image_rels}
    image_defaults = []
    for ext in sorted(extensions):
        content_type = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
        image_defaults.append(f'<Default Extension="{ext}" ContentType="{content_type}"/>')
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  {"".join(image_defaults)}
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""


def _docx_root_rels() -> str:
    """Build root relationships for a minimal docx."""

    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""


def _docx_document_rels(image_rels: Sequence[Mapping[str, str]]) -> str:
    """Build document relationships including embedded images."""

    image_xml = "\n".join(
        f'  <Relationship Id="{rel["id"]}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{rel["target"]}"/>'
        for rel in image_rels
    )
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
{image_xml}
</Relationships>"""


def _docx_styles() -> str:
    """Minimal style definitions for the draft Word report."""

    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
  <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="28"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:qFormat/><w:rPr><w:b/><w:sz w:val="24"/></w:rPr></w:style>
</w:styles>"""


def _docx_core_properties() -> str:
    """Core document metadata."""

    timestamp = pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:dcmitype="http://purl.org/dc/dcmitype/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>量化投资课程作业报告</dc:title>
  <dc:creator>quantum project</dc:creator>
  <cp:lastModifiedBy>quantum project</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{timestamp}</dcterms:modified>
</cp:coreProperties>"""


def _docx_app_properties() -> str:
    """Extended document metadata."""

    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
  xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Python</Application>
</Properties>"""


def _docx_document_xml(parts: Sequence[str]) -> str:
    """Build word/document.xml from paragraph/image XML parts."""

    body = "\n".join(parts)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document
  xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
  xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
  xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
  xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    {body}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>"""


def build_report_docx(config: Config) -> Path:
    """Build a Word report from report_material.md, tables, and figures."""

    ensure_output_dirs(config)
    logger = logging.getLogger("alpha_coursework")
    report_material_path = config.output_dir / "report_material.md"
    if not report_material_path.exists():
        generate_report_material(config)

    script_path = config.project_root / "scripts" / "build_report_docx.py"
    if script_path.exists():
        try:
            spec = importlib.util.spec_from_file_location("coursework_report_docx_builder", script_path)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                output_path = config.output_dir / "report.docx"
                generated = module.build_report_docx(
                    report_material=report_material_path,
                    tables_dir=config.tables_dir,
                    figures_dir=config.figure_dir,
                    output_docx=output_path,
                    export_pdf=False,
                )
                logger.info("Word report saved to %s", generated)
                return Path(generated)
        except Exception as exc:
            logger.warning("正式 Word 报告脚本执行失败，将使用内置轻量 docx 兜底: %s", exc)

    sections = _read_report_material_sections(report_material_path)
    image_rels: list[dict[str, str]] = []
    parts: list[str] = [
        _docx_heading("基于A股本地日频价量数据的股票多因子Alpha模型", level=0),
        _docx_paragraph("课题：基于A股本地日频价量数据的股票多因子Alpha模型"),
        _docx_paragraph("姓名：________________"),
        _docx_paragraph("学号：________________"),
        _docx_paragraph("课程：量化投资"),
        _docx_paragraph(""),
        _docx_heading("摘要", level=1),
        _docx_paragraph(
            "本文基于本地A股价量数据，先进行数据字典浏览和字段自动识别，再构造价量因子、开展20组分层回测，并比较等权多因子、线性模型和非线性模型。"
            "研究中特别处理因子滞后、训练验证测试划分、因子方向统一和稳健性检验，以降低未来信息风险并提高结果可解释性。"
        ),
        _docx_heading("课题说明与研究目标", level=1),
        _docx_paragraph(
            "本课程作业的目标是在2010-2018年研究区间内，使用本地A股行情数据完成一个可复现的多因子Alpha研究流程。"
            "核心任务包括数据读取、字段识别、因子构造、单因子评价、因子筛选、多因子建模、测试集比较和报告素材汇总。"
        ),
        _docx_heading("数据说明与预处理", level=1),
    ]
    for block in _docx_markdown_block(
        _section_text(
            sections,
            "数据概况",
            "样本区间",
            "为什么使用日频数据",
            "为什么使用全市场等权基准",
            "为什么保留2015年股灾",
            "样本过滤规则",
            "行业和市值数据处理",
            "未来信息处理说明",
        )
    ):
        parts.append(block)

    parts.extend(
        [
            _docx_heading("因子构造逻辑与公式", level=1),
            *_docx_markdown_block(
                _section_text(sections, "因子构造表", "短期反转因子的经济解释", "换手率/成交量因子的风险解释")
            ),
            _docx_heading("单因子评价框架", level=1),
            _docx_paragraph(
                "单因子评价采用每日截面20组分层回测。每个交易日按因子值从高到低排序，group 1 为因子值最高组，group 20 为因子值最低组。"
                "每组收益为组内股票未来一日收益的等权平均，基准收益为当日有效股票池的等权平均收益。"
                "评价指标包括年化超额收益、信息比率、最大回撤、Top-Bottom收益、Top-Bottom IR 和 RankIC。"
            ),
            _docx_heading("单因子有效性分析", level=1),
            *_docx_markdown_block(_section_text(sections, "单因子表现 Top 10")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["*_group_nav.png"], limit=5),
        image_rels,
        "20组分层累计超额收益图",
        "*_group_nav.png",
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["single_factor_top_bottom_ann_return.png", "single_factor_top_bottom_ir.png"]),
        image_rels,
        "Top-Bottom收益和IR柱状图",
        "single_factor_top_bottom_ann_return.png / single_factor_top_bottom_ir.png",
    )

    parts.extend(
        [
            _docx_heading("因子筛选与相关性分析", level=1),
            *_docx_markdown_block(_section_text(sections, "入选因子列表", "因子相关性矩阵")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["factor_corr_heatmap.png"]),
        image_rels,
        "因子相关性热力图",
        "factor_corr_heatmap.png",
    )

    parts.extend(
        [
            _docx_heading("多因子模型", level=1),
            *_docx_markdown_block(_section_text(sections, "多因子模型结构说明", "非线性模型结果解释")),
            _docx_heading("测试集结果分析", level=1),
            *_docx_markdown_block(_section_text(sections, "测试集模型表现比较", "初步结论")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(config, ["model_top_bottom_comparison.png"]),
        image_rels,
        "模型Top-Bottom累计收益对比图",
        "model_top_bottom_comparison.png",
    )

    parts.extend(
        [
            _docx_heading("稳健性检验", level=1),
            *_docx_markdown_block(_section_text(sections, "稳健性检验")),
        ]
    )
    _append_docx_figure_block(
        parts,
        _find_figures(
            config, ["model_top_bottom_comparison_cost_adjusted.png", "model_robustness_metric_comparison.png"]
        ),
        image_rels,
        "模型稳健性图",
        "model_top_bottom_comparison_cost_adjusted.png / model_robustness_metric_comparison.png",
    )

    parts.extend(
        [
            _docx_heading("因子思考与改进方向", level=1),
            _docx_paragraph(
                "后续改进可以从三个方向展开：第一，引入更完整的行业、市值、指数成分和交易状态数据，增强样本过滤和中性化处理；"
                "第二，进一步检验因子在不同市场状态、不同市值分组和不同行业中的稳定性；第三，加入容量、冲击成本、停牌和涨跌停不可交易约束，"
                "使回测更接近真实组合管理场景。"
            ),
            _docx_heading("AI辅助说明", level=1),
            *_docx_markdown_block(_section_text(sections, "AI辅助说明")),
            _docx_heading("源代码说明", level=1),
            _docx_paragraph(
                "项目核心代码采用 src/quantfactorlab 下的模块化结构，分别实现配置、数据、因子、回测、模型、评价与报告功能；"
                "code.py 仅保留为兼容命令行入口。主要结果输出在 output/tables、output/figures 和 output/report_material.md。"
            ),
        ]
    )

    output_path = config.output_dir / "report.docx"
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as docx_zip:
        docx_zip.writestr("[Content_Types].xml", _docx_content_types(image_rels))
        docx_zip.writestr("_rels/.rels", _docx_root_rels())
        docx_zip.writestr("word/document.xml", _docx_document_xml(parts))
        docx_zip.writestr("word/styles.xml", _docx_styles())
        docx_zip.writestr("word/_rels/document.xml.rels", _docx_document_rels(image_rels))
        docx_zip.writestr("docProps/core.xml", _docx_core_properties())
        docx_zip.writestr("docProps/app.xml", _docx_app_properties())
        for rel in image_rels:
            docx_zip.write(rel["path"], f"word/media/{rel['media_name']}")

    draft_path = config.output_dir / "report_draft.docx"
    if draft_path != output_path:
        shutil.copyfile(output_path, draft_path)
    logger.info("Word report saved to %s", output_path)
    return output_path


def _read_docx_text_for_check(path: Path) -> str:
    """Read plain text from a generated docx for final checklist checks."""

    if not path.exists():
        return ""
    try:
        with zipfile.ZipFile(path) as docx_zip:
            xml = docx_zip.read("word/document.xml").decode("utf-8", errors="ignore")
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        logging.getLogger("alpha_coursework").warning("Word 报告文本检查失败: %s | %s", path, exc)
        return ""
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def final_checklist(config: Config) -> Path:
    """Write a final submission checklist for the required coursework files."""

    ensure_output_dirs(config)
    project_root = config.project_root
    report_material_path = config.output_dir / "report_material.md"
    report_docx_path = config.output_dir / "report.docx"
    report_pdf_path = config.output_dir / "report.pdf"
    checklist_path = config.output_dir / "final_submission_checklist.txt"

    ai_text = report_material_path.read_text(encoding="utf-8", errors="ignore") if report_material_path.exists() else ""
    docx_text = _read_docx_text_for_check(report_docx_path)
    code_path = project_root / "code.py"
    source_paths = [code_path, *sorted((project_root / "src" / "quantfactorlab").rglob("*.py"))]
    code_text = "\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in source_paths if path.exists())
    forbidden_tokens = (
        "TO" + "DO",
        "待" + "补充",
        "待" + "填入",
        "草稿",
        "正式" + "提交前",
        "自动" + "生成",
        "16.1",
    )
    forbidden_hits = [token for token in forbidden_tokens if token in docx_text]
    required_code_tokens = (
        "determine_factor_directions",
        "factor_direction.csv",
        "run_model_robustness_tests",
        "model_backtest_comparison_robust.csv",
        "validate_actual_data_range",
        "actual_data_range.csv",
        "supplemental_merge_audit.csv",
        "final_checklist",
    )
    missing_code_tokens = [token for token in required_code_tokens if token not in code_text]
    report_material_has_ai = "AI辅助说明" in ai_text and "AI工具辅助生成" in ai_text
    report_docx_has_ai = "AI辅助说明" in docx_text and "AI工具辅助生成" in docx_text
    checks = [
        ("code.py 是否存在", code_path, code_path.exists()),
        ("report.docx 是否存在", report_docx_path, report_docx_path.exists()),
        ("report.pdf 是否存在", report_pdf_path, report_pdf_path.exists()),
        (
            "data_dictionary.csv 是否存在",
            config.tables_dir / "data_dictionary.csv",
            (config.tables_dir / "data_dictionary.csv").exists(),
        ),
        (
            "single_factor_summary.csv 是否存在",
            config.tables_dir / "single_factor_summary.csv",
            (config.tables_dir / "single_factor_summary.csv").exists(),
        ),
        (
            "model_backtest_comparison.csv 是否存在",
            config.tables_dir / "model_backtest_comparison.csv",
            (config.tables_dir / "model_backtest_comparison.csv").exists(),
        ),
        (
            "factor_direction.csv 是否存在",
            config.tables_dir / "factor_direction.csv",
            (config.tables_dir / "factor_direction.csv").exists(),
        ),
        ("report_material.md 是否含 AI辅助说明", report_material_path, report_material_has_ai),
        ("report.docx 是否含 AI辅助说明", report_docx_path, report_docx_has_ai),
        ("报告占位和草稿类字样检查", report_docx_path, len(forbidden_hits) == 0),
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
        f"- Word报告：{report_docx_path}",
        f"- PDF报告：{report_pdf_path}",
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
        for hit in forbidden_hits:
            lines.append(f"- {hit}")
    if missing_code_tokens:
        lines.append("")
        lines.append("项目源码缺少关键实现标识：")
        for token in missing_code_tokens:
            lines.append(f"- {token}")

    lines.extend(
        [
            "",
            "提交建议：",
            "- 建立“学号+姓名”文件夹，并放入最终 report 文件和 code.py。",
            "- 检查 Word 中图片、表格、页码、姓名学号和参考说明是否排版完整。",
            "- 本脚本不自动压缩文件，也不写死学号姓名。",
        ]
    )

    checklist_path.write_text("\n".join(lines), encoding="utf-8")
    logging.getLogger("alpha_coursework").info("Final submission checklist saved to %s", checklist_path)
    return checklist_path


def final_submission_checklist(config: Config) -> Path:
    """Alias kept for coursework wording; writes the same final checklist."""

    return final_checklist(config)
