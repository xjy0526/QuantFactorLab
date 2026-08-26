"""Research report, real-data guide, and resume evidence generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from quantfactorlab.config import Config


PLACEHOLDER = "[待真实运行后填写]"


def _read_csv(path: Path) -> pd.DataFrame:
    """Read an optional result table without interrupting report generation."""

    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()


def _value(value: Any, *, percent: bool = False, digits: int = 3) -> str:
    """Format one scalar while preserving explicit missing values."""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return PLACEHOLDER if pd.isna(value) else str(value)
    if not np.isfinite(numeric):
        return PLACEHOLDER
    return f"{numeric:.{digits}%}" if percent else f"{numeric:.{digits}f}"


def _markdown_table(frame: pd.DataFrame, columns: Iterable[str], labels: Iterable[str]) -> str:
    """Render a small DataFrame without requiring the optional tabulate package."""

    columns = list(columns)
    labels = list(labels)
    if frame.empty:
        return PLACEHOLDER
    rows = ["| " + " | ".join(labels) + " |", "|" + "|".join("---" for _ in labels) + "|"]
    for _, row in frame.iterrows():
        values = [str(row.get(column, PLACEHOLDER)).replace("|", "\\|") for column in columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_real_data_run_guide(project_root: Path) -> Path:
    """Write the public instructions needed to reproduce with authorized local data."""

    path = project_root / "docs" / "RUN_WITH_REAL_DATA.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """# 使用真实数据运行 QuantFactorLab

本仓库不分发原始 A 股行情、授权数据库导出文件或访问 Token。真实研究需由使用者准备有权使用的本地数据。

## 必需字段

日频主行情至少包含 `date`、`code`、`open`、`high`、`low`、`close`、`volume`、`amount`。日期按中国交易日解释且不附加时区；股票代码统一转为字符串。`date/code` 必须唯一。

建议提供 `pre_close`、`adj_factor`、`market_cap`、`industry`、`is_st`、`is_suspended`、`list_date`、`limit_up`、`limit_down`。缺少复权因子、上市日期、ST、停牌或涨跌停字段时，程序会降级并在数据质量、结果审计和报告中保留限制说明。

## 推荐目录

```text
<LOCAL_DATA_ROOT>/
├── 日行情/
├── 股票市值/
├── 股票行业分类/
└── 股票基本信息/       # 可选
```

分钟数据不进入默认主研究。行业记录应提供公告日或生效日；市值记录应提供交易日期，以便 backward point-in-time 合并。

## 安装与运行

```bash
python -m pip install -r requirements.txt
python code.py --data-dir "<LOCAL_DATA_ROOT>" --strict-data-range \\
  --backtest-mode realistic --commission-bps 5 --slippage-bps 5 \\
  --stamp-duty-bps 10 --rebalance-frequency daily
```

运行前程序先生成数据字典，随后完整读取真实日行情。Tushare 默认关闭；只有数据使用者明确拥有权限并显式传入 `--auto-download-tushare` 时才允许作为补数工具。

## 结果边界

每次运行写入 `artifacts/<run_id>/`。只有 `manifest.json` 中 `is_real_data=true`、`completed_full_run=true`，且结果审计没有未解释异常时，表现数字才可进入研究结论或简历。Demo 数据仅用于工程 smoke test。
""",
        encoding="utf-8",
    )
    return path


def _data_section(run_dir: Path, demo_only: bool) -> str:
    quality_path = run_dir / "data_quality.json"
    if demo_only or not quality_path.exists():
        return f"- 数据模式：合成 Demo。\n- 真实记录数、股票数和日期覆盖：{PLACEHOLDER}"
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    return "\n".join(
        [
            "- 数据来源：使用者提供的本地日频研究数据；原始文件不随仓库分发。",
            f"- 日期范围：{quality.get('actual_min_date')} 至 {quality.get('actual_max_date')}。",
            f"- 记录数：{int(quality.get('record_count', 0)):,}。",
            f"- 股票数：{int(quality.get('stock_count', 0)):,}。",
            f"- 重复 date/code：{int(quality.get('duplicate_key_count', 0)):,}。",
            f"- 行业覆盖率：{_value(quality.get('industry_coverage'), percent=True, digits=2)}；市值覆盖率：{_value(quality.get('market_cap_coverage'), percent=True, digits=2)}。",
        ]
    )


def _return_adjustment_section(run_dir: Path, demo_only: bool) -> str:
    """Summarize whether the active forward-return label passed adjustment checks."""

    if demo_only:
        return "合成 Demo 不用于验证真实市场复权口径。"
    audit = _read_csv(run_dir / "return_adjustment_audit.csv")
    if audit.empty:
        return "收益复权口径审计尚未生成。"
    row = audit.iloc[0]
    status = str(row.get("status", "warning"))
    mismatch = pd.to_numeric(pd.Series([row.get("forward_label_diff_gt_5pct_count")]), errors="coerce").iloc[0]
    mismatch_ratio = pd.to_numeric(pd.Series([row.get("forward_label_diff_gt_5pct_ratio")]), errors="coerce").iloc[0]
    correlation = pd.to_numeric(pd.Series([row.get("forward_label_reference_corr")]), errors="coerce").iloc[0]
    if status == "fail":
        return (
            "收益复权口径审计未通过：当前下一日标签与数据源日收益参考值在 "
            f"{int(mismatch):,} 条记录上相差超过 5 个百分点（占已比较标签的 "
            f"{_value(mismatch_ratio, percent=True, digits=3)}），相关系数为 {_value(correlation, digits=4)}。"
            "因此本次收益、IR 与回撤仅保留为可追溯诊断结果，在使用复权价格或验证后的源收益标签重跑前，不进入外部有效性结论。"
        )
    return f"收益复权口径审计状态：`{status}`；详情见 `return_adjustment_audit.csv`。"


def _single_factor_section(run_dir: Path, demo_only: bool) -> str:
    if demo_only:
        return PLACEHOLDER
    summary = _read_csv(run_dir / "single_factor_summary.csv")
    if summary.empty:
        return PLACEHOLDER
    ranked = summary.copy()
    ranked["abs_ir"] = pd.to_numeric(ranked.get("top_bottom_ir"), errors="coerce").abs()
    ranked = ranked.sort_values("abs_ir", ascending=False).head(10)
    ranked["coverage_display"] = ranked["coverage"].map(lambda x: _value(x, percent=True, digits=2))
    ranked["rankic_display"] = ranked["RankIC_mean"].map(_value)
    ranked["tb_return_display"] = ranked["top_bottom_ann_return"].map(lambda x: _value(x, percent=True, digits=2))
    ranked["tb_ir_display"] = ranked["top_bottom_ir"].map(_value)
    return _markdown_table(
        ranked,
        ["factor_name", "coverage_display", "rankic_display", "tb_return_display", "tb_ir_display"],
        ["因子", "覆盖率", "RankIC均值", "Top-Bottom年化", "Top-Bottom IR"],
    )


def _model_section(run_dir: Path, demo_only: bool) -> str:
    if demo_only:
        return PLACEHOLDER
    comparison = _read_csv(run_dir / "model_backtest_comparison.csv")
    if comparison.empty:
        return PLACEHOLDER
    result = comparison.copy()
    format_map = {
        "RankIC_mean": False,
        "RankIC_IR": False,
        "top_group_ann_excess": True,
        "top_bottom_net_ann_return": True,
        "top_bottom_net_ir": False,
        "top_bottom_net_max_drawdown": True,
        "average_two_way_turnover": True,
    }
    display_columns = ["model_name"]
    labels = ["对象"]
    for column, percent in format_map.items():
        if column in result.columns:
            display = f"{column}_display"
            result[display] = result[column].map(lambda x, p=percent: _value(x, percent=p, digits=2 if p else 3))
            display_columns.append(display)
            labels.append(column)
    return _markdown_table(result, display_columns, labels)


def _failed_factor_section(run_dir: Path, demo_only: bool) -> str:
    if demo_only:
        return PLACEHOLDER
    summary = _read_csv(run_dir / "single_factor_summary.csv")
    if summary.empty:
        return PLACEHOLDER
    failed = summary.loc[summary.get("error", pd.Series(index=summary.index, dtype=object)).notna()].copy()
    weak = (
        summary.assign(strength=pd.to_numeric(summary.get("RankIC_mean"), errors="coerce").abs())
        .sort_values("strength")
        .head(5)
    )
    lines = []
    if not failed.empty:
        lines.append("计算或回测失败的因子：" + ", ".join(failed["factor_name"].astype(str).tolist()) + "。")
    lines.append(
        "训练验证期 RankIC 绝对值较低的代表因子：" + ", ".join(weak["factor_name"].astype(str).tolist()) + "。"
    )
    lines.append("弱因子和失败因子均保留在汇总表中，不因结果不理想而删除。")
    return "\n\n".join(lines)


def generate_research_report(
    config: Config,
    run_dir: Path,
    *,
    demo_only: bool,
    source_description: str,
    reproduction_command: str,
) -> tuple[Path, Path]:
    """Generate the run report and the repository-level research report."""

    audit = _read_csv(run_dir / "result_anomaly_audit.csv")
    audit_clean = not audit.empty and audit["status"].eq("pass").all()
    audit_summary = (
        "全部结果审计项通过。"
        if audit_clean
        else "存在 warning 或 fail；相关表现数字仅作为待复核的样本输出，不直接进入有效性结论。"
    )
    if demo_only:
        audit_summary = "本次为合成 Demo，只验证工程链路，不生成真实市场结论。"

    direct_conclusions = (
        "- 本地日频数据及辅助数据已通过当前数据契约并完成可追溯运行。\n"
        "- 单因子、模型、成本和稳健性数值均可回溯至本 run_id 的 CSV；若审计标为 warning，这些数值仍需解释后才能外部使用。"
        if not demo_only
        else f"- {PLACEHOLDER}"
    )
    markdown = f"""# QuantFactorLab A股多因子研究报告

> Run ID: `{config.run_id}`  
> 数据模式：`{"demo_only" if demo_only else "real_local_data"}`  
> 来源说明：{source_description}

## 1. 研究问题

检验本地 A 股日频价量因子能否在严格时间切分下提供稳定的下一交易日横截面排序信息，并比较最佳单因子、等权多因子、Ridge 与非线性模型。Top-Bottom 仅作为排序能力诊断，不等同于 A 股可直接执行的多空策略。

## 2. 数据与股票池

{_data_section(run_dir, demo_only)}

样本池按交易日动态形成，不要求股票在样本末仍然存续。原始授权数据不进入 Git，公开仓库仅保留代码、合成 Demo 和脱敏元数据。

## 3. 因子体系

项目保留 30 余个价量因子，覆盖动量、反转、波动率、流动性、量价关系和日内结构。完整定义见本 run 的 `factor_definition.csv`，公式与旧研究口径保持一致。

## 4. 数据预处理

执行字段标准化、价格与成交量合法性检查、ST/停牌/新股过滤、涨跌停近似或显式过滤、MAD 去极值、每日截面填充与 z-score。行业和市值可用时使用当日可得记录做中性化。缺少字段的降级情况记录在数据质量和结果审计中。

{_return_adjustment_section(run_dir, demo_only)}

## 5. 回测设计

固定切分为训练期 {config.train_start} 至 {config.train_end}、验证期 {config.valid_start} 至 {config.valid_end}、测试期 {config.test_start} 至 {config.test_end}。因子方向和筛选只使用训练/验证期，模型候选只在训练期拟合并由验证期选择，测试期只用于最终评价。

## 6. 交易假设

信号使用已滞后一日的因子，标签为信号日收盘至下一交易日收盘收益。现实模式记录停牌/涨跌停策略、调仓频率、双边换手，以及 0、5、10、20 bps 成本敏感性。个股做空、冲击成本、排队优先级和容量未被完整建模。

## 7. 单因子结果

{_single_factor_section(run_dir, demo_only)}

以上若为真实结果，仍须结合 `result_anomaly_audit.csv` 解读；排名靠前不自动代表可交易。

## 8. 多因子模型比较

{_model_section(run_dir, demo_only)}

模型比较使用共同有效股票池、同一标签和同一成本配置。MSE/MAE 仅是回归诊断，主要比较依据为 RankIC、分层收益、回撤、换手和成本后表现。

## 9. 成本与换手

详见 `cost_sensitivity.csv` 与 `turnover_summary.csv`。高换手因子在扣费后可能大幅衰减；当前成本模型仍未覆盖容量和非线性冲击成本。

## 10. 稳健性分析

详见 `annual_stability.csv`、小市值剔除结果及各对象的回测子目录。年度切片、市场状态和市值过滤仅用于展示，不参与因子筛选或参数调整。

## 11. 失败或无效因子

{_failed_factor_section(run_dir, demo_only)}

## 12. 局限性

- 未提供复权因子时，跨除权除息日期的价格收益可能失真。
- 若缺少上市日期或 ST 字段，相应股票池过滤无法完全实现。
- 日频等权回测不能还原真实成交冲击、容量和卖空约束。
- 极强 RankIC、年化收益或过小回撤必须先通过异常结果审计。
- 特征重要性只表示预测关联，不能解释为因果关系。

## 13. 可复现说明

- 复现命令：`{reproduction_command}`
- 固定随机种子：`{config.random_state}`。
- 完整参数：`config_resolved.yaml`。
- 数据身份：`data_fingerprint.json`。
- 软件与 Git 状态：`manifest.json`。

## 14. 结论

### 数据直接支持

{direct_conclusions}

### 合理推测

- 若扣费或剔除小市值后表现明显下降，可能存在换手、流动性或小市值暴露；该解释不是因果证明。
- 非线性模型相对 Ridge 的差异可能来自因子交互，但也可能来自样本噪声或模型复杂度。

### 尚未验证

- 实盘容量、冲击成本、卖空可得性和开收盘成交质量。
- 样本期之外及不同市场制度下的稳定性。
- 因子经济机制的因果解释。

### 审计结论

{audit_summary}
"""
    run_report = run_dir / "report.md"
    run_report.write_text(markdown, encoding="utf-8")
    repository_report = config.project_root / "reports" / "quantfactorlab_research_report.md"
    repository_report.parent.mkdir(parents=True, exist_ok=True)
    if not repository_report.exists():
        repository_report.write_text(markdown, encoding="utf-8")
    return run_report, repository_report


def generate_resume_evidence(
    config: Config,
    run_dir: Path,
    *,
    demo_only: bool,
    reproduction_command: str,
) -> Path:
    """Generate traceable evidence cards without promoting Demo performance."""

    repository_path = config.project_root / "docs" / "RESUME_EVIDENCE.md"
    repository_path.parent.mkdir(parents=True, exist_ok=True)
    run_path = run_dir / "resume_evidence.md"
    audit = _read_csv(run_dir / "result_anomaly_audit.csv")
    audit_clean = not audit.empty and audit["status"].eq("pass").all()
    status = "approved" if (not demo_only and audit_clean) else "review_required"
    lines = [
        "# Resume Evidence",
        "",
        f"- Run ID: `{config.run_id}`",
        f"- demo_only: `{'true' if demo_only else 'false'}`",
        f"- 表现指标状态: `{status}`",
        "",
    ]
    if demo_only:
        lines.extend(
            [
                "本次只有合成 Demo 结果，禁止把任何模拟收益、RankIC、IR 或回撤写入简历。",
                "",
                "## 待真实运行后填写",
                "",
                f"- RankIC：{PLACEHOLDER}",
                f"- Top-Bottom 年化收益：{PLACEHOLDER}",
                f"- 成本后收益：{PLACEHOLDER}",
                f"- 最大回撤：{PLACEHOLDER}",
            ]
        )
        markdown = "\n".join(lines) + "\n"
        run_path.write_text(markdown, encoding="utf-8")
        if not repository_path.exists():
            repository_path.write_text(markdown, encoding="utf-8")
        return run_path

    quality_path = run_dir / "data_quality.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    lines.extend(
        [
            "## 数据与工程证据",
            "",
            f"- **指标名称**：真实日频研究数据规模；记录数 `{int(quality.get('record_count', 0)):,}`，股票数 `{int(quality.get('stock_count', 0)):,}`，区间 `{quality.get('actual_min_date')} 至 {quality.get('actual_max_date')}`。",
            "- **指标定义**：通过标准数据契约并进入预处理面板的 date/code 记录、唯一股票和真实日期边界。",
            "- **分子和分母**：记录数为有效表行计数；股票数为 code 去重计数；不使用收益分子分母。",
            f"- **数据区间**：{quality.get('actual_min_date')} 至 {quality.get('actual_max_date')}。",
            "- **股票池**：本地日频文件中按日出现的股票，不按样本末存续状态事后筛选。",
            "- **基线与成本**：不适用，该卡描述数据规模。",
            f"- **来源文件**：`artifacts/{config.run_id}/data_quality.json`。",
            f"- **复现命令**：`{reproduction_command}`",
            "- **个人完成内容**：数据契约、字段映射、时点合并、质量审计、因子与模型流水线、可追溯产物。",
            "- **面试追问**：如何处理退市股票、停牌、复权、行业公告日和缺失字段？",
            "- **不能如何表述**：不能写成数据库覆盖全部 A 股，也不能暗示原始授权数据已公开。",
            "",
            "## 收益口径审计",
            "",
            _return_adjustment_section(run_dir, demo_only),
            "",
            "## 表现证据卡",
            "",
        ]
    )
    comparison = _read_csv(run_dir / "model_backtest_comparison.csv")
    if comparison.empty:
        lines.append(PLACEHOLDER)
    else:
        for _, row in comparison.iterrows():
            name = str(row.get("model_name", "unknown"))
            cost = str(row.get("cost_config", "见配置文件"))
            lines.extend(
                [
                    f"### {name}",
                    "",
                    f"- **指标名称**：测试集 RankIC 均值 `{_value(row.get('RankIC_mean'))}`；RankIC IR `{_value(row.get('RankIC_IR'))}`；Top-Bottom 成本后年化 `{_value(row.get('top_bottom_net_ann_return'), percent=True, digits=2)}`；成本后 IR `{_value(row.get('top_bottom_net_ir'))}`；最大回撤 `{_value(row.get('top_bottom_net_max_drawdown'), percent=True, digits=2)}`。",
                    "- **指标定义**：RankIC 为每日 score 与下一日收益的 Spearman 相关后取均值；年化收益由日净收益复利并按 252 日年化；IR 为日均净收益除以日收益标准差再乘 sqrt(252)；最大回撤为累计净值相对历史峰值的最大跌幅。",
                    "- **分子和分母**：RankIC 使用同日有效股票秩协方差与秩标准差；IR 分子为日均 Top-Bottom 净收益，分母为其日标准差；最大回撤分子为峰值减谷值，分母为此前峰值。",
                    f"- **数据区间**：{config.test_start} 至 {config.test_end}。",
                    "- **股票池**：四个比较对象共同拥有 score、label 且 is_tradable=True 的测试集交集。",
                    "- **基线**：每日有效股票全市场等权；Top-Bottom 为最高组减最低组，仅作排序诊断。",
                    f"- **交易成本**：{cost}。",
                    f"- **来源文件**：`artifacts/{config.run_id}/model_backtest_comparison.csv`。",
                    f"- **复现命令**：`{reproduction_command}`",
                    "- **个人完成内容**：模型统一接口、严格时间切分、共同股票池回测、成本与换手分析、防泄漏测试和模型卡。",
                    "- **面试追问**：为何选择该标签？如何证明测试集未参与筛选？成本如何作用于双边换手？",
                    "- **不能如何表述**：不能称为实盘收益、不能忽略卖空限制、不能把特征重要性说成因果、不能省略审计 warning。",
                    "",
                ]
            )
    if not audit_clean:
        lines.extend(
            [
                "## 当前使用限制",
                "",
                "结果审计仍含 warning 或 fail，因此上述表现数字只是可追溯的研究输出，暂不建议直接写入简历。先查看 `result_anomaly_audit.csv` 并完成解释或修复。",
            ]
        )
    markdown = "\n".join(lines) + "\n"
    run_path.write_text(markdown, encoding="utf-8")
    if not repository_path.exists():
        repository_path.write_text(markdown, encoding="utf-8")
    return run_path


__all__ = [
    "PLACEHOLDER",
    "generate_research_report",
    "generate_resume_evidence",
    "write_real_data_run_guide",
]
