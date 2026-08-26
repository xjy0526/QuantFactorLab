"""QuantFactorLab Streamlit home page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from shared import (  # noqa: E402
    cached_json,
    cached_table,
    configure_page,
    download_report,
    performance_caption,
    render_page_header,
    select_run,
    show_figure,
)


configure_page("研究概览")
run = select_run()
render_page_header(
    run,
    "研究概览",
    "面向量化研究员、投研产品经理与金融数据分析人员的可追溯因子研究工作台。",
)

quality = cached_json(run.run_id, "data_quality.json")
fingerprint = cached_json(run.run_id, "data_fingerprint.json")
factor_definition = cached_table(run.run_id, "factor_definition.csv")
manifest_models = run.manifest.get("models", [])

metric_columns = st.columns(6)
metric_columns[0].metric("数据模式", run.mode.upper())
metric_columns[1].metric(
    "数据区间",
    f"{fingerprint.get('date_min', quality.get('actual_min_date', '-'))}\n至 {fingerprint.get('date_max', quality.get('actual_max_date', '-'))}",
)
metric_columns[2].metric("股票数量", f"{int(fingerprint.get('stock_count', quality.get('stock_count', 0)) or 0):,}")
metric_columns[3].metric("交易日", f"{int(fingerprint.get('trading_day_count', 0) or 0):,}")
metric_columns[4].metric("因子数量", f"{len(factor_definition):,}")
metric_columns[5].metric("模型数量", f"{len(manifest_models) if isinstance(manifest_models, list) else 0}")

st.subheader("研究流程")
flow = pd.DataFrame(
    [
        ("01", "数据契约", "字段映射、时点合并与质量审计"),
        ("02", "因子研究", "因子注册、截面处理与训练验证筛选"),
        ("03", "分层回测", "20 组排序、基准、换手与交易约束"),
        ("04", "模型评价", "等权、Ridge、LightGBM / Fallback"),
        ("05", "证据沉淀", "run_id、配置、数据指纹与审计报告"),
    ],
    columns=["阶段", "模块", "研究产出"],
)
st.dataframe(flow, hide_index=True, use_container_width=True)

left, right = st.columns([1.15, 1])
with left:
    st.subheader("当前运行状态")
    audit_counts = run.manifest.get("audit_status_counts", {})
    status_frame = pd.DataFrame(
        [
            {"项目": "run_id", "值": run.run_id},
            {"项目": "运行状态", "值": run.status},
            {"项目": "完整流程", "值": "是" if run.completed_full_run else "否"},
            {"项目": "审计全部通过", "值": "是" if run.all_audit_checks_passed else "否"},
            {"项目": "审计计数", "值": str(audit_counts)},
            {"项目": "Git commit", "值": run.git_commit[:12]},
        ]
    )
    st.dataframe(status_frame, hide_index=True, use_container_width=True)
    download_report(run)
with right:
    st.subheader("核心用户")
    st.markdown("- 基金和券商量化研究员\n- 投研平台产品经理\n- 金融数据分析人员\n- 希望快速验证因子的研究人员")
    st.subheader("产品定位")
    st.write("以本地数据、显式时间边界和可审计运行记录为核心，将因子研究过程组织为可复现的研究证据。")

st.subheader("代表性研究图")
st.caption(performance_caption(run))
show_figure(
    run,
    ["model_top_bottom_comparison.png", "equal_weight_score_group_cumulative_excess.png"],
    "当前 run 的模型分层研究图",
)

st.warning(
    "免责声明：本平台用于量化研究与工程演示，不构成投资建议。Top-Bottom 包含研究型多空假设，"
    "未完整覆盖卖空限制、容量、冲击成本和排队成交；Demo 结果不得作为真实 A 股结论。"
)
