"""Deterministic SDK facade shared by Python callers and the FastAPI service."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from quantfactorlab.app.artifacts import (
    RunRecord,
    discover_runs,
    get_run,
    read_run_json,
    read_run_table,
    sanitize_public_metadata,
)
from quantfactorlab.backtest.artifacts import write_backtest_artifacts
from quantfactorlab.backtest.realistic import run_realistic_group_backtest
from quantfactorlab.config import Config, PROJECT_ROOT, make_config, parse_args
from quantfactorlab.data.loader import infer_field_map, validate_field_map
from quantfactorlab.data.preprocess import preprocess_daily_data
from quantfactorlab.data.providers import SyntheticDemoProvider
from quantfactorlab.evaluation.single_factor import apply_factor_directions
from quantfactorlab.exceptions import BacktestConfigurationError, DataSchemaError, FactorCalculationError
from quantfactorlab.factors.preprocess import preprocess_factors
from quantfactorlab.factors.registry import FactorRegistry, get_factor_registry
from quantfactorlab.sdk.contracts import QuantEvidence, SDKResult, json_safe
from quantfactorlab.sdk.errors import (
    FactorNotFoundError,
    MissingEvidenceError,
    RunNotFoundError,
    UnsupportedSDKOperationError,
)
from quantfactorlab.utils.io import ensure_output_dirs


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
DEFAULT_RUN_ID = "demo-showcase"
DEFAULT_UNIVERSE = "daily_tradable_universe"
DEFAULT_BENCHMARK = "daily_equal_weight_market"

METRIC_DEFINITIONS: dict[str, str] = {
    "coverage": "因子或预测值在目标股票池中的非缺失样本比例。",
    "RankIC_mean": "每日因子值与未来一期收益的截面 Spearman 相关系数均值。",
    "RankIC_IR": "RankIC 均值除以 RankIC 标准差并按 252 个交易日年化。",
    "group1_ann_excess_return": "最高分组相对每日全市场等权基准的年化超额收益。",
    "group1_information_ratio": "最高分组日超额收益的年化信息比率。",
    "top_bottom_ann_return": "最高组减最低组日收益形成的研究型多空组合年化收益。",
    "top_bottom_ir": "Top-Bottom 日收益的年化信息比率。",
    "top_bottom_max_drawdown": "Top-Bottom 累计净值相对历史峰值的最大回撤幅度。",
    "valid_days": "满足完整分组要求的有效交易日数量。",
    "common_universe_samples": "模型在统一测试股票池上的有效 date/code 样本数量。",
    "prediction_coverage": "模型在统一测试股票池上的预测覆盖率。",
    "top_group_ann_excess": "最高分组相对每日全市场等权基准的年化超额收益。",
    "top_group_information_ratio": "最高分组日超额收益的年化信息比率。",
    "top_bottom_gross_ann_return": "未扣交易成本的 Top-Bottom 年化收益。",
    "top_bottom_net_ann_return": "按配置扣除交易成本后的 Top-Bottom 年化收益。",
    "top_bottom_net_ir": "扣除交易成本后的 Top-Bottom 年化信息比率。",
    "top_bottom_net_max_drawdown": "扣除交易成本后的 Top-Bottom 最大回撤幅度。",
    "average_two_way_turnover": "Top 与 Bottom 两侧买卖金额绝对变化之和的日均比例。",
    "cost_erosion_ratio": "累计交易成本除以累计毛收益绝对值。",
    "yearly_ann_return_std": "可观察年份年化收益的标准差。",
    "fit_seconds": "模型拟合耗时，单位为秒。",
    "backtest_seconds": "回测耗时，单位为秒。",
    "rank_ic_mean": "每日分数与未来一期收益的截面 Spearman 相关系数均值。",
    "rank_ic_ir": "RankIC 均值除以标准差并按 252 个交易日年化。",
    "top_ann_excess_return": "最高分组相对每日全市场等权基准的年化超额收益。",
    "top_information_ratio": "最高分组日超额收益的年化信息比率。",
    "top_bottom_win_rate": "Top-Bottom 日净收益大于零的交易日比例。",
    "group_monotonicity": "各分组年化收益与由高到低组序的 Spearman 相关系数。",
    "average_one_way_turnover": "Top 与 Bottom 两侧平均单边日换手率。",
    "record_count": "标准化面板中的 date/code 记录数量。",
    "stock_count": "数据指纹中的唯一股票代码数量。",
    "trading_day_count": "数据指纹中的唯一交易日数量。",
    "portfolio_exposure": "按持仓权重加权的当日方向统一因子截面 z-score。",
    "universe_score": "所选方向统一因子截面 z-score 的等权均值。",
}


def _metric_definition(metric_name: str) -> str:
    """Return the definition for the final component of a qualified metric."""

    return METRIC_DEFINITIONS.get(metric_name.rsplit(".", 1)[-1], "由来源 artifact 定义的确定性聚合指标。")


def _metric_unit(metric_name: str) -> str:
    """Assign an explicit unit to one stored metric."""

    leaf = metric_name.rsplit(".", 1)[-1].lower()
    if leaf.endswith("seconds"):
        return "seconds"
    if "count" in leaf or leaf in {"valid_days", "common_universe_samples", "trading_day_count"}:
        return "count"
    if "return" in leaf or "drawdown" in leaf:
        return "decimal_return"
    if "coverage" in leaf or "win_rate" in leaf:
        return "decimal_rate"
    if "rankic_mean" in leaf or "rank_ic_mean" in leaf or "monotonicity" in leaf:
        return "correlation"
    if "turnover" in leaf or "ratio" in leaf or leaf.endswith("_ir"):
        return "ratio"
    return "numeric"


def _number(value: Any) -> float | int | None:
    """Return a finite numeric scalar or None."""

    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() and isinstance(value, int) else number


def _canonical_cost(value: Any) -> str:
    """Normalize cost metadata without evaluating arbitrary code."""

    parsed = value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            parsed = value
    if isinstance(parsed, Mapping):
        return json.dumps(json_safe(parsed), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(parsed or "not_specified")


def _artifact_uri(run_id: str, relative_name: str) -> str:
    """Create a logical artifact identifier instead of exposing a server path."""

    clean = Path(relative_name).as_posix().lstrip("/")
    return f"artifact://{run_id}/{clean}"


@dataclass
class _DemoPanel:
    """In-memory factor panel derived from the public synthetic data."""

    config: Config
    panel: pd.DataFrame
    oriented_columns: dict[str, str]
    warnings: list[str]


class QuantFactorLabSDK:
    """Stable facade for artifact queries and synchronous Demo analytics."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        artifacts_root: Path | None = None,
        default_run_id: str = DEFAULT_RUN_ID,
        registry: FactorRegistry | None = None,
        allow_real_artifacts: bool = True,
    ) -> None:
        self.project_root = project_root.resolve()
        self.artifacts_root = (artifacts_root or self.project_root / "artifacts").resolve()
        self.default_run_id = default_run_id
        self.registry = registry or get_factor_registry()
        self.allow_real_artifacts = allow_real_artifacts
        self._demo_cache: dict[tuple[str, tuple[str, ...]], _DemoPanel] = {}

    def _record(self, run_id: str | None) -> RunRecord:
        active_run = run_id or self.default_run_id
        if not RUN_ID_PATTERN.fullmatch(active_run):
            raise RunNotFoundError("run_id 格式非法；仅允许字母、数字、点、下划线和连字符。")
        record = get_run(discover_runs(self.artifacts_root, self.project_root), active_run)
        if record is None:
            raise RunNotFoundError(f"未找到 run_id: {active_run}")
        if record.is_real_data and not self.allow_real_artifacts:
            raise UnsupportedSDKOperationError("当前服务未配置认证，API v1 拒绝读取 Real run；请使用受信本地 SDK。")
        return record

    def _factor_names(self, names: Sequence[str]) -> tuple[str, ...]:
        unique = tuple(dict.fromkeys(str(name) for name in names if str(name)))
        if not unique:
            raise FactorNotFoundError("至少需要一个因子名称。")
        for name in unique:
            try:
                self.registry.get(name)
            except KeyError as exc:
                raise FactorNotFoundError(f"未知因子: {name}") from exc
        return unique

    @staticmethod
    def _date_bounds(record: RunRecord, purpose: str = "research") -> tuple[str, str]:
        parameters = record.manifest.get("parameters", {})
        if purpose == "validation":
            start = parameters.get("valid_start")
            end = parameters.get("valid_end")
        elif purpose == "test":
            start = parameters.get("test_start")
            end = parameters.get("test_end")
        else:
            start = record.manifest.get("data_start")
            end = record.manifest.get("data_end")
            fingerprint = record.manifest.get("data_fingerprint", {})
            start = start or (fingerprint.get("date_min") if isinstance(fingerprint, Mapping) else None)
            end = end or (fingerprint.get("date_max") if isinstance(fingerprint, Mapping) else None)
            start = start or parameters.get("start_date")
            end = end or parameters.get("end_date")
        return str(start or "unknown"), str(end or "unknown")

    @staticmethod
    def _audit_status(record: RunRecord) -> dict[str, Any]:
        return {
            "status": record.status,
            "passed": record.all_audit_checks_passed,
            "counts": json_safe(record.manifest.get("audit_status_counts", {})),
        }

    @staticmethod
    def _manifest_warnings(record: RunRecord) -> list[str]:
        warnings: list[str] = []
        if record.demo_only:
            warnings.append("当前结果来自完全合成 Demo，只能用于功能验证，不能解释为真实 A 股结论。")
        if not record.all_audit_checks_passed:
            warnings.append("来源 run 尚未通过全部审计；确定性报告结论必须保留该限制。")
        warnings.extend(str(item) for item in record.manifest.get("warnings", []) if str(item))
        for item in record.manifest.get("result_anomaly_checks", []):
            if isinstance(item, Mapping) and item.get("status") in {"warning", "fail"}:
                warnings.append(f"{item.get('check', 'audit')}: {item.get('required_action', 'review required')}")
        return list(dict.fromkeys(warnings))

    @staticmethod
    def _public_config(record: RunRecord) -> dict[str, Any]:
        parameters = record.manifest.get("parameters", {})
        return json_safe(sanitize_public_metadata(parameters))

    def _result(
        self,
        *,
        operation: str,
        record: RunRecord,
        data_start: str,
        data_end: str,
        universe: str,
        factors: Sequence[str],
        results: Mapping[str, Any],
        metric_definitions: Mapping[str, str],
        evidence_files: Sequence[str],
        warnings: Sequence[str] = (),
        evidence: Sequence[QuantEvidence] = (),
        run_id: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> SDKResult:
        return SDKResult(
            operation=operation,
            run_id=run_id or record.run_id,
            data_start=data_start,
            data_end=data_end,
            universe=universe,
            factors=tuple(factors),
            results=json_safe(results),
            metric_definitions=dict(metric_definitions),
            config=json_safe(config if config is not None else self._public_config(record)),
            evidence_files=tuple(evidence_files),
            audit_status=self._audit_status(record),
            warnings=tuple(dict.fromkeys([*self._manifest_warnings(record), *warnings])),
            is_real_data=record.is_real_data,
            demo_only=record.demo_only,
            evidence=tuple(evidence),
        )

    def get_factor_catalog(
        self,
        *,
        run_id: str | None = None,
        names: Sequence[str] | None = None,
        category: str | None = None,
    ) -> SDKResult:
        """Return registered factor metadata and availability in one run."""

        record = self._record(run_id)
        selected = self.registry.list(category)
        if names is not None:
            requested = set(self._factor_names(names))
            selected = [spec for spec in selected if spec.name in requested]
        if not selected:
            raise FactorNotFoundError(f"没有匹配的因子: category={category!r}")
        available_frame = read_run_table(record, "factor_definition.csv")
        available = set(available_frame.get("factor_name", pd.Series(dtype=str)).astype(str))
        rows = []
        for spec in selected:
            row = asdict(spec)
            row["required_columns"] = list(spec.required_columns)
            row["available_in_run"] = spec.name in available
            rows.append(row)
        start, end = self._date_bounds(record)
        return self._result(
            operation="get_factor_catalog",
            record=record,
            data_start=start,
            data_end=end,
            universe=DEFAULT_UNIVERSE,
            factors=[spec.name for spec in selected],
            results={"count": len(rows), "factors": rows},
            metric_definitions={},
            evidence_files=[_artifact_uri(record.run_id, "factor_definition.csv")],
        )

    def evaluate_factor(self, factor_name: str, *, run_id: str | None = None) -> SDKResult:
        """Read one factor's frozen training/validation evaluation evidence."""

        factor = self._factor_names([factor_name])[0]
        record = self._record(run_id)
        summary = read_run_table(record, "single_factor_summary.csv")
        if summary.empty or "factor_name" not in summary:
            raise MissingEvidenceError(f"run {record.run_id} 缺少 single_factor_summary.csv。")
        matched = summary.loc[summary["factor_name"].astype(str).eq(factor)]
        if matched.empty:
            raise MissingEvidenceError(
                f"因子 {factor} 已注册，但 run {record.run_id} 没有其评价结果；可能缺少依赖字段。"
            )
        row = matched.iloc[0].to_dict()
        start, end = self._date_bounds(record, "validation")
        source = _artifact_uri(record.run_id, "single_factor_summary.csv")
        metric_names = [
            "coverage",
            "RankIC_mean",
            "RankIC_IR",
            "group1_ann_excess_return",
            "group1_information_ratio",
            "top_bottom_ann_return",
            "top_bottom_ir",
            "top_bottom_max_drawdown",
            "valid_days",
        ]
        metrics: dict[str, float | int] = {}
        for name in metric_names:
            value = _number(row.get(name))
            if value is not None:
                metrics[name] = value
        evidence = tuple(
            QuantEvidence(
                metric_name=f"factor.{factor}.{name}",
                metric_value=value,
                unit=_metric_unit(name),
                definition=_metric_definition(name),
                data_start=start,
                data_end=end,
                universe=DEFAULT_UNIVERSE,
                benchmark=DEFAULT_BENCHMARK,
                cost_assumption="legacy grouped evaluation; explicit trading costs not deducted",
                source_run_id=record.run_id,
                source_artifact=source,
                audit_passed=record.all_audit_checks_passed,
                caveats=("Top-Bottom is a ranking diagnostic and not a directly executable A-share short strategy.",),
            )
            for name, value in metrics.items()
        )
        definitions = {name: _metric_definition(name) for name in metrics}
        return self._result(
            operation="evaluate_factor",
            record=record,
            data_start=start,
            data_end=end,
            universe=DEFAULT_UNIVERSE,
            factors=[factor],
            results={"factor_name": factor, "metrics": metrics},
            metric_definitions=definitions,
            evidence_files=[source],
            evidence=evidence,
        )

    def _demo_config(self, record: RunRecord) -> Config:
        args = parse_args(
            [
                "--config",
                str(self.project_root / "configs" / "demo.yaml"),
                "--run-id",
                record.run_id,
            ]
        )
        config = make_config(args)
        cache_root = self.artifacts_root / ".sdk-cache" / record.run_id
        config = replace(
            config,
            output_dir=cache_root,
            cache_dir=cache_root / "cache",
            figure_dir=cache_root / "figures",
            tables_dir=cache_root / "tables",
            csv_dir=cache_root / "tables",
            log_dir=cache_root / "logs",
        )
        ensure_output_dirs(config)
        return config

    def _load_demo_panel(self, record: RunRecord, factors: Sequence[str]) -> _DemoPanel:
        if not record.demo_only:
            raise UnsupportedSDKOperationError(
                "证券级评分、组合暴露和动态回测仅在合成 Demo 模式同步开放；Real run 只能读取聚合证据。"
            )
        names = self._factor_names(factors)
        key = (record.run_id, tuple(sorted(names)))
        cached = self._demo_cache.get(key)
        if cached is not None:
            return cached

        config = self._demo_config(record)
        provider = SyntheticDemoProvider(self.project_root / "data" / "demo")
        loaded = provider.load(config)
        field_map = infer_field_map(loaded.data_dictionary)
        validate_field_map(field_map)
        daily = preprocess_daily_data(loaded.market, field_map, config)
        try:
            raw, computed = self.registry.compute(daily, config, names=names, strict_dependencies=True)
        except (DataSchemaError, FactorCalculationError) as exc:
            raise MissingEvidenceError(str(exc)) from exc
        processed, processed_columns = preprocess_factors(raw, computed, config)
        directions = read_run_table(record, "factor_direction.csv")
        warnings: list[str] = []
        if directions.empty:
            warnings.append("来源 run 缺少 factor_direction.csv；因子方向默认按 +1 处理。")
            directions = pd.DataFrame({"factor_name": processed_columns, "direction": 1})
        oriented, oriented_columns = apply_factor_directions(processed, processed_columns, directions)
        bundle = _DemoPanel(
            config=config,
            panel=oriented,
            oriented_columns=dict(zip(processed_columns, oriented_columns)),
            warnings=warnings,
        )
        self._demo_cache[key] = bundle
        return bundle

    @staticmethod
    def _snapshot(
        bundle: _DemoPanel,
        factors: Sequence[str],
        *,
        as_of_date: str | None,
        codes: Sequence[str] | None,
    ) -> tuple[pd.DataFrame, pd.Timestamp, list[str]]:
        panel = bundle.panel
        oriented = [bundle.oriented_columns[name] for name in factors]
        available_dates = pd.DatetimeIndex(panel["date"].dropna().unique()).sort_values()
        if available_dates.empty:
            raise MissingEvidenceError("Demo 因子面板没有可用日期。")
        as_of = available_dates[-1] if as_of_date is None else pd.Timestamp(as_of_date)
        if as_of not in available_dates:
            raise MissingEvidenceError(f"请求日期 {as_of.date()} 不在 Demo 交易日历中。")
        snapshot = panel.loc[panel["date"].eq(as_of)].copy()
        snapshot = snapshot.loc[snapshot["is_tradable"].fillna(False).astype(bool)]
        warnings: list[str] = []
        if codes is not None:
            requested = set(str(code) for code in codes)
            present = set(snapshot["code"].astype(str))
            missing_codes = sorted(requested - present)
            if missing_codes:
                warnings.append(f"{len(missing_codes)} 个代码在请求日不可用或不可交易。")
            snapshot = snapshot.loc[snapshot["code"].astype(str).isin(requested)]
        missing_factor_rows = int(snapshot[oriented].isna().any(axis=1).sum())
        if missing_factor_rows:
            warnings.append(f"{missing_factor_rows} 条记录因所选因子缺失被明确剔除。")
            snapshot = snapshot.dropna(subset=oriented)
        if snapshot.empty:
            raise MissingEvidenceError("请求股票池没有同时具备全部所选因子的可交易样本。")
        snapshot["score"] = snapshot[oriented].mean(axis=1)
        return snapshot, as_of, warnings

    def _new_operation_run(
        self,
        *,
        source: RunRecord,
        operation: str,
        factors: Sequence[str],
        data_start: str,
        data_end: str,
        universe: str,
        results: Mapping[str, Any],
        config: Mapping[str, Any],
        warnings: Sequence[str],
        evidence: Sequence[QuantEvidence] = (),
    ) -> tuple[str, tuple[str, ...]]:
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
        run_id = f"sdk-{operation}-{stamp}"
        run_dir = self.artifacts_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        result_path = run_dir / "result.json"
        evidence_path = run_dir / "evidence.json"
        result_path.write_text(json.dumps(json_safe(results), ensure_ascii=False, indent=2), encoding="utf-8")
        evidence_path.write_text(
            json.dumps([item.to_dict() for item in evidence], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        fingerprint = source.manifest.get("data_fingerprint", {})
        if not isinstance(fingerprint, Mapping):
            fingerprint = {"aggregate_sha256": str(fingerprint)}
        manifest = {
            "schema_version": "1.0",
            "run_id": run_id,
            "status": "completed",
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "operation": operation,
            "source_run_id": source.run_id,
            "parameters": json_safe(config),
            "data_fingerprint": json_safe(fingerprint),
            "data_start": data_start,
            "data_end": data_end,
            "universe": universe,
            "factors": list(factors),
            "is_real_data": source.is_real_data,
            "demo_only": source.demo_only,
            "completed_full_run": True,
            "all_audit_checks_passed": source.all_audit_checks_passed,
            "audit_status_counts": source.manifest.get("audit_status_counts", {}),
            "warnings": list(dict.fromkeys(warnings)),
            "outputs": ["result.json", "evidence.json"],
            "privacy": "No raw market observations, server paths, or credentials are stored.",
        }
        (run_dir / "manifest.json").write_text(
            json.dumps(json_safe(manifest), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return run_id, (
            _artifact_uri(run_id, "result.json"),
            _artifact_uri(run_id, "evidence.json"),
            _artifact_uri(run_id, "manifest.json"),
        )

    def score_universe(
        self,
        factors: Sequence[str],
        *,
        run_id: str | None = None,
        as_of_date: str | None = None,
        codes: Sequence[str] | None = None,
        max_results: int = 100,
    ) -> SDKResult:
        """Score the synthetic Demo universe with oriented processed factors."""

        names = self._factor_names(factors)
        if max_results < 1:
            raise ValueError("max_results 必须大于 0。")
        source = self._record(run_id)
        bundle = self._load_demo_panel(source, names)
        snapshot, as_of, snapshot_warnings = self._snapshot(
            bundle,
            names,
            as_of_date=as_of_date,
            codes=codes,
        )
        oriented = [bundle.oriented_columns[name] for name in names]
        rows = []
        for _, row in snapshot.sort_values("score", ascending=False).head(max_results).iterrows():
            rows.append(
                {
                    "code": str(row["code"]),
                    "score": float(row["score"]),
                    "factor_exposures": {name: float(row[column]) for name, column in zip(names, oriented)},
                }
            )
        warnings = [*bundle.warnings, *snapshot_warnings]
        if len(snapshot) > max_results:
            warnings.append(f"结果按 score 从高到低仅返回前 {max_results} 条；完整样本数为 {len(snapshot)}。")
        operation_config = {
            "source_run_id": source.run_id,
            "as_of_date": str(as_of.date()),
            "factors": list(names),
            "max_results": max_results,
            "factor_direction_source": "training/validation factor_direction.csv",
        }
        operation_results = {"as_of_date": str(as_of.date()), "sample_count": len(snapshot), "scores": rows}
        child_run, files = self._new_operation_run(
            source=source,
            operation="score-universe",
            factors=names,
            data_start=str(as_of.date()),
            data_end=str(as_of.date()),
            universe=DEFAULT_UNIVERSE,
            results=operation_results,
            config=operation_config,
            warnings=warnings,
        )
        child_record = self._record(child_run)
        return self._result(
            operation="score_universe",
            record=child_record,
            run_id=child_run,
            data_start=str(as_of.date()),
            data_end=str(as_of.date()),
            universe=DEFAULT_UNIVERSE,
            factors=names,
            results=operation_results,
            metric_definitions={"score": METRIC_DEFINITIONS["universe_score"]},
            config=operation_config,
            evidence_files=files,
            warnings=[*warnings, "该接口同步执行且仅支持合成 Demo 的证券级计算。"],
        )

    def analyze_portfolio_exposure(
        self,
        holdings: Mapping[str, float],
        factors: Sequence[str],
        *,
        run_id: str | None = None,
        as_of_date: str | None = None,
    ) -> SDKResult:
        """Calculate weighted oriented-factor exposure for a long-only Demo portfolio."""

        names = self._factor_names(factors)
        if not holdings:
            raise ValueError("holdings 不能为空。")
        cleaned = {str(code): float(weight) for code, weight in holdings.items()}
        if any(not math.isfinite(weight) or weight < 0 for weight in cleaned.values()):
            raise ValueError("持仓权重必须是有限的非负数。")
        total_weight = sum(cleaned.values())
        if total_weight <= 0:
            raise ValueError("持仓总权重必须大于 0。")
        normalized = {code: weight / total_weight for code, weight in cleaned.items()}
        source = self._record(run_id)
        bundle = self._load_demo_panel(source, names)
        snapshot, as_of, snapshot_warnings = self._snapshot(
            bundle,
            names,
            as_of_date=as_of_date,
            codes=list(normalized),
        )
        available = set(snapshot["code"].astype(str))
        covered_weights = {code: weight for code, weight in normalized.items() if code in available}
        covered_total = sum(covered_weights.values())
        if covered_total <= 0:
            raise MissingEvidenceError("持仓在请求日没有可用因子暴露。")
        renormalized = {code: weight / covered_total for code, weight in covered_weights.items()}
        indexed = snapshot.set_index(snapshot["code"].astype(str))
        exposures: dict[str, float] = {}
        for factor in names:
            column = bundle.oriented_columns[factor]
            exposures[factor] = float(
                sum(renormalized[code] * float(indexed.at[code, column]) for code in renormalized)
            )
        portfolio_score = float(sum(exposures.values()) / len(exposures))
        warnings = [*bundle.warnings, *snapshot_warnings]
        if not math.isclose(total_weight, 1.0):
            warnings.append("输入持仓权重和不为 1，已按总权重确定性归一化。")
        if covered_total < 1.0:
            warnings.append("不可用持仓已剔除，其余持仓重新归一化；coverage_ratio 已返回。")
        data_date = str(as_of.date())
        operation_config = {
            "source_run_id": source.run_id,
            "as_of_date": data_date,
            "factors": list(names),
            "weighting": "normalized user-supplied long-only weights",
        }
        operation_results = {
            "as_of_date": data_date,
            "holding_count": len(cleaned),
            "covered_holding_count": len(covered_weights),
            "coverage_ratio": covered_total,
            "portfolio_score": portfolio_score,
            "factor_exposures": exposures,
        }
        placeholder_run_id = "pending"
        evidence = tuple(
            QuantEvidence(
                metric_name=f"portfolio.{factor}.portfolio_exposure",
                metric_value=value,
                unit="zscore",
                definition=METRIC_DEFINITIONS["portfolio_exposure"],
                data_start=data_date,
                data_end=data_date,
                universe="user_supplied_portfolio",
                benchmark="not_applicable",
                cost_assumption="not_applicable",
                source_run_id=placeholder_run_id,
                source_artifact="pending",
                audit_passed=source.all_audit_checks_passed,
                caveats=("Exposure is descriptive and is not a forecast or causal attribution.",),
            )
            for factor, value in exposures.items()
        )
        child_run, files = self._new_operation_run(
            source=source,
            operation="portfolio-exposure",
            factors=names,
            data_start=data_date,
            data_end=data_date,
            universe="user_supplied_portfolio",
            results=operation_results,
            config=operation_config,
            warnings=warnings,
        )
        evidence = tuple(
            replace(
                item,
                source_run_id=child_run,
                source_artifact=_artifact_uri(child_run, "result.json"),
            )
            for item in evidence
        )
        (self.artifacts_root / child_run / "evidence.json").write_text(
            json.dumps([item.to_dict() for item in evidence], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        child_record = self._record(child_run)
        return self._result(
            operation="analyze_portfolio_exposure",
            record=child_record,
            run_id=child_run,
            data_start=data_date,
            data_end=data_date,
            universe="user_supplied_portfolio",
            factors=names,
            results=operation_results,
            metric_definitions={factor: METRIC_DEFINITIONS["portfolio_exposure"] for factor in names},
            config=operation_config,
            evidence_files=files,
            warnings=[*warnings, "该接口同步执行且仅支持合成 Demo 的证券级计算。"],
            evidence=evidence,
        )

    def run_backtest(
        self,
        factor_name: str,
        *,
        run_id: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        commission_bps: float = 5.0,
        slippage_bps: float = 5.0,
        stamp_duty_bps: float = 10.0,
        rebalance_frequency: str = "daily",
    ) -> SDKResult:
        """Run the existing realistic 20-group engine synchronously on Demo data."""

        factor = self._factor_names([factor_name])[0]
        source = self._record(run_id)
        bundle = self._load_demo_panel(source, [factor])
        default_start, default_end = self._date_bounds(source, "test")
        start = pd.Timestamp(start_date or default_start)
        end = pd.Timestamp(end_date or default_end)
        if start > end:
            raise ValueError("start_date 不能晚于 end_date。")
        panel = bundle.panel.loc[bundle.panel["date"].between(start, end)].copy()
        if panel.empty:
            raise MissingEvidenceError("请求日期范围内没有 Demo 因子样本。")
        score_col = bundle.oriented_columns[factor]
        child_run = f"sdk-backtest-{datetime.now():%Y%m%dT%H%M%S%f}"
        config = replace(
            bundle.config,
            run_id=child_run,
            start_date=str(start.date()),
            end_date=str(end.date()),
            test_start=str(start.date()),
            test_end=str(end.date()),
            backtest_mode="realistic",
            commission_bps=float(commission_bps),
            slippage_bps=float(slippage_bps),
            stamp_duty_bps=float(stamp_duty_bps),
            rebalance_frequency=rebalance_frequency,
        )
        try:
            result = run_realistic_group_backtest(
                panel,
                score_col,
                config,
                universe=DEFAULT_UNIVERSE,
                signal_is_effective=True,
                selection_uses_test=False,
            )
        except BacktestConfigurationError as exc:
            raise MissingEvidenceError(str(exc)) from exc
        selection_row = result.audit_flags["check"].eq("factor_selection_test_leakage")
        result.audit_flags.loc[selection_row, "status"] = "warning"
        result.audit_flags.loc[selection_row, "evidence"] = (
            "Factor was supplied by the SDK caller; selection provenance cannot be independently verified."
        )
        paths = write_backtest_artifacts(result, self.artifacts_root)
        run_dir = self.artifacts_root / child_run
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_fingerprint = source.manifest.get("data_fingerprint", {})
        if not isinstance(source_fingerprint, Mapping):
            source_fingerprint = {"aggregate_sha256": str(source_fingerprint)}
        audit_passed = source.all_audit_checks_passed and not result.audit_flags["status"].eq("fail").any()
        manifest.update(
            {
                "schema_version": "1.0",
                "status": "completed",
                "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "operation": "backtest",
                "source_run_id": source.run_id,
                "data_fingerprint": json_safe(source_fingerprint),
                "data_start": str(start.date()),
                "data_end": str(end.date()),
                "is_real_data": source.is_real_data,
                "demo_only": source.demo_only,
                "completed_full_run": True,
                "all_audit_checks_passed": audit_passed,
                "audit_status_counts": result.audit_flags["status"].value_counts().to_dict(),
                "parameters": {"source_run_id": source.run_id, **result.cost_config},
                "warnings": [
                    "Synchronous SDK backtests are limited to synthetic Demo data.",
                    "Caller-supplied factor selection provenance is not independently verified.",
                ],
                "privacy": "No raw market observations, server paths, or credentials are stored.",
            }
        )
        manifest_path.write_text(json.dumps(json_safe(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
        cost = _canonical_cost(result.cost_config)
        evidence = tuple(
            QuantEvidence(
                metric_name=f"backtest.{factor}.{name}",
                metric_value=value,
                unit=_metric_unit(name),
                definition=_metric_definition(name),
                data_start=str(start.date()),
                data_end=str(end.date()),
                universe=DEFAULT_UNIVERSE,
                benchmark=DEFAULT_BENCHMARK,
                cost_assumption=cost,
                source_run_id=child_run,
                source_artifact=_artifact_uri(child_run, "tables/summary_metrics.csv"),
                audit_passed=audit_passed,
                caveats=(
                    "Synthetic Demo only.",
                    "Top-Bottom includes a research short leg and is not directly executable in A shares.",
                ),
            )
            for name, raw_value in result.summary_metrics.items()
            if (value := _number(raw_value)) is not None
        )
        evidence_path = run_dir / "evidence.json"
        evidence_path.write_text(
            json.dumps([item.to_dict() for item in evidence], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        evidence_files = [_artifact_uri(child_run, path.relative_to(run_dir).as_posix()) for path in paths.values()]
        evidence_files.append(_artifact_uri(child_run, "evidence.json"))
        evidence_files = list(dict.fromkeys(evidence_files))
        warnings = [
            *bundle.warnings,
            "回测同步执行且仅支持合成 Demo；长任务生产化需要外部任务队列。",
            "因子由调用方指定，SDK 无法独立证明其选择过程未查看测试集。",
            "Top-Bottom 含研究型空头腿，不代表 A 股可直接执行收益。",
        ]
        child_record = self._record(child_run)
        return self._result(
            operation="run_backtest",
            record=child_record,
            run_id=child_run,
            data_start=str(start.date()),
            data_end=str(end.date()),
            universe=DEFAULT_UNIVERSE,
            factors=[factor],
            results={"summary_metrics": result.summary_metrics},
            metric_definitions={name: _metric_definition(name) for name in result.summary_metrics},
            config={"source_run_id": source.run_id, **result.cost_config},
            evidence_files=evidence_files,
            warnings=warnings,
            evidence=evidence,
        )

    def _read_evidence_file(self, record: RunRecord) -> tuple[QuantEvidence, ...]:
        path = record.path / "evidence.json"
        if not path.exists():
            return ()
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return ()
        evidence: list[QuantEvidence] = []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, Mapping):
                continue
            try:
                evidence.append(
                    QuantEvidence(
                        metric_name=str(row["metric_name"]),
                        metric_value=row["metric_value"],
                        unit=str(row["unit"]),
                        definition=str(row["definition"]),
                        data_start=str(row["data_start"]),
                        data_end=str(row["data_end"]),
                        universe=str(row["universe"]),
                        benchmark=str(row["benchmark"]),
                        cost_assumption=str(row["cost_assumption"]),
                        source_run_id=str(row["source_run_id"]),
                        source_artifact=str(row["source_artifact"]),
                        audit_passed=bool(row["audit_passed"]),
                        caveats=tuple(str(item) for item in row.get("caveats", [])),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return tuple(evidence)

    def _parent_evidence(self, record: RunRecord) -> tuple[QuantEvidence, ...]:
        evidence: list[QuantEvidence] = []
        start, end = self._date_bounds(record)
        fingerprint = read_run_json(record, "data_fingerprint.json", self.project_root)
        source = _artifact_uri(record.run_id, "data_fingerprint.json")
        for name in ("record_count", "stock_count", "trading_day_count"):
            value = _number(fingerprint.get(name))
            if value is not None:
                evidence.append(
                    QuantEvidence(
                        metric_name=f"data.{name}",
                        metric_value=value,
                        unit="count",
                        definition=METRIC_DEFINITIONS[name],
                        data_start=start,
                        data_end=end,
                        universe=DEFAULT_UNIVERSE,
                        benchmark="not_applicable",
                        cost_assumption="not_applicable",
                        source_run_id=record.run_id,
                        source_artifact=source,
                        audit_passed=record.all_audit_checks_passed,
                        caveats=("Demo counts describe synthetic data when demo_only=true.",),
                    )
                )

        factor_summary = read_run_table(record, "single_factor_summary.csv")
        valid_start, valid_end = self._date_bounds(record, "validation")
        factor_source = _artifact_uri(record.run_id, "single_factor_summary.csv")
        for _, row in factor_summary.iterrows():
            factor = str(row.get("factor_name", ""))
            if not factor:
                continue
            for name in (
                "coverage",
                "RankIC_mean",
                "RankIC_IR",
                "group1_ann_excess_return",
                "group1_information_ratio",
                "top_bottom_ann_return",
                "top_bottom_ir",
                "top_bottom_max_drawdown",
                "valid_days",
            ):
                value = _number(row.get(name))
                if value is None:
                    continue
                evidence.append(
                    QuantEvidence(
                        metric_name=f"factor.{factor}.{name}",
                        metric_value=value,
                        unit=_metric_unit(name),
                        definition=_metric_definition(name),
                        data_start=valid_start,
                        data_end=valid_end,
                        universe=DEFAULT_UNIVERSE,
                        benchmark=DEFAULT_BENCHMARK,
                        cost_assumption="legacy grouped evaluation; explicit trading costs not deducted",
                        source_run_id=record.run_id,
                        source_artifact=factor_source,
                        audit_passed=record.all_audit_checks_passed,
                        caveats=("Top-Bottom is a ranking diagnostic, not a directly executable short strategy.",),
                    )
                )

        comparison = read_run_table(record, "model_backtest_comparison.csv")
        test_start, test_end = self._date_bounds(record, "test")
        comparison_source = _artifact_uri(record.run_id, "model_backtest_comparison.csv")
        ignored = {"model_name", "score_column", "cost_config"}
        for _, row in comparison.iterrows():
            model = str(row.get("model_name", ""))
            if not model:
                continue
            cost = _canonical_cost(row.get("cost_config"))
            for raw_name, raw_value in row.items():
                metric_name = str(raw_name)
                if metric_name in ignored:
                    continue
                value = _number(raw_value)
                if value is None:
                    continue
                evidence.append(
                    QuantEvidence(
                        metric_name=f"model.{model}.{metric_name}",
                        metric_value=value,
                        unit=_metric_unit(metric_name),
                        definition=_metric_definition(metric_name),
                        data_start=test_start,
                        data_end=test_end,
                        universe=DEFAULT_UNIVERSE,
                        benchmark=DEFAULT_BENCHMARK,
                        cost_assumption=cost,
                        source_run_id=record.run_id,
                        source_artifact=comparison_source,
                        audit_passed=record.all_audit_checks_passed,
                        caveats=("Feature importance and predictive association are not causal effects.",),
                    )
                )
        return tuple(evidence)

    def get_run_evidence(self, run_id: str | None = None) -> SDKResult:
        """Return traceable aggregate evidence without exposing raw data or paths."""

        record = self._record(run_id)
        evidence = self._read_evidence_file(record) or self._parent_evidence(record)
        start, end = self._date_bounds(record)
        if start == "unknown":
            start = str(record.manifest.get("data_start", "unknown"))
            end = str(record.manifest.get("data_end", "unknown"))
        allowlisted = [
            "manifest.json",
            "data_fingerprint.json",
            "data_quality.json",
            "factor_definition.csv",
            "single_factor_summary.csv",
            "selected_factors.csv",
            "model_backtest_comparison.csv",
            "result.json",
            "evidence.json",
            "tables/summary_metrics.csv",
            "tables/audit.csv",
        ]
        files = [_artifact_uri(record.run_id, name) for name in allowlisted if (record.path / name).is_file()]
        warnings: list[str] = []
        if not evidence:
            warnings.append("该 run 没有可供报告引用的聚合 QuantEvidence。")
        return self._result(
            operation="get_run_evidence",
            record=record,
            data_start=start,
            data_end=end,
            universe=str(record.manifest.get("universe", DEFAULT_UNIVERSE)),
            factors=tuple(str(name) for name in record.manifest.get("factors", [])),
            results={
                "source_run_id": record.manifest.get("source_run_id"),
                "status": record.status,
                "evidence_count": len(evidence),
                "evidence": [item.to_dict() for item in evidence],
            },
            metric_definitions={item.metric_name: item.definition for item in evidence},
            evidence_files=files,
            warnings=warnings,
            evidence=evidence,
        )


_DEFAULT_SDK: QuantFactorLabSDK | None = None


def get_default_sdk() -> QuantFactorLabSDK:
    """Return the process-local default SDK instance."""

    global _DEFAULT_SDK
    if _DEFAULT_SDK is None:
        _DEFAULT_SDK = QuantFactorLabSDK()
    return _DEFAULT_SDK


def evaluate_factor(factor_name: str, *, run_id: str | None = None) -> SDKResult:
    """Evaluate one factor through the default SDK."""

    return get_default_sdk().evaluate_factor(factor_name, run_id=run_id)


def score_universe(factors: Sequence[str], **kwargs: Any) -> SDKResult:
    """Score a Demo universe through the default SDK."""

    return get_default_sdk().score_universe(factors, **kwargs)


def analyze_portfolio_exposure(holdings: Mapping[str, float], factors: Sequence[str], **kwargs: Any) -> SDKResult:
    """Analyze Demo portfolio exposure through the default SDK."""

    return get_default_sdk().analyze_portfolio_exposure(holdings, factors, **kwargs)


def run_backtest(factor_name: str, **kwargs: Any) -> SDKResult:
    """Run a Demo realistic backtest through the default SDK."""

    return get_default_sdk().run_backtest(factor_name, **kwargs)


def get_run_evidence(run_id: str | None = None) -> SDKResult:
    """Read one run's evidence through the default SDK."""

    return get_default_sdk().get_run_evidence(run_id)


def get_factor_catalog(**kwargs: Any) -> SDKResult:
    """Read the factor catalog through the default SDK."""

    return get_default_sdk().get_factor_catalog(**kwargs)


__all__ = [
    "QuantFactorLabSDK",
    "analyze_portfolio_exposure",
    "evaluate_factor",
    "get_default_sdk",
    "get_factor_catalog",
    "get_run_evidence",
    "run_backtest",
    "score_universe",
]
