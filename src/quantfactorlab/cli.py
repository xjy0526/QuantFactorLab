"""End-to-end command-line workflow."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from quantfactorlab.backtest.grouped import run_single_factor_group_backtest
from quantfactorlab.config import make_config, parse_args
from quantfactorlab.data.fingerprint import build_data_fingerprint, write_data_fingerprint
from quantfactorlab.data.filters import build_sample_filter
from quantfactorlab.data.loader import (
    attach_file_roles,
    discover_data_files,
    ensure_research_data_coverage,
    get_included_data_files,
    inspect_data_dictionary,
    load_raw_market_data,
    load_supplemental_data,
    merge_supplemental_data,
    validate_actual_data_range,
)
from quantfactorlab.data.mapping import infer_field_map, validate_field_map
from quantfactorlab.data.preprocess import preprocess_daily_data
from quantfactorlab.data.quality import build_data_quality_report, write_data_quality_report
from quantfactorlab.data.schema import field_contract_frame, validate_market_contract
from quantfactorlab.evaluation.labels import make_realized_returns
from quantfactorlab.evaluation.experiment import (
    data_mode_from_config,
    finalize_experiment_artifacts,
    initialize_experiment_artifacts,
)
from quantfactorlab.evaluation.model_comparison import compare_models_on_test
from quantfactorlab.evaluation.reporting import build_report_docx, final_checklist, generate_report_material
from quantfactorlab.evaluation.single_factor import (
    apply_factor_directions,
    determine_factor_directions,
    evaluate_single_factor_batch,
    save_selected_factors,
    select_best_single_factor,
)
from quantfactorlab.evaluation.research_reporting import write_real_data_run_guide
from quantfactorlab.factors.price_volume import compute_price_volume_factors
from quantfactorlab.factors.preprocess import preprocess_factors
from quantfactorlab.factors.registry import get_factor_registry, get_factor_specs
from quantfactorlab.models.nonlinear import train_multifactor_models
from quantfactorlab.models.model_card import build_model_card
from quantfactorlab.models.evaluation import evaluate_models_on_common_universe
from quantfactorlab.models.walk_forward import (
    run_walk_forward_models,
    write_walk_forward_methodology,
    generate_walk_forward_folds,
)
from quantfactorlab.utils.io import ensure_output_dirs
from quantfactorlab.utils.logging import setup_logging
from quantfactorlab.utils.profiling import PipelineProfiler


def main() -> None:
    """Run the full quantitative research pipeline.

    Inputs:
        Command-line arguments and local files under config.data_root.

    Outputs:
        Artifacts under output/:
        - tables/data_dictionary.csv
        - tables/field_mapping.csv
        - tables/preprocessed_sample.parquet
        - logs/*.log

    High-level flow:
        1. Create config, logger, and output directories.
        2. Discover files and inspect the real local data dictionary.
        3. Infer fields and preprocess daily data.
        4. Build investable sample filters.
        5. Compute raw factors, lag them by one trading day, and preprocess.
        6. Align labels and split train/validation/test by time.
        7. Run single-factor 20-group evaluation.
        8. Train Ridge and nonlinear models.
        9. Compare best single factor, equal-weight score, Ridge, and nonlinear
           model on test-set 20-group backtests.
        10. Save CSV tables and figures to output/.
    """

    args = parse_args()
    config = make_config(args)
    ensure_output_dirs(config)
    logger = setup_logging(config)
    run_dir = initialize_experiment_artifacts(config)
    profiler = PipelineProfiler(
        logger,
        str(config.run_id or run_dir.name),
        run_dir / "performance_profile.csv",
    )
    write_real_data_run_guide(config.project_root)
    data_mode = data_mode_from_config(config)
    source_description = (
        "Fully synthetic Demo data for engineering validation only."
        if data_mode == "synthetic_demo"
        else "User-supplied local daily research data; raw files are not distributed with the repository."
    )
    data_fingerprint = None

    logger.info("DATA_DIR: %s", config.data_root)
    logger.info("OUTPUT_DIR: %s", config.output_dir)
    logger.info("本文主研究使用本地日频行情数据；Tushare 仅作为可选补数工具，默认未启用。")
    catalog_path = get_factor_registry().write_catalog(config.project_root / "docs" / "FACTOR_CATALOG.md")
    logger.info("Factor catalog saved to %s", catalog_path)

    with profiler.stage("data_discovery") as profile:
        discovered_files = discover_data_files(config)
        profile.rows = len(discovered_files)
        profile.columns = len(discovered_files.columns)
    if discovered_files.empty:
        finalize_experiment_artifacts(
            config,
            data_fingerprint=None,
            source_description=source_description,
            completed=False,
        )
        raise FileNotFoundError(f"没有在 DATA_DIR 中找到支持的数据文件: {config.data_root}")

    discovered_path = config.tables_dir / "discovered_files.csv"
    files_for_csv = discovered_files.copy()
    files_for_csv["path"] = files_for_csv["path"].astype(str)
    files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")
    logger.info("Discovered %s files. File list saved to %s", len(discovered_files), discovered_path)

    files = get_included_data_files(discovered_files)
    if files.empty:
        raise FileNotFoundError(
            f"没有在 DATA_DIR 中找到未被排除的支持数据文件: {config.data_root}. "
            "如需显式使用分钟数据，请传入 --include-intraday。"
        )

    with profiler.stage("data_dictionary") as profile:
        data_dictionary = inspect_data_dictionary(
            files=files,
            config=config,
            sample_size=args.max_inspect_files,
        )
        profile.rows = len(data_dictionary)
        profile.columns = len(data_dictionary.columns)
    files = attach_file_roles(files, data_dictionary)
    excluded_files = discovered_files.loc[
        discovered_files.get("excluded_reason", pd.Series("", index=discovered_files.index))
        .fillna("")
        .astype(str)
        .ne("")
    ].copy()
    files_for_csv = pd.concat([files, excluded_files], ignore_index=True, sort=False)
    files_for_csv["path"] = files_for_csv["path"].astype(str)
    files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")

    refreshed_files = ensure_research_data_coverage(files, config, data_dictionary=data_dictionary)
    if not refreshed_files.equals(files):
        discovered_files = refreshed_files
        files = get_included_data_files(discovered_files)
        files_for_csv = discovered_files.copy()
        files_for_csv["path"] = files_for_csv["path"].astype(str)
        files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")
        logger.info("Discovered file list refreshed after optional Tushare step: %s files.", len(files))
        with profiler.stage("data_dictionary_refresh") as profile:
            data_dictionary = inspect_data_dictionary(
                files=files,
                config=config,
                sample_size=args.max_inspect_files,
            )
            profile.rows = len(data_dictionary)
            profile.columns = len(data_dictionary.columns)
        files = attach_file_roles(files, data_dictionary)
        excluded_files = discovered_files.loc[
            discovered_files.get("excluded_reason", pd.Series("", index=discovered_files.index))
            .fillna("")
            .astype(str)
            .ne("")
        ].copy()
        files_for_csv = pd.concat([files, excluded_files], ignore_index=True, sort=False)
        files_for_csv["path"] = files_for_csv["path"].astype(str)
        files_for_csv.to_csv(discovered_path, index=False, encoding="utf-8-sig")

    field_map = infer_field_map(data_dictionary)
    validate_field_map(field_map)

    field_mapping = pd.DataFrame(
        [
            {"standard_field": key, "source_column": value}
            for key, value in asdict(field_map).items()
            if value is not None
        ]
    ).drop_duplicates()
    contract = field_contract_frame().rename(columns={"name": "standard_field"})
    field_mapping = contract.merge(field_mapping, on="standard_field", how="left")
    mapping_path = config.tables_dir / "field_mapping.csv"
    field_mapping.to_csv(mapping_path, index=False, encoding="utf-8-sig")
    contract.to_csv(config.tables_dir / "data_contract.csv", index=False, encoding="utf-8-sig")
    logger.info("Field mapping saved to %s", mapping_path)

    max_load_files = args.max_load_files
    if max_load_files == 0:
        logger.info("Skip normalized market-data sample because --max-load-files=0.")
        with profiler.stage("report_generation"):
            generate_report_material(config)
            build_report_docx(config)
            final_checklist(config)
        with profiler.stage("artifact_finalization"):
            finalize_experiment_artifacts(
                config,
                data_fingerprint=None,
                source_description=source_description,
                completed=False,
            )
        return

    if max_load_files is not None and max_load_files > 0:
        files_to_load = files.head(max_load_files).copy()
    else:
        files_to_load = files.copy()

    with profiler.stage("data_loading") as profile:
        raw_market = load_raw_market_data(files_to_load, config)
        supplemental_data = load_supplemental_data(files_to_load, data_dictionary, config)
        raw_market = merge_supplemental_data(raw_market, supplemental_data, config)
        profile.rows, profile.columns = raw_market.shape
    source_name = data_mode
    quality_run_id = config.run_id or pd.Timestamp.now().strftime("%Y%m%dT%H%M%S")
    preliminary_quality = build_data_quality_report(
        raw_market,
        file_count=len(files_to_load),
        source=source_name,
        run_id=quality_run_id,
    )
    write_data_quality_report(preliminary_quality, config.project_root / "artifacts")
    validate_market_contract(raw_market)
    with profiler.stage("data_preprocessing") as profile:
        preprocessed_market = preprocess_daily_data(raw_market, field_map, config)
        profile.rows, profile.columns = preprocessed_market.shape
    validate_actual_data_range(preprocessed_market, config)
    quality_report = build_data_quality_report(
        preprocessed_market,
        file_count=len(files_to_load),
        source=source_name,
        run_id=quality_run_id,
    )
    quality_paths = write_data_quality_report(quality_report, config.project_root / "artifacts")
    logger.info("Data quality report saved: %s", quality_paths)
    data_fingerprint = build_data_fingerprint(
        preprocessed_market,
        files_to_load,
        data_mode=data_mode,
        include_intraday=config.include_intraday,
    )
    fingerprint_path = write_data_fingerprint(data_fingerprint, run_dir / "data_fingerprint.json")
    logger.info("Privacy-safe data fingerprint saved to %s", fingerprint_path)
    with profiler.stage("factor_calculation") as profile:
        factors_raw, factor_cols = compute_price_volume_factors(
            daily=preprocessed_market,
            specs=get_factor_specs(),
            config=config,
        )
        factors_processed, processed_factor_cols = preprocess_factors(
            raw_factor_df=factors_raw,
            factor_cols=factor_cols,
            config=config,
        )
        profile.rows, profile.columns = factors_processed.shape
    sample_filter = build_sample_filter(preprocessed_market, config)
    realized_returns = make_realized_returns(preprocessed_market, config)

    if config.run_example_backtest:
        logger.info(
            "Example backtest is diagnostic only and is not used for model training, factor selection, or final test comparison."
        )
        factor_dates = pd.to_datetime(factors_processed["date"], errors="coerce")
        valid_mask = factor_dates.between(pd.Timestamp(config.valid_start), pd.Timestamp(config.valid_end))
        diagnostic_df = factors_processed.loc[valid_mask].copy()
        backtest_candidates = []
        for factor in processed_factor_cols:
            valid_count = int(
                (
                    diagnostic_df["is_tradable"].astype(bool)
                    & diagnostic_df[factor].notna()
                    & diagnostic_df["label_ret_fwd1"].notna()
                ).sum()
            )
            backtest_candidates.append((factor, valid_count))

        example_factor, example_count = max(backtest_candidates, key=lambda x: x[1])
        if example_count >= config.n_groups:
            try:
                diagnostic_factor = f"diagnostic_valid_{example_factor}"
                diagnostic_df = diagnostic_df.rename(columns={example_factor: diagnostic_factor})
                example_result = run_single_factor_group_backtest(
                    processed_df=diagnostic_df,
                    factor_col=diagnostic_factor,
                    config=config,
                    label_col="label_ret_fwd1",
                    benchmark="equal_weight",
                    group_num=config.n_groups,
                    save_outputs=True,
                )
                logger.info(
                    "Validation-only diagnostic example backtest finished for %s: IR=%.4f, RankIC=%.4f",
                    example_factor,
                    example_result.metrics.get("information_ratio", np.nan),
                    example_result.metrics.get("rank_ic_mean", np.nan),
                )
            except ValueError as exc:
                logger.warning("Validation-only diagnostic example backtest skipped: %s", exc)
        else:
            logger.warning(
                "Validation-only diagnostic example backtest skipped because no factor has enough valid samples; best=%s count=%s",
                example_factor,
                example_count,
            )
    else:
        logger.info(
            "Example backtest skipped by default. Use --run-example-backtest for validation-period diagnostic plots only."
        )

    with profiler.stage("single_factor_evaluation") as profile:
        single_factor_summary, single_factor_results, selected_factors = evaluate_single_factor_batch(
            processed_df=factors_processed,
            factor_cols=processed_factor_cols,
            config=config,
            train_start=config.train_start,
            train_end=config.train_end,
            valid_start=config.valid_start,
            valid_end=config.valid_end,
            label_col="label_ret_fwd1",
            group_num=config.n_groups,
            save_individual_outputs=False,
        )
        profile.rows = len(single_factor_summary)
        profile.columns = len(single_factor_summary.columns)
    factor_direction = determine_factor_directions(
        single_factor_summary,
        method="top_bottom_ir",
        config=config,
    )
    factors_oriented, oriented_factor_cols = apply_factor_directions(
        processed_df=factors_processed,
        factor_cols=processed_factor_cols,
        factor_direction=factor_direction,
    )
    oriented_mapping = {
        original_factor: oriented_factor
        for original_factor, oriented_factor in zip(dict.fromkeys(processed_factor_cols), oriented_factor_cols)
    }
    oriented_path = config.tables_dir / "factors_processed.parquet"
    factors_oriented.to_parquet(oriented_path, index=False)
    logger.info("Processed factors with oriented columns saved to %s.", oriented_path)
    selected_original_factors = list(selected_factors)
    selected_factors = [oriented_mapping[factor] for factor in selected_original_factors if factor in oriented_mapping]
    save_selected_factors(
        selected_original_factors=selected_original_factors,
        oriented_mapping=oriented_mapping,
        factor_direction=factor_direction,
        config=config,
    )
    logger.info(
        "Batch single-factor evaluation finished: summary_rows=%s, successful_backtests=%s, selected_oriented_factors=%s",
        len(single_factor_summary),
        len(single_factor_results),
        selected_factors,
    )

    model_scores = None
    if selected_factors:
        try:
            with profiler.stage("model_training") as profile:
                model_scores, model_prediction_metrics, model_results = train_multifactor_models(
                    processed_df=factors_oriented,
                    selected_factors=selected_factors,
                    config=config,
                    label_col="label_ret_fwd1",
                    target_mode=config.model_target_mode,
                    single_factor_summary=single_factor_summary,
                )
                profile.rows, profile.columns = model_scores.shape
                nonlinear_result = model_results.get("nonlinear")
                nonlinear_estimator = getattr(nonlinear_result, "estimator", nonlinear_result)
                nonlinear_backend = getattr(nonlinear_estimator, "backend", "unknown")
                profile.fallback_status = str(nonlinear_backend)
            logger.info(
                "Multi-factor model training finished: score_shape=%s, metrics_rows=%s, models=%s",
                model_scores.shape,
                len(model_prediction_metrics),
                list(model_results.keys()),
            )
            try:
                with profiler.stage("model_backtest_evaluation") as profile:
                    best_single_factor_original = select_best_single_factor(
                        single_factor_summary,
                        criterion="abs_top_bottom_ir",
                    )
                    best_single_factor = oriented_mapping.get(
                        best_single_factor_original,
                        f"oriented_{best_single_factor_original}",
                    )
                    comparison_df, _ = compare_models_on_test(
                        model_scores=model_scores,
                        score_cols=["equal_weight_score", "linear_score", "nonlinear_score"],
                        config=config,
                        factors_processed=factors_oriented,
                        best_factor_col=best_single_factor,
                        label_col="label_ret_fwd1",
                        test_start=config.test_start,
                        test_end=config.test_end,
                    )
                    model_card_comparison = comparison_df
                    if config.backtest_mode == "realistic":
                        logger.info(
                            "Realistic mode enabled: legacy comparison remains unchanged; additional auditable test artifacts will be generated."
                        )
                        realistic_comparison = evaluate_models_on_common_universe(
                            model_scores=model_scores,
                            factors_oriented=factors_oriented,
                            best_factor=best_single_factor,
                            config=config,
                            logger=logger,
                        )
                        if not realistic_comparison.empty:
                            model_card_comparison = realistic_comparison
                    profile.rows = len(model_card_comparison)
                    profile.columns = len(model_card_comparison.columns)
                if config.model_split_mode == "walk_forward":
                    logger.info(
                        "Walk-forward mode enabled as a separate analysis; fixed-split outputs remain unchanged."
                    )
                    run_walk_forward_models(
                        factors_oriented,
                        selected_factors,
                        config=config,
                        label_col="label_ret_fwd1",
                        target_mode=config.model_target_mode,
                    )
                    write_walk_forward_methodology(
                        config.project_root / "docs" / "WALK_FORWARD_METHODOLOGY.md",
                        generate_walk_forward_folds(config),
                    )
                build_model_card(
                    config,
                    selected_factors,
                    model_results,
                    model_prediction_metrics,
                    backtest_comparison=model_card_comparison,
                    uses_real_data=config.data_root.name.lower() != "demo",
                )
            except ValueError as exc:
                logger.warning("Model test-set backtest comparison skipped: %s", exc)
        except ValueError as exc:
            logger.warning("Multi-factor model training skipped: %s", exc)
    else:
        logger.warning("Multi-factor model training skipped because selected_factors is empty.")

    preprocessed_path = config.tables_dir / "preprocessed_sample.parquet"
    preprocessed_market.to_parquet(preprocessed_path, index=False)

    csv_sample_path = config.tables_dir / "preprocessed_sample_head.csv"
    preprocessed_market.head(10_000).to_csv(csv_sample_path, index=False, encoding="utf-8-sig")

    label_check = pd.DataFrame(
        {
            "is_tradable": sample_filter,
            "label_ret_fwd1": realized_returns,
        }
    )
    label_check_path = config.tables_dir / "label_alignment_check.csv"
    label_check.head(10_000).to_csv(label_check_path, encoding="utf-8-sig")

    logger.info(
        "Preprocessed sample saved to %s; csv head saved to %s; label check saved to %s; loaded shape=%s, preprocessed shape=%s, raw factor shape=%s, processed factor shape=%s, factor_count=%s",
        preprocessed_path,
        csv_sample_path,
        label_check_path,
        raw_market.shape,
        preprocessed_market.shape,
        factors_raw.shape,
        factors_processed.shape,
        len(processed_factor_cols),
    )
    with profiler.stage("report_generation"):
        generate_report_material(config)
        build_report_docx(config)
        final_checklist(config)
    with profiler.stage("artifact_finalization"):
        finalize_experiment_artifacts(
            config,
            data_fingerprint=data_fingerprint,
            source_description=source_description,
            completed=model_scores is not None,
        )


if __name__ == "__main__":
    main()
