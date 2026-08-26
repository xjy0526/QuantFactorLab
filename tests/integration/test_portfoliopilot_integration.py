"""Demo integration tests for the SDK and FastAPI PortfolioPilot boundary."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quantfactorlab.sdk import QuantFactorLabSDK
from service.dependencies import get_sdk
from service.main import app


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def sdk(tmp_path_factory: pytest.TempPathFactory) -> QuantFactorLabSDK:
    """Create an isolated artifact root while reusing public synthetic inputs."""

    artifact_root = tmp_path_factory.mktemp("sdk-artifacts")
    source = PROJECT_ROOT / "artifacts" / "demo-showcase"
    target = artifact_root / "demo-showcase"
    (target / "tables").mkdir(parents=True)
    for name in (
        "manifest.json",
        "data_fingerprint.json",
        "factor_definition.csv",
        "single_factor_summary.csv",
        "selected_factors.csv",
        "model_backtest_comparison.csv",
    ):
        shutil.copy2(source / name, target / name)
    shutil.copy2(source / "tables" / "factor_direction.csv", target / "tables" / "factor_direction.csv")
    real_target = artifact_root / "private-real-run"
    real_target.mkdir()
    real_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    real_manifest.update({"run_id": "private-real-run", "demo_only": False, "is_real_data": True})
    (real_target / "manifest.json").write_text(json.dumps(real_manifest), encoding="utf-8")
    return QuantFactorLabSDK(
        project_root=PROJECT_ROOT,
        artifacts_root=artifact_root,
        allow_real_artifacts=False,
    )


@pytest.fixture(scope="module")
def client(sdk: QuantFactorLabSDK) -> TestClient:
    """Route every API request through the isolated shared SDK instance."""

    app.dependency_overrides[get_sdk] = lambda: sdk
    with TestClient(app) as active:
        yield active
    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def score_payload(client: TestClient) -> dict[str, object]:
    """Create one cached Demo score run used by portfolio tests."""

    response = client.post(
        "/api/v1/universe/score",
        json={
            "run_id": "demo-showcase",
            "factors": ["mom_5"],
            "as_of_date": "2018-05-18",
            "max_results": 5,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_factor_queries_and_explicit_errors(client: TestClient) -> None:
    """Catalog, invalid factor, missing result, and missing run are explicit."""

    response = client.get("/api/v1/factors", params={"run_id": "demo-showcase", "names": "mom_5"})
    assert response.status_code == 200
    assert response.json()["factors"] == ["mom_5"]

    invalid = client.post(
        "/api/v1/factors/evaluate",
        json={"run_id": "demo-showcase", "factor_name": "unknown_factor"},
    )
    assert invalid.status_code == 404
    assert invalid.json()["error"] == "factor_not_found"

    unavailable = client.post(
        "/api/v1/factors/evaluate",
        json={"run_id": "demo-showcase", "factor_name": "neg_turnover_20"},
    )
    assert unavailable.status_code == 422
    assert unavailable.json()["error"] == "missing_evidence"

    missing_run = client.get("/api/v1/runs/not-a-run/evidence")
    assert missing_run.status_code == 404
    assert missing_run.json()["error"] == "run_not_found"

    real_run = client.get("/api/v1/runs/private-real-run/evidence")
    assert real_run.status_code == 409
    assert real_run.json()["error"] == "unsupported_operation"


def test_universe_score_is_demo_traceable_and_contains_no_raw_prices(score_payload: dict[str, object]) -> None:
    """Scoring returns factor values and logical evidence IDs, never OHLCV."""

    assert score_payload["demo_only"] is True
    assert score_payload["is_real_data"] is False
    assert str(score_payload["run_id"]).startswith("sdk-score-universe-")
    results = score_payload["results"]
    assert isinstance(results, dict)
    scores = results["scores"]
    assert isinstance(scores, list) and scores
    assert set(scores[0]) == {"code", "score", "factor_exposures"}
    assert all(str(path).startswith("artifact://") for path in score_payload["evidence_files"])
    serialized = json.dumps(score_payload, ensure_ascii=False)
    assert "/Users/" not in serialized
    assert '"open"' not in serialized and '"close"' not in serialized


def test_portfolio_exposure_uses_supplied_holdings(client: TestClient, score_payload: dict[str, object]) -> None:
    """Portfolio exposure is a weighted deterministic aggregation of SDK scores."""

    scores = score_payload["results"]["scores"]
    response = client.post(
        "/api/v1/portfolio/exposure",
        json={
            "run_id": "demo-showcase",
            "factors": ["mom_5"],
            "as_of_date": "2018-05-18",
            "holdings": [
                {"code": scores[0]["code"], "weight": 60},
                {"code": scores[1]["code"], "weight": 40},
            ],
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["results"]["covered_holding_count"] == 2
    assert payload["results"]["coverage_ratio"] == pytest.approx(1.0)
    assert "mom_5" in payload["results"]["factor_exposures"]
    assert payload["evidence"][0]["source_run_id"] == payload["run_id"]


def test_backtest_request_reuses_engine_and_creates_evidence(client: TestClient) -> None:
    """The API delegates to the existing realistic engine and persists a child run."""

    response = client.post(
        "/api/v1/backtests",
        json={
            "run_id": "demo-showcase",
            "factor_name": "mom_5",
            "start_date": "2018-04-02",
            "end_date": "2018-05-17",
            "commission_bps": 5,
            "slippage_bps": 5,
            "stamp_duty_bps": 10,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert str(payload["run_id"]).startswith("sdk-backtest-")
    assert payload["data_start"] == "2018-04-02"
    assert payload["data_end"] == "2018-05-17"
    assert "top_bottom_net_ir" in payload["results"]["summary_metrics"]
    assert payload["evidence"]

    evidence_response = client.get(f"/api/v1/runs/{payload['run_id']}/evidence")
    assert evidence_response.status_code == 200
    assert evidence_response.json()["results"]["evidence_count"] == len(payload["evidence"])


def test_evidence_validation_accepts_exact_claim_and_rejects_changed_number(client: TestClient) -> None:
    """PortfolioPilot cannot change a number while retaining its evidence reference."""

    evidence_response = client.get("/api/v1/runs/demo-showcase/evidence")
    assert evidence_response.status_code == 200
    evidence = next(item for item in evidence_response.json()["evidence"] if item["metric_name"] == "data.record_count")
    claim = {
        key: evidence[key]
        for key in (
            "metric_name",
            "metric_value",
            "unit",
            "data_start",
            "data_end",
            "universe",
            "benchmark",
            "cost_assumption",
            "source_run_id",
        )
    }
    accepted = client.post(
        "/api/v1/evidence/validate",
        json={"run_id": "demo-showcase", "claims": [claim], "require_audit_passed": False},
    )
    assert accepted.status_code == 200
    assert accepted.json()["valid"] is True

    claim["metric_value"] += 1
    rejected = client.post(
        "/api/v1/evidence/validate",
        json={"run_id": "demo-showcase", "claims": [claim], "require_audit_passed": False},
    )
    assert rejected.status_code == 422
    assert rejected.json()["error"] == "evidence_validation_failed"


def test_openapi_lists_the_stable_v1_contract(client: TestClient) -> None:
    """OpenAPI exposes every documented integration endpoint."""

    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = set(response.json()["paths"])
    assert {
        "/health",
        "/api/v1/factors",
        "/api/v1/factors/evaluate",
        "/api/v1/universe/score",
        "/api/v1/portfolio/exposure",
        "/api/v1/backtests",
        "/api/v1/runs/{run_id}",
        "/api/v1/runs/{run_id}/evidence",
        "/api/v1/evidence/validate",
    }.issubset(paths)
