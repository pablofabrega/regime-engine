"""API contract tests (fast — they avoid the heavy AnalyticsEngine build).

These exercise routing, validation, and the in-memory portfolio store. The
data-heavy endpoints (regime/risk/optimize/backtest) are validated end-to-end by
the smoke run, not here, because they fit the HMM and fetch market data.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_ok() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "data_provider" in body


def test_list_portfolios_includes_presets() -> None:
    r = client.get("/portfolios")
    assert r.status_code == 200
    ids = {p["id"] for p in r.json()}
    assert {"concentrated_tech", "classic_60_40", "growth_diversified", "defensive"} <= ids


def test_preset_weights_normalized() -> None:
    r = client.get("/portfolios")
    for p in r.json():
        total = sum(h["weight"] for h in p["holdings"])
        assert abs(total - 1.0) < 1e-6


def test_create_portfolio_normalizes_and_persists() -> None:
    r = client.post(
        "/portfolios",
        json={"name": "Test", "description": "d", "weights": {"SPY": 3, "TLT": 1}},
    )
    assert r.status_code == 200
    created = r.json()
    weights = {h["ticker"]: h["weight"] for h in created["holdings"]}
    assert abs(weights["SPY"] - 0.75) < 1e-9
    assert abs(weights["TLT"] - 0.25) < 1e-9
    # now retrievable in the list
    listing = client.get("/portfolios").json()
    assert created["id"] in {p["id"] for p in listing}


def test_create_portfolio_requires_weights() -> None:
    r = client.post("/portfolios", json={"name": "x", "description": "", "weights": {}})
    assert r.status_code == 422


def test_unknown_portfolio_404() -> None:
    assert client.get("/portfolios/does_not_exist").status_code == 404
    assert client.get("/portfolios/does_not_exist/risk").status_code == 404


def test_unknown_regime_covariance_404() -> None:
    assert client.get("/covariance/banana").status_code == 404


def test_optimize_validation_error_on_bad_objective() -> None:
    r = client.post(
        "/optimize",
        json={
            "portfolio_id": "classic_60_40",
            "objective": "nonsense",
            "risk_preference": "balanced",
        },
    )
    assert r.status_code == 422


def test_regime_current_rejects_unknown_model() -> None:
    # Literal validation happens before any engine work.
    assert client.get("/regime/current?model=bogus").status_code == 422
