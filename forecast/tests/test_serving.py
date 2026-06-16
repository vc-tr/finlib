"""Tests for the FastAPI prediction service (in-process, no network)."""

import pytest

pytest.importorskip("fastapi")  # skip if serving extras aren't installed

from fastapi.testclient import TestClient  # noqa: E402

from src.serving import model_store  # noqa: E402
from src.serving.app import app  # noqa: E402


def _prices(n=160):
    return model_store.synthetic_prices(n).to_numpy().tolist()


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True


def test_model_metadata():
    with TestClient(app) as client:
        r = client.get("/model")
        assert r.status_code == 200
        body = r.json()
        assert body["model"] == "ml_logistic"
        assert len(body["features"]) == 10
        assert body["n_train"] > 0


def test_predict_returns_valid_signal():
    with TestClient(app) as client:
        r = client.post("/predict", json={"prices": _prices()})
        assert r.status_code == 200
        body = r.json()
        assert body["signal"] in (-1, 0, 1)
        assert 0.0 <= body["prob_up"] <= 1.0
        assert body["model"] == "ml_logistic"


def test_predict_rejects_too_few_prices():
    with TestClient(app) as client:
        r = client.post("/predict", json={"prices": [100.0, 101.0, 102.0]})
        assert r.status_code == 422  # pydantic min_length violation


def test_model_store_roundtrip(tmp_path):
    served = model_store.train(model_store.synthetic_prices(400), "ml_gradient_boost")
    path = tmp_path / "model.joblib"
    model_store.save(served, path)

    loaded = model_store.load(path)
    assert loaded.model_name == "ml_gradient_boost"

    out = model_store.predict_from_prices(loaded, model_store.synthetic_prices(160))
    assert out["signal"] in (-1, 0, 1)
    assert 0.0 <= out["prob_up"] <= 1.0
