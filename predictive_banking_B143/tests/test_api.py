import pytest
from fastapi.testclient import TestClient

from serving.app import app

ROW = dict(age=35, job="technician", marital="married", education="secondary",
           default="no", balance=1200.0, housing="yes", loan="no",
           contact="cellular", day=15, month="may", campaign=2, pdays=-1,
           previous=0, poutcome="unknown")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_names_the_loaded_artifact(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert len(body["artifact_id"]) == 12
    assert body["features"] > 0
    assert body["feature_set"] in ("full", "no_calendar")


def test_health_reports_the_training_window(client):
    window = client.get("/health").json()["training_window"]
    assert {"start", "end", "rows", "base_rate"} <= set(window)


def test_predict_serves_a_known_row_through_the_model(client):
    body = client.post("/predict", json={"customers": [ROW]}).json()
    prediction = body["predictions"][0]
    assert prediction["path"] == "model"
    assert 0.0 <= prediction["probability"] <= 1.0
    assert prediction["decision"] in ("contact", "skip")


def test_predict_names_the_fallback_path_in_the_response(client):
    row = {**ROW, "job": "astronaut"}
    prediction = client.post("/predict", json={"customers": [row]}).json()["predictions"][0]
    assert prediction["path"] == "fallback"
    assert prediction["unknown_fields"] == ["job"]


def test_predict_handles_a_batch(client):
    body = client.post("/predict", json={"customers": [ROW] * 5}).json()
    assert len(body["predictions"]) == 5


def test_response_identifies_the_artifact_that_produced_it(client):
    body = client.post("/predict", json={"customers": [ROW]}).json()
    assert body["artifact_id"] == client.get("/health").json()["artifact_id"]


def test_an_impossible_age_is_rejected(client):
    assert client.post("/predict", json={"customers": [{**ROW, "age": 9}]}).status_code == 422


def test_a_missing_field_is_rejected(client):
    row = {k: v for k, v in ROW.items() if k != "balance"}
    assert client.post("/predict", json={"customers": [row]}).status_code == 422


def test_an_empty_batch_is_rejected(client):
    assert client.post("/predict", json={"customers": []}).status_code == 422


def test_an_oversized_batch_is_rejected(client):
    assert client.post("/predict", json={"customers": [ROW] * 1001}).status_code == 422


def test_a_nonsense_categorical_value_is_rejected_by_schema(client):
    assert client.post("/predict", json={"customers": [{**ROW, "housing": "perhaps"}]}).status_code == 422


def test_metrics_expose_the_drift_counters(client):
    client.post("/predict", json={"customers": [ROW, {**ROW, "job": "astronaut"}]})
    text = client.get("/metrics").text
    for metric in ("predictions_total", "unknown_category_total",
                   "predicted_probability", "artifact_loaded"):
        assert metric in text


def test_metrics_separate_the_two_serving_paths(client):
    client.post("/predict", json={"customers": [ROW, {**ROW, "job": "astronaut"}]})
    text = client.get("/metrics").text
    assert 'path="model"' in text and 'path="fallback"' in text
