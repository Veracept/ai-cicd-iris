"""Testy kodu Lambdy (folder serving/). Uruchomienie: python -m pytest

  1. Model wyeksportowany do JSON daje DOKŁADNIE te same wyniki co scikit-learn.
  2. Handler zwraca 200 dla poprawnych danych i 400 dla niepoprawnych.
"""

import json

import pytest
from sklearn.datasets import load_iris

from serving import handler
from serving.predictor import predict, predict_proba, validate_features
from src.model import export_model_json, load_data, train_model


@pytest.fixture(scope="module")
def models():
    x_train, _, y_train, _ = load_data()
    sk_model = train_model(x_train, y_train)
    # Przejście przez json.dumps/loads - dokładnie tak, jak model trafia do Lambdy.
    json_model = json.loads(json.dumps(export_model_json(sk_model)))
    json_model["commit"], json_model["accuracy"] = "test", 1.0
    return sk_model, json_model


# ---------- 1. Zgodność ze scikit-learn ----------


def test_json_model_matches_sklearn_on_whole_dataset(models):
    sk_model, json_model = models
    features, _ = load_iris(return_X_y=True)
    rows = features.tolist()
    labels, probas = [], []
    for start in range(0, len(rows), 50):  # limit MAX_SAMPLES na żądanie
        chunk_labels, chunk_probas = predict(json_model, rows[start : start + 50])
        labels += chunk_labels
        probas += chunk_probas
    expected = [json_model["classes"][int(i)] for i in sk_model.predict(features)]
    assert labels == expected
    for ours, theirs in zip(probas, sk_model.predict_proba(features).tolist()):
        assert ours == pytest.approx(theirs, abs=1e-9)


def test_predict_proba_sums_to_one(models):
    _, json_model = models
    (row,) = predict_proba(json_model, [[6.0, 2.9, 4.5, 1.5]])
    assert sum(row) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad_input",
    [
        pytest.param([], id="pusta-lista"),
        pytest.param("tekst", id="nie-lista"),
        pytest.param([1, 2, 3, 4], id="brak-zagniezdzenia"),
        pytest.param([[1, 2, 3]], id="za-malo-cech"),
        pytest.param([[1, 2, 3, 4, 5]], id="za-duzo-cech"),
        pytest.param([["5.1", 2, 3, 4]], id="liczba-jako-tekst"),
        pytest.param([[True, 2, 3, 4]], id="wartosc-logiczna"),
        pytest.param([[None, 2, 3, 4]], id="brak-wartosci"),
        pytest.param([[float("nan"), 2, 3, 4]], id="nan"),
        pytest.param([[-1, 2, 3, 4]], id="wartosc-ujemna"),
        pytest.param([[1, 2, 3, 4]] * 101, id="za-duzo-probek"),
    ],
)
def test_invalid_input_is_rejected(bad_input):
    with pytest.raises(ValueError):
        validate_features(bad_input)


# ---------- 2. Handler Lambdy ----------


@pytest.fixture
def call(models, monkeypatch):
    """Wywołuje handler z modelem z pamięci zamiast z S3."""
    _, json_model = models
    monkeypatch.setattr(handler, "get_model", lambda: json_model)

    def _call(body):
        response = handler.lambda_handler({"body": body}, None)
        return response["statusCode"], json.loads(response["body"])

    return _call


def test_handler_valid_request(call):
    status, body = call(json.dumps({"features": [[5.1, 3.5, 1.4, 0.2]]}))
    assert status == 200
    assert body["predictions"] == ["setosa"]
    assert set(body["probabilities"][0]) == {"setosa", "versicolor", "virginica"}
    assert body["model"]["commit"] == "test"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(None, id="brak-tresci"),
        pytest.param("to nie json", id="zly-json"),
        pytest.param(json.dumps([1, 2]), id="json-nie-obiekt"),
        pytest.param(json.dumps({"x": 1}), id="brak-pola-features"),
        pytest.param(json.dumps({"features": [["a", "b", "c", "d"]]}), id="tekst"),
        pytest.param(json.dumps({"features": [[1, 2, 3]]}), id="za-malo-cech"),
    ],
)
def test_handler_rejects_bad_request(call, body):
    status, response = call(body)
    assert status == 400
    assert "error" in response


def test_handler_returns_500_when_model_unavailable(monkeypatch):
    def broken():
        raise RuntimeError("S3 niedostępne")

    monkeypatch.setattr(handler, "get_model", broken)
    response = handler.lambda_handler(
        {"body": json.dumps({"features": [[5.1, 3.5, 1.4, 0.2]]})}, None
    )
    assert response["statusCode"] == 500
    assert "S3" not in response["body"]  # brak szczegółów wewnętrznych w odpowiedzi
