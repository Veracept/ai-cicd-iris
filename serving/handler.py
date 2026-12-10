"""Handler AWS Lambda wywoływany przez Amazon API Gateway (HTTP API, payload 2.0).

Żądanie:   POST /predict   {"features": [[5.1, 3.5, 1.4, 0.2]]}
Odpowiedź: 200 {"predictions": ["setosa"], "probabilities": [...], "model": {...}}
Błędne dane -> 400 {"error": "..."}; problem z modelem -> 500.

Model (plik JSON) jest wczytywany z S3: s3://$MODEL_BUCKET/$MODEL_KEY.
Pipeline CI/CD nadpisuje ten plik po każdym udanym treningu na gałęzi main.
"""

import base64
import json
import logging
import os
import time

from serving.predictor import predict

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Model trzymamy w pamięci między wywołaniami (ta sama instancja Lambdy),
# ale co CACHE_SECONDS wczytujemy go ponownie, żeby złapać nowy model po deployu.
CACHE_SECONDS = int(os.environ.get("MODEL_CACHE_SECONDS", "300"))
_cache = {"model": None, "loaded_at": 0.0}


def _load_model_from_s3():
    import boto3  # dostępne w środowisku Lambdy; import tutaj ułatwia testy

    obj = boto3.client("s3").get_object(
        Bucket=os.environ["MODEL_BUCKET"], Key=os.environ["MODEL_KEY"]
    )
    return json.loads(obj["Body"].read())


def get_model():
    now = time.monotonic()
    if _cache["model"] is None or now - _cache["loaded_at"] > CACHE_SECONDS:
        _cache["model"] = _load_model_from_s3()
        _cache["loaded_at"] = now
    return _cache["model"]


def _response(status, body):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json; charset=utf-8"},
        "body": json.dumps(body, ensure_ascii=False),
    }


def _parse_body(event):
    body = event.get("body")
    if body is None or body == "":
        raise ValueError(
            'Brak treści żądania. Wyślij JSON: {"features": [[5.1, 3.5, 1.4, 0.2]]}'
        )
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError("Treść żądania nie jest poprawnym JSON-em.") from exc
    if not isinstance(payload, dict) or "features" not in payload:
        raise ValueError("Brak pola 'features' w treści żądania.")
    return payload["features"]


def lambda_handler(event, context):
    try:
        features = _parse_body(event)
    except ValueError as exc:
        return _response(400, {"error": str(exc)})

    try:
        model = get_model()
    except Exception:  # noqa: BLE001 - szczegóły tylko w logach, nie w odpowiedzi
        logger.exception("Nie udało się wczytać modelu z S3")
        return _response(500, {"error": "Model jest chwilowo niedostępny."})

    try:
        labels, probas = predict(model, features)
    except ValueError as exc:
        return _response(400, {"error": str(exc)})

    return _response(
        200,
        {
            "predictions": labels,
            "probabilities": [
                dict(zip(model["classes"], (round(p, 4) for p in row)))
                for row in probas
            ],
            "model": {
                "commit": model.get("commit"),
                "accuracy": model.get("accuracy"),
            },
        },
    )
