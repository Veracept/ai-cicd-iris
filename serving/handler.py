"""Handler AWS Lambda wywoływany przez Amazon API Gateway (HTTP API, payload 2.0).

Żądanie:   POST /predict   {"features": [[5.1, 3.5, 1.4, 0.2]]}
Odpowiedź: 200 {"predictions": ["setosa"], "probabilities": [...], "model": {...}}
Błędne dane -> 400 {"error": "..."}; problem z modelem -> 500.

Model (plik JSON) jest wczytywany z S3: s3://$MODEL_BUCKET/$MODEL_KEY.
Pipeline CI/CD nadpisuje ten plik po każdym udanym treningu na gałęzi main.
"""

import base64  # dekodowanie treści, jeśli API Gateway przyśle ją zakodowaną
import json  # odczyt żądania i zapis odpowiedzi w formacie JSON
import logging  # zapis logów do CloudWatch (widoczne w konsoli AWS)
import os  # odczyt zmiennych środowiskowych Lambdy (nazwa bucketa i pliku)
import time  # pomiar czasu do odświeżania modelu w pamięci

from serving.predictor import predict  # nasza funkcja predykcji

logger = logging.getLogger()  # logger dostarczony przez środowisko Lambdy
logger.setLevel(logging.INFO)  # zapisuj komunikaty od poziomu INFO w górę

# Model trzymamy w pamięci między wywołaniami (ta sama instancja Lambdy),
# ale co CACHE_SECONDS wczytujemy go ponownie, żeby złapać nowy model po deployu.
CACHE_SECONDS = int(os.environ.get("MODEL_CACHE_SECONDS", "300"))  # 300 s = 5 min
_cache = {"model": None, "loaded_at": 0.0}  # pamięć: model i chwila jego wczytania


def _load_model_from_s3():
    import boto3  # dostępne w środowisku Lambdy; import tutaj ułatwia testy

    # get_object = pobierz plik z S3; nazwy bucketa i pliku są w ustawieniach Lambdy
    obj = boto3.client("s3").get_object(
        Bucket=os.environ["MODEL_BUCKET"], Key=os.environ["MODEL_KEY"]
    )
    return json.loads(obj["Body"].read())  # odczyt treści pliku i zamiana na słownik


def get_model():
    now = time.monotonic()  # bieżący czas (zegar, który tylko rośnie)
    # nie ma modelu w pamięci ALBO minęło więcej niż 5 minut -> wczytaj z S3
    if _cache["model"] is None or now - _cache["loaded_at"] > CACHE_SECONDS:
        _cache["model"] = _load_model_from_s3()
        _cache["loaded_at"] = now  # zapamiętaj, kiedy wczytano
    return _cache["model"]  # zwróć model z pamięci


def _response(status, body):
    """Buduje odpowiedź HTTP w formacie, którego oczekuje API Gateway."""
    return {
        "statusCode": status,  # kod HTTP: 200 OK, 400 zły request, 500 błąd serwera
        "headers": {"Content-Type": "application/json; charset=utf-8"},  # to JSON
        "body": json.dumps(body, ensure_ascii=False),  # treść (polskie znaki bez zmian)
    }


def _parse_body(event):
    """Wyciąga listę próbek z treści żądania albo zgłasza ValueError."""
    body = event.get("body")  # treść żądania wysłana przez klienta (tekst)
    if body is None or body == "":  # klient nic nie wysłał
        raise ValueError(
            'Brak treści żądania. Wyślij JSON: {"features": [[5.1, 3.5, 1.4, 0.2]]}'
        )
    if event.get("isBase64Encoded"):  # API Gateway czasem koduje treść w base64
        body = base64.b64decode(body).decode("utf-8")  # odkodowanie do zwykłego tekstu
    try:
        payload = json.loads(body)  # tekst -> struktura Pythona
    except json.JSONDecodeError as exc:  # to nie jest poprawny JSON
        raise ValueError("Treść żądania nie jest poprawnym JSON-em.") from exc
    # musi to być obiekt {...} z polem "features"
    if not isinstance(payload, dict) or "features" not in payload:
        raise ValueError("Brak pola 'features' w treści żądania.")
    return payload["features"]  # lista próbek do sprawdzenia i predykcji


def lambda_handler(event, context):
    """Punkt wejścia: AWS wywołuje tę funkcję przy każdym żądaniu do API."""
    try:
        features = _parse_body(event)  # 1) odczyt danych z żądania
    except ValueError as exc:
        return _response(400, {"error": str(exc)})  # zła treść -> 400

    try:
        model = get_model()  # 2) model z pamięci albo z S3
    except Exception:  # noqa: BLE001 - szczegóły tylko w logach, nie w odpowiedzi
        logger.exception("Nie udało się wczytać modelu z S3")  # pełny błąd do logów
        return _response(500, {"error": "Model jest chwilowo niedostępny."})

    try:
        labels, probas = predict(model, features)  # 3) walidacja + predykcja
    except ValueError as exc:
        return _response(400, {"error": str(exc)})  # złe dane -> 400 z opisem

    return _response(  # 4) wszystko OK -> 200 z wynikiem
        200,
        {
            "predictions": labels,  # nazwy gatunków, np. ["setosa"]
            "probabilities": [  # szanse każdego gatunku dla każdej próbki
                dict(zip(model["classes"], (round(p, 4) for p in row)))
                for row in probas
            ],
            "model": {  # skąd pochodzi model (który commit i jaki wynik)
                "commit": model.get("commit"),
                "accuracy": model.get("accuracy"),
            },
        },
    )
