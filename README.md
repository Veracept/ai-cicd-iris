# CI/CD dla modelu AI (Iris) z GitHub Actions i AWS

Prosty model klasyfikacji kwiatów Iris oraz automatyczny proces CI/CD, który przy każdym
push / pull request do `main` sprawdza kod, uruchamia testy, trenuje model, ocenia jego
jakość i (tylko z gałęzi `main`) wysyła model oraz raport do Amazon S3.

Przewodnik po projekcie (schemat, linki, opis punktów zadania): https://veracept.github.io/ai-cicd-iris/

## Struktura

```text
.
├── .github/workflows/ci.yml   # pipeline CI/CD
├── src/
│   ├── model.py               # dane, walidacja, trening, ocena, predykcja, eksport do JSON
│   └── train.py               # skrypt: trening + raport + bramka jakości
├── serving/                   # kod AWS Lambda: predykcja z model.json (bez scikit-learn)
├── tests/
│   ├── test_model.py          # testy modelu (także niepoprawnych danych)
│   └── test_serving.py        # testy Lambdy: zgodność ze scikit-learn, odpowiedzi 200/400/500
├── requirements.txt           # zależności
└── pyproject.toml             # konfiguracja pytest i ruff
```

## Model

- Dane: zbiór Iris z scikit-learn (150 próbek, 4 cechy, 3 gatunki).
- Podział: 80% trening / 20% test, stały `random_state=42`, z zachowaniem proporcji klas.
- Model: `RandomForestClassifier` (100 drzew).
- Bramka jakości: **accuracy ≥ 0.85** na danych testowych. Gorszy wynik kończy workflow błędem.
- Model jest trenowany w GitHub Actions. Repozytorium nie zawiera gotowego pliku modelu.

## Uruchomienie lokalne (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m src.train --min-accuracy 0.85
```

Wynik: `artifacts/report.json` (raport), `artifacts/model.joblib` (model) i `artifacts/model.json` (model dla Lambdy).

## Pipeline (`.github/workflows/ci.yml`)

| Job | Kiedy | Co robi |
| --- | --- | --- |
| `build` | push i PR do `main` | ruff → pytest → trening → ocena → artefakt `model-and-report` (przechowywany 14 dni) |
| `deploy` | tylko push na `main`, po udanym `build` | logowanie do AWS przez OIDC → `aws s3 cp` modelu i raportu do `s3://<bucket>/models/<commit>/` → nadpisanie `serving/model.json` (model dla API) |

Dopóki w repozytorium nie ma zmiennej `AWS_ROLE_ARN`, job `deploy` jest pomijany.

## Konfiguracja AWS (region `eu-north-1`)

1. Bucket S3: `ai-cicd-iris-961626812375-eu-north-1-an`, publiczny dostęp zablokowany, szyfrowanie SSE-S3.
   - `models/<commit>/` - `model.joblib`, `model.json`, `report.json` z każdego udanego przebiegu na `main`,
   - `serving/model.json` - aktualny model czytany przez Lambdę (nadpisywany przy każdym deployu).
2. Lifecycle: reguła `expire-old-models` usuwa obiekty z prefiksu `models/` po 30 dniach,
   reguła `abort-incomplete-mpu` sprząta nieukończone uploady multipart po 1 dniu.
   `serving/model.json` leży poza `models/`, więc nie wygasa.
   Ręcznie: `aws s3 rm s3://<bucket>/models/<commit>/ --recursive`.
3. IAM → Identity provider (OIDC): `https://token.actions.githubusercontent.com`, audience `sts.amazonaws.com`.
4. Rola IAM `github-actions-ai-cicd-iris`:
   - trust policy: tylko `repo:Veracept@106467557/ai-cicd-iris@1466635340:ref:refs/heads/main`
     (repozytorium używa formatu *immutable subject* z ID właściciela i repo - po usunięciu
     i ponownym założeniu repo o tej samej nazwie nowe repo NIE przejmie roli),
   - uprawnienia (polityka inline `s3-put-models`): tylko `s3:PutObject` na
     `.../models/*` oraz `.../serving/model.json`,
   - maksymalna długość sesji: 1 h.
5. GitHub → Settings → Secrets and variables → Actions → **Variables**:

| Nazwa | Wartość |
| --- | --- |
| `AWS_ROLE_ARN` | `arn:aws:iam::961626812375:role/github-actions-ai-cicd-iris` |
| `AWS_REGION` | `eu-north-1` |
| `S3_BUCKET` | `ai-cicd-iris-961626812375-eu-north-1-an` |

## API predykcji (AWS Lambda + Amazon API Gateway)

Podczas treningu model jest zapisywany także jako `model.json` (drzewa lasu losowego w postaci tablic).
Funkcja Lambda (`serving/`) liczy predykcję w czystym Pythonie, bez numpy i scikit-learn
(paczka ok. 3 kB, wyniki identyczne ze scikit-learn - sprawdza to `tests/test_serving.py`).

| Zasób | Konfiguracja |
| --- | --- |
| Lambda `iris-predict` | Python 3.12, arm64, 256 MB, timeout 10 s, model z `s3://<bucket>/serving/model.json` (cache 5 min) |
| Rola `iris-predict-lambda-role` | `s3:GetObject` tylko na `serving/model.json`, zapis logów tylko do własnej log group |
| Log group `/aws/lambda/iris-predict` | retencja 14 dni |
| HTTP API `iris-predict-api` | trasa `POST /predict`, throttling 10 żądań/s (burst 20) |

Endpoint: `https://dfiksalqvj.execute-api.eu-north-1.amazonaws.com/predict`

```bash
curl -X POST https://dfiksalqvj.execute-api.eu-north-1.amazonaws.com/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [[5.1, 3.5, 1.4, 0.2], [6.9, 3.1, 5.4, 2.1]]}'
# 200 {"predictions": ["setosa", "virginica"], "probabilities": [...], "model": {"commit": "...", "accuracy": 0.9}}

curl -X POST .../predict -H "Content-Type: application/json" -d '{"features": [[5.1, 3.5, 1.4]]}'
# 400 {"error": "Próbka 0 musi mieć 4 cechy, otrzymano 3."}
```

Niepoprawne dane (zły JSON, brak `features`, zła liczba cech, tekst, NaN, wartości ujemne,
ponad 100 próbek) dają **400** z opisem błędu. Problem z wczytaniem modelu daje **500** bez szczegółów.

Aktualizacja kodu Lambdy (gdy zmieni się `serving/`):

```powershell
.\.venv\Scripts\python.exe -c "import zipfile; z=zipfile.ZipFile('lambda.zip','w',zipfile.ZIP_DEFLATED); [z.write(f) for f in ['serving/__init__.py','serving/predictor.py','serving/handler.py']]; z.close()"
aws lambda update-function-code --function-name iris-predict --zip-file fileb://lambda.zip --profile ai-cicd-iris --region eu-north-1
```

## Bezpieczeństwo i koszty

- Brak haseł i kluczy AWS w repozytorium. Logowanie przez OIDC daje krótkotrwałe poświadczenia.
- Rola GitHuba ma minimalne uprawnienia: tylko zapis wskazanych plików w jednym buckecie i tylko z gałęzi `main`.
- Pull requesty nigdy nie publikują do S3 (warunek w workflow + trust policy roli).
- Budżet AWS `ai-cicd-iris-monthly`: 5 USD / miesiąc, e-mail przy 80% kosztów rzeczywistych
  i przy prognozie > 100%.
- Szacunkowe koszty (konto Free Tier): S3 - kilkaset kB danych, ułamki centa; Lambda i HTTP API -
  w ramach darmowych limitów przy ruchu testowym (HTTP API ok. 1 USD za milion żądań po limicie);
  CloudWatch Logs - minimalne dzięki retencji 14 dni. Throttling API ogranicza ryzyko nadużyć.

### Usunięcie zasobów po zakończeniu projektu

```bash
P="--profile ai-cicd-iris --region eu-north-1"
aws apigatewayv2 delete-api --api-id dfiksalqvj $P
aws lambda delete-function --function-name iris-predict $P
aws logs delete-log-group --log-group-name /aws/lambda/iris-predict $P
aws iam delete-role-policy --role-name iris-predict-lambda-role --policy-name read-model-write-logs $P
aws iam delete-role --role-name iris-predict-lambda-role $P
aws iam delete-role-policy --role-name github-actions-ai-cicd-iris --policy-name s3-put-models $P
aws iam delete-role --role-name github-actions-ai-cicd-iris $P
aws iam delete-open-id-connect-provider --open-id-connect-provider-arn arn:aws:iam::961626812375:oidc-provider/token.actions.githubusercontent.com $P
aws s3 rb s3://ai-cicd-iris-961626812375-eu-north-1-an --force $P
aws budgets delete-budget --account-id 961626812375 --budget-name ai-cicd-iris-monthly $P
```
