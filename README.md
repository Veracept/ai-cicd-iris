# CI/CD dla modelu AI (Iris) z GitHub Actions i AWS

Prosty model klasyfikacji kwiatów Iris oraz automatyczny proces CI/CD, który przy każdym
push / pull request do `main` sprawdza kod, uruchamia testy, trenuje model, ocenia jego
jakość i (tylko z gałęzi `main`) wysyła model oraz raport do Amazon S3.

## Struktura

```text
.
├── .github/workflows/ci.yml   # pipeline CI/CD
├── src/
│   ├── model.py               # dane, walidacja, trening, ocena, predykcja
│   └── train.py               # skrypt: trening + raport + bramka jakości
├── tests/test_model.py        # testy jednostkowe (także niepoprawnych danych)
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

Wynik: `artifacts/report.json` (raport) i `artifacts/model.joblib` (model).

## Pipeline (`.github/workflows/ci.yml`)

| Job | Kiedy | Co robi |
| --- | --- | --- |
| `build` | push i PR do `main` | ruff → pytest → trening → ocena → artefakt `model-and-report` (przechowywany 14 dni) |
| `deploy` | tylko push na `main`, po udanym `build` | logowanie do AWS przez OIDC → `aws s3 cp` modelu i raportu do `s3://<bucket>/models/<commit>/` |

Dopóki w repozytorium nie ma zmiennej `AWS_ROLE_ARN`, job `deploy` jest pomijany.

## Konfiguracja AWS

1. Bucket S3: `ai-cicd-iris-961626812375-eu-north-1-an` (region `eu-north-1`), publiczny dostęp zablokowany.
2. Lifecycle: reguła `expire-old-models` usuwa obiekty z prefiksu `models/` po 30 dniach,
   reguła `abort-incomplete-mpu` sprząta nieukończone uploady multipart po 1 dniu.
   Ręcznie: `aws s3 rm s3://<bucket>/models/<commit>/ --recursive`.
3. IAM → Identity provider (OIDC): `https://token.actions.githubusercontent.com`, audience `sts.amazonaws.com`.
4. Rola IAM `github-actions-ai-cicd-iris`:
   - trust policy: tylko `repo:Veracept@106467557/ai-cicd-iris@1466635340:ref:refs/heads/main`
     (repozytorium używa formatu *immutable subject* z ID właściciela i repo - po usunięciu
     i ponownym założeniu repo o tej samej nazwie nowe repo NIE przejmie roli),
   - uprawnienia (polityka inline `s3-put-models`): tylko `s3:PutObject` na
     `arn:aws:s3:::ai-cicd-iris-961626812375-eu-north-1-an/models/*`,
   - maksymalna długość sesji: 1 h.
5. GitHub → Settings → Secrets and variables → Actions → **Variables**:

| Nazwa | Wartość |
| --- | --- |
| `AWS_ROLE_ARN` | `arn:aws:iam::961626812375:role/github-actions-ai-cicd-iris` |
| `AWS_REGION` | `eu-north-1` |
| `S3_BUCKET` | `ai-cicd-iris-961626812375-eu-north-1-an` |

## Bezpieczeństwo i koszty

- Brak haseł i kluczy AWS w repozytorium. Logowanie przez OIDC daje krótkotrwałe poświadczenia.
- Rola ma minimalne uprawnienia: zapis do jednego bucketa i tylko z gałęzi `main`.
- Pull requesty nigdy nie publikują do S3.
- Ustawiony alert budżetowy w AWS Budgets. Po zakończeniu projektu usuwamy bucket, rolę i dostawcę OIDC.
