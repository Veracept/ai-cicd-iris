"""Skrypt uruchamiany w GitHub Actions: trenuje model, ocenia go i zapisuje wyniki.

Użycie (z głównego folderu repozytorium):
    python -m src.train --min-accuracy 0.85

Co robi:
  1. Trenuje model na danych Iris.
  2. Liczy accuracy na danych testowych.
  3. Zawsze zapisuje raport `artifacts/report.json` (także gdy model jest za słaby,
     żeby było widać, DLACZEGO workflow się nie udał).
  4. Zapisuje model `artifacts/model.joblib` (oraz jego wersję JSON `model.json`
     dla AWS Lambda) tylko wtedy, gdy accuracy >= progu.
  5. Gdy accuracy < progu, kończy się kodem błędu 1 -> workflow zostaje
     oznaczony na czerwono i kolejne kroki (np. wysyłka do S3) się nie wykonują.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn

from src.model import (
    RANDOM_STATE,
    TEST_SIZE,
    evaluate_model,
    export_model_json,
    load_data,
    train_model,
)

# Folder na wyniki - ten sam folder GitHub Actions zapisuje jako artefakt.
ARTIFACTS_DIR = Path("artifacts")


def parse_args():
    """Czyta parametry z linii poleceń."""
    parser = argparse.ArgumentParser(description="Trening i ocena modelu Iris.")
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.85,
        help="Minimalna wymagana accuracy (domyślnie 0.85).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Liczba drzew w lesie losowym (domyślnie 100).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Maksymalna głębokość drzew (domyślnie bez limitu).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1-2. Trening i ocena.
    x_train, x_test, y_train, y_test = load_data()
    model = train_model(
        x_train, y_train, n_estimators=args.n_estimators, max_depth=args.max_depth
    )
    accuracy = evaluate_model(model, x_test, y_test)
    passed = accuracy >= args.min_accuracy

    # 3. Raport z wynikami. GITHUB_SHA / GITHUB_RUN_ID ustawia GitHub Actions;
    #    przy uruchomieniu lokalnym wpisujemy "local".
    report = {
        "dataset": "iris",
        "model": "RandomForestClassifier",
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "accuracy": round(accuracy, 4),
        "min_accuracy": args.min_accuracy,
        "passed": passed,
        "sklearn_version": sklearn.__version__,
        "commit": os.getenv("GITHUB_SHA", "local"),
        "run_id": os.getenv("GITHUB_RUN_ID", "local"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    report_path = ARTIFACTS_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    # 5. Bramka jakości - za słaby model zatrzymuje cały proces CI/CD.
    if not passed:
        print(
            f"BŁĄD: accuracy {accuracy:.4f} jest poniżej progu {args.min_accuracy}.",
            file=sys.stderr,
        )
        sys.exit(1)

    # 4. Model zapisujemy dopiero po przejściu bramki jakości.
    joblib.dump(model, ARTIFACTS_DIR / "model.joblib")
    # Ten sam model w formacie JSON - dla funkcji AWS Lambda (bez scikit-learn).
    exported = export_model_json(model)
    exported["accuracy"] = report["accuracy"]
    exported["commit"] = report["commit"]
    (ARTIFACTS_DIR / "model.json").write_text(json.dumps(exported), encoding="utf-8")
    print(f"OK: accuracy {accuracy:.4f} >= {args.min_accuracy}. Model zapisany.")


if __name__ == "__main__":
    main()
