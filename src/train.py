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

import argparse  # odczyt parametrów z linii poleceń, np. --min-accuracy 0.85
import json  # zapis raportu i modelu w formacie JSON
import os  # odczyt zmiennych środowiskowych (np. numer commita od GitHuba)
import sys  # sys.exit(1) - zakończenie programu z kodem błędu
from datetime import datetime, timezone  # data i godzina utworzenia raportu
from pathlib import Path  # wygodna praca ze ścieżkami do plików i folderów

import joblib  # zapis wytrenowanego modelu scikit-learn do pliku
import sklearn  # importujemy tylko po to, żeby wpisać jego wersję do raportu

from src.model import (  # nasze własne funkcje z pliku src/model.py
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
    # parser "rozumie" parametry wpisane po nazwie skryptu
    parser = argparse.ArgumentParser(description="Trening i ocena modelu Iris.")
    parser.add_argument(  # --min-accuracy: próg jakości (bramka)
        "--min-accuracy",
        type=float,  # wartość zamieniana na liczbę z przecinkiem
        default=0.85,  # gdy parametru nie podano
        help="Minimalna wymagana accuracy (domyślnie 0.85).",
    )
    parser.add_argument(  # --n-estimators: liczba drzew w lesie
        "--n-estimators",
        type=int,  # liczba całkowita
        default=100,
        help="Liczba drzew w lesie losowym (domyślnie 100).",
    )
    parser.add_argument(  # --max-depth: głębokość drzew
        "--max-depth",
        type=int,
        default=None,  # None = bez limitu
        help="Maksymalna głębokość drzew (domyślnie bez limitu).",
    )
    return parser.parse_args()  # zwraca obiekt z polami, np. args.min_accuracy


def main():
    args = parse_args()  # odczyt parametrów

    # 1-2. Trening i ocena.
    x_train, x_test, y_train, y_test = load_data()  # 120 kwiatów do nauki, 30 do testu
    model = train_model(  # nauka modelu na 120 kwiatach
        x_train, y_train, n_estimators=args.n_estimators, max_depth=args.max_depth
    )
    accuracy = evaluate_model(model, x_test, y_test)  # sprawdzian na 30 kwiatach
    passed = accuracy >= args.min_accuracy  # True = model zdał, False = za słaby

    # 3. Raport z wynikami. GITHUB_SHA / GITHUB_RUN_ID ustawia GitHub Actions;
    #    przy uruchomieniu lokalnym wpisujemy "local".
    report = {  # słownik "nazwa: wartość", zapisany potem jako report.json
        "dataset": "iris",  # jakie dane
        "model": "RandomForestClassifier",  # jaki algorytm
        "n_estimators": args.n_estimators,  # ile drzew
        "max_depth": args.max_depth,  # jaka głębokość
        "test_size": TEST_SIZE,  # jaka część danych poszła na test
        "random_state": RANDOM_STATE,  # ziarno losowości
        "train_samples": len(x_train),  # liczba kwiatów do nauki (120)
        "test_samples": len(x_test),  # liczba kwiatów do testu (30)
        "accuracy": round(accuracy, 4),  # wynik, zaokrąglony do 4 miejsc
        "min_accuracy": args.min_accuracy,  # wymagany próg
        "passed": passed,  # czy model zdał
        "sklearn_version": sklearn.__version__,  # wersja biblioteki
        "commit": os.getenv("GITHUB_SHA", "local"),  # z którego commita
        "run_id": os.getenv("GITHUB_RUN_ID", "local"),  # z którego przebiegu CI
        # kiedy powstał raport (czas UTC, np. 2026-12-10T14:52:17+00:00)
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ARTIFACTS_DIR.mkdir(exist_ok=True)  # tworzy folder artifacts/ (jeśli go nie ma)
    report_path = ARTIFACTS_DIR / "report.json"  # ścieżka artifacts/report.json
    # zapis raportu do pliku (indent=2 = czytelne wcięcia)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))  # raport widać też w logu GitHub Actions

    # 5. Bramka jakości - za słaby model zatrzymuje cały proces CI/CD.
    if not passed:
        print(  # komunikat błędu, widoczny w logu kroku "Trening i ocena modelu"
            f"BŁĄD: accuracy {accuracy:.4f} jest poniżej progu {args.min_accuracy}.",
            file=sys.stderr,  # stderr = strumień błędów
        )
        sys.exit(1)  # kod 1 = porażka -> GitHub oznacza krok i job na czerwono

    # 4. Model zapisujemy dopiero po przejściu bramki jakości.
    joblib.dump(model, ARTIFACTS_DIR / "model.joblib")  # model w formacie scikit-learn
    # Ten sam model w formacie JSON - dla funkcji AWS Lambda (bez scikit-learn).
    exported = export_model_json(model)  # drzewa jako zwykłe listy liczb
    exported["accuracy"] = report["accuracy"]  # dopisujemy wynik...
    exported["commit"] = report["commit"]  # ...i commit, żeby API mogło je pokazać
    (ARTIFACTS_DIR / "model.json").write_text(json.dumps(exported), encoding="utf-8")
    print(f"OK: accuracy {accuracy:.4f} >= {args.min_accuracy}. Model zapisany.")


# Ten warunek jest prawdziwy tylko przy uruchomieniu pliku jako programu
# (python -m src.train), a nie przy imporcie w testach.
if __name__ == "__main__":
    main()
