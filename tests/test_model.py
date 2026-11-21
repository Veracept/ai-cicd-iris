"""Testy jednostkowe modelu. Uruchomienie: python -m pytest

Sprawdzamy trzy rzeczy:
  1. Model się trenuje i osiąga wymaganą jakość.
  2. Predykcja dla poprawnych danych zwraca sensowny wynik.
  3. Niepoprawne dane są odrzucane (ValueError) - wymaganie z treści zadania.
"""

import pytest

from src.model import (
    CLASS_NAMES,
    evaluate_model,
    load_data,
    predict,
    train_model,
    validate_features,
)

MIN_ACCURACY = 0.85


@pytest.fixture(scope="module")
def trained():
    """Trenuje model raz dla wszystkich testów w pliku (szybciej niż osobno)."""
    x_train, x_test, y_train, y_test = load_data()
    model = train_model(x_train, y_train)
    return model, x_test, y_test


# ---------- 1. Trening i jakość ----------


def test_data_split_sizes():
    """Iris ma 150 próbek: 120 do treningu i 30 do testu (podział 80/20)."""
    x_train, x_test, _, _ = load_data()
    assert len(x_train) == 120
    assert len(x_test) == 30


def test_model_reaches_min_accuracy(trained):
    """Model musi osiągnąć accuracy co najmniej 0.85 na danych testowych."""
    model, x_test, y_test = trained
    assert evaluate_model(model, x_test, y_test) >= MIN_ACCURACY


# ---------- 2. Poprawne dane ----------


def test_predict_known_setosa(trained):
    """Klasyczny przykład kwiatu setosa powinien zostać rozpoznany poprawnie."""
    model, _, _ = trained
    assert predict(model, [[5.1, 3.5, 1.4, 0.2]]) == ["setosa"]


def test_predict_returns_one_label_per_sample(trained):
    """Dla 3 próbek dostajemy 3 odpowiedzi, każda to znana nazwa gatunku."""
    model, _, _ = trained
    samples = [[5.1, 3.5, 1.4, 0.2], [6.0, 2.9, 4.5, 1.5], [6.9, 3.1, 5.4, 2.1]]
    result = predict(model, samples)
    assert len(result) == 3
    assert all(label in CLASS_NAMES for label in result)


# ---------- 3. Niepoprawne dane ----------


@pytest.mark.parametrize(
    "bad_input",
    [
        pytest.param([], id="pusta-lista"),
        pytest.param([1, 2, 3, 4], id="brak-zagniezdzenia"),
        pytest.param([[1, 2, 3]], id="za-malo-cech"),
        pytest.param([[1, 2, 3, 4, 5]], id="za-duzo-cech"),
        pytest.param([["tekst", 2, 3, 4]], id="tekst-zamiast-liczby"),
        pytest.param([[None, 2, 3, 4]], id="brak-wartosci"),
        pytest.param([[float("nan"), 2, 3, 4]], id="nan"),
        pytest.param([[float("inf"), 2, 3, 4]], id="nieskonczonosc"),
        pytest.param([[-1, 2, 3, 4]], id="wartosc-ujemna"),
    ],
)
def test_invalid_input_is_rejected(bad_input):
    """Każdy rodzaj błędnych danych musi zakończyć się ValueError."""
    with pytest.raises(ValueError):
        validate_features(bad_input)


def test_predict_rejects_invalid_input(trained):
    """Także sama predykcja (nie tylko walidacja) odrzuca złe dane."""
    model, _, _ = trained
    with pytest.raises(ValueError):
        predict(model, [["abc", "def", "ghi", "jkl"]])
