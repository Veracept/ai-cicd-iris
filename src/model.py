"""Logika modelu: wczytanie danych, walidacja wejścia, trening, ocena i predykcja.

Ten moduł nie zapisuje żadnych plików - robi to dopiero skrypt `train.py`.
Dzięki temu funkcje łatwo testować w `tests/test_model.py`.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Stałe ustawienia - ten sam podział danych i to samo ziarno losowości przy każdym
# uruchomieniu, więc wynik jest powtarzalny (lokalnie i w GitHub Actions).
RANDOM_STATE = 42
TEST_SIZE = 0.2  # 20% danych odkładamy do oceny modelu
N_FEATURES = 4  # Iris ma 4 cechy: długość/szerokość działki kielicha i płatka (cm)
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def validate_features(values):
    """Sprawdza dane wejściowe i zwraca je jako tablicę numpy (n_próbek x 4).

    Zgłasza ValueError, gdy dane są niepoprawne, np.:
      - zawierają tekst zamiast liczb,
      - mają złą liczbę cech (inną niż 4),
      - są puste,
      - zawierają NaN lub nieskończoność,
      - zawierają wartości ujemne (wymiary kwiatu nie mogą być ujemne).
    """
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Dane muszą być liczbami.") from exc

    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(
            "Oczekiwano niepustej listy próbek, np. [[5.1, 3.5, 1.4, 0.2]]."
        )
    if array.shape[1] != N_FEATURES:
        raise ValueError(
            f"Każda próbka musi mieć {N_FEATURES} cechy, otrzymano {array.shape[1]}."
        )
    if not np.isfinite(array).all():
        raise ValueError("Dane nie mogą zawierać NaN ani nieskończoności.")
    if (array < 0).any():
        raise ValueError("Wymiary kwiatu nie mogą być ujemne.")
    return array


def load_data():
    """Wczytuje zbiór Iris (wbudowany w scikit-learn) i dzieli go na trening/test.

    `stratify` zachowuje te same proporcje klas w obu częściach.
    """
    features, labels = load_iris(return_X_y=True)
    return train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )


def train_model(x_train, y_train, n_estimators=100, max_depth=None):
    """Trenuje klasyfikator Random Forest (las losowy) i zwraca go.

    Parametry `n_estimators` (liczba drzew) i `max_depth` (głębokość drzew)
    można zmienić, żeby celowo pogorszyć model i pokazać nieudany przebieg CI.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=RANDOM_STATE,
    )
    model.fit(validate_features(x_train), y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Zwraca accuracy, czyli odsetek poprawnych odpowiedzi na danych testowych.

    Dane testowe NIE były używane w treningu, więc wynik jest uczciwą oceną.
    """
    predictions = model.predict(validate_features(x_test))
    return float(accuracy_score(y_test, predictions))


def export_model_json(model):
    """Zamienia wytrenowany las losowy na słownik gotowy do zapisu jako JSON.

    Każde drzewo to kilka tablic (struktura `tree_` ze scikit-learn):
      - left / right - indeksy dzieci węzła (-1 oznacza liść),
      - feature / threshold - która cecha i jaki próg decyduje o kierunku,
      - value - rozkład klas w węźle (używany w liściach).
    Taki plik wczytuje Lambda (`serving/predictor.py`) w czystym Pythonie,
    bez numpy i scikit-learn, więc paczka funkcji ma kilka kilobajtów.
    """
    trees = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        values = tree.value[:, 0, :]  # kształt: (liczba węzłów, liczba klas)
        sums = values.sum(axis=1, keepdims=True)
        trees.append(
            {
                "left": tree.children_left.tolist(),
                "right": tree.children_right.tolist(),
                "feature": tree.feature.tolist(),
                "threshold": tree.threshold.tolist(),
                "value": (values / sums).tolist(),
            }
        )
    return {
        "format": "iris-random-forest-v1",
        "n_features": N_FEATURES,
        "classes": [CLASS_NAMES[int(c)] for c in model.classes_],
        "trees": trees,
    }


def predict(model, values):
    """Zwraca nazwy gatunków dla podanych próbek, np. ["setosa"].

    Przed predykcją dane przechodzą walidację - złe dane dają ValueError.
    """
    class_ids = model.predict(validate_features(values))
    return [CLASS_NAMES[int(i)] for i in class_ids]
