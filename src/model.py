"""Logika modelu: wczytanie danych, walidacja wejścia, trening, ocena i predykcja.

Ten moduł nie zapisuje żadnych plików - robi to dopiero skrypt `train.py`.
Dzięki temu funkcje łatwo testować w `tests/test_model.py`.
"""

# numpy - biblioteka do szybkich obliczeń na tablicach liczb
import numpy as np

# load_iris - wbudowany w scikit-learn zbiór danych o kwiatach Iris
from sklearn.datasets import load_iris

# RandomForestClassifier - las losowy: wiele drzew decyzyjnych, które "głosują"
from sklearn.ensemble import RandomForestClassifier

# accuracy_score - liczy odsetek poprawnych odpowiedzi modelu
from sklearn.metrics import accuracy_score

# train_test_split - dzieli dane na część do nauki i część do sprawdzianu
from sklearn.model_selection import train_test_split

# Stałe ustawienia - ten sam podział danych i to samo ziarno losowości przy każdym
# uruchomieniu, więc wynik jest powtarzalny (lokalnie i w GitHub Actions).
RANDOM_STATE = 42  # "ziarno" losowości - ta sama liczba = te same "losowe" wyniki
TEST_SIZE = 0.2  # 20% danych odkładamy do oceny modelu
N_FEATURES = 4  # Iris ma 4 cechy: długość/szerokość działki kielicha i płatka (cm)
CLASS_NAMES = ["setosa", "versicolor", "virginica"]  # 3 gatunki: klasa 0, 1 i 2


def validate_features(values):
    """Sprawdza dane wejściowe i zwraca je jako tablicę numpy (n_próbek x 4).

    Zgłasza ValueError, gdy dane są niepoprawne, np.:
      - zawierają tekst zamiast liczb,
      - mają złą liczbę cech (inną niż 4),
      - są puste,
      - zawierają NaN lub nieskończoność,
      - zawierają wartości ujemne (wymiary kwiatu nie mogą być ujemne).
    """
    try:  # próbujemy zamienić dane na tablicę liczb zmiennoprzecinkowych
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:  # nie da się (np. tekst "abc")...
        raise ValueError("Dane muszą być liczbami.") from exc  # ...zgłaszamy błąd

    # ndim = liczba wymiarów; oczekujemy tabeli (2 wymiary) z co najmniej 1 wierszem
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError(
            "Oczekiwano niepustej listy próbek, np. [[5.1, 3.5, 1.4, 0.2]]."
        )
    # shape[1] = liczba kolumn, czyli cech w każdej próbce - musi być dokładnie 4
    if array.shape[1] != N_FEATURES:
        raise ValueError(
            f"Każda próbka musi mieć {N_FEATURES} cechy, otrzymano {array.shape[1]}."
        )
    # isfinite = "zwykła liczba"; odrzucamy NaN (brak liczby) i nieskończoność
    if not np.isfinite(array).all():
        raise ValueError("Dane nie mogą zawierać NaN ani nieskończoności.")
    # jeśli jakakolwiek wartość jest mniejsza od zera - błąd
    if (array < 0).any():
        raise ValueError("Wymiary kwiatu nie mogą być ujemne.")
    return array  # dane są poprawne - zwracamy je jako tablicę numpy


def load_data():
    """Wczytuje zbiór Iris (wbudowany w scikit-learn) i dzieli go na trening/test.

    `stratify` zachowuje te same proporcje klas w obu częściach.
    """
    # features = 150 wierszy po 4 liczby; labels = 150 numerów gatunku (0, 1 lub 2)
    features, labels = load_iris(return_X_y=True)
    return train_test_split(  # zwraca 4 części: x_train, x_test, y_train, y_test
        features,  # cechy kwiatów
        labels,  # poprawne odpowiedzi (gatunki)
        test_size=TEST_SIZE,  # 20% do testu -> 30 kwiatów, 80% do nauki -> 120
        random_state=RANDOM_STATE,  # zawsze ten sam podział
        stratify=labels,  # w obu częściach po równo każdego gatunku
    )


def train_model(x_train, y_train, n_estimators=100, max_depth=None):
    """Trenuje klasyfikator Random Forest (las losowy) i zwraca go.

    Parametry `n_estimators` (liczba drzew) i `max_depth` (głębokość drzew)
    można zmienić, żeby celowo pogorszyć model i pokazać nieudany przebieg CI.
    """
    model = RandomForestClassifier(  # tworzymy jeszcze "pusty", nienauczony model
        n_estimators=n_estimators,  # ile drzew w lesie (domyślnie 100)
        max_depth=max_depth,  # jak głębokie mogą być drzewa (None = bez limitu)
        random_state=RANDOM_STATE,  # powtarzalne losowanie przy budowie drzew
    )
    # fit = nauka: model patrzy na cechy i poprawne odpowiedzi i buduje drzewa
    model.fit(validate_features(x_train), y_train)
    return model  # zwracamy nauczony model


def evaluate_model(model, x_test, y_test):
    """Zwraca accuracy, czyli odsetek poprawnych odpowiedzi na danych testowych.

    Dane testowe NIE były używane w treningu, więc wynik jest uczciwą oceną.
    """
    # model zgaduje gatunki dla kwiatów, których nigdy nie widział
    predictions = model.predict(validate_features(x_test))
    # porównujemy zgadnięte z prawdziwymi, np. 27 dobrych z 30 -> 0.9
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
    trees = []  # tu zbieramy opis każdego drzewa
    for estimator in model.estimators_:  # przechodzimy po wszystkich 100 drzewach
        tree = estimator.tree_  # wewnętrzna budowa drzewa (tablice węzłów)
        values = tree.value[:, 0, :]  # kształt: (liczba węzłów, liczba klas)
        # suma w każdym węźle - posłuży do zamiany liczb na ułamki (prawdopodobieństwa)
        sums = values.sum(axis=1, keepdims=True)
        trees.append(  # dopisujemy drzewo jako słownik zwykłych list
            {
                "left": tree.children_left.tolist(),  # dokąd iść, gdy warunek spełniony
                "right": tree.children_right.tolist(),  # dokąd, gdy niespełniony
                "feature": tree.feature.tolist(),  # którą cechę sprawdza węzeł
                "threshold": tree.threshold.tolist(),  # z jakim progiem porównuje
                "value": (values / sums).tolist(),  # szanse gatunków w węźle (0..1)
            }
        )
    return {  # cały model jako jeden słownik (potem zapisywany do model.json)
        "format": "iris-random-forest-v1",  # nazwa formatu - na przyszłe zmiany
        "n_features": N_FEATURES,  # ile cech oczekuje model
        # nazwy gatunków w kolejności, w jakiej model je numeruje
        "classes": [CLASS_NAMES[int(c)] for c in model.classes_],
        "trees": trees,  # wszystkie drzewa
    }


def predict(model, values):
    """Zwraca nazwy gatunków dla podanych próbek, np. ["setosa"].

    Przed predykcją dane przechodzą walidację - złe dane dają ValueError.
    """
    # najpierw sprawdzamy dane, potem model zwraca numery gatunków (0, 1, 2)
    class_ids = model.predict(validate_features(values))
    # zamieniamy numery na nazwy, np. 0 -> "setosa"
    return [CLASS_NAMES[int(i)] for i in class_ids]
