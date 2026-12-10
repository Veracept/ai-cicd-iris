"""Predykcja lasu losowego zapisanego w JSON (wynik `src.model.export_model_json`).

Czysty Python - brak numpy i scikit-learn, więc paczka Lambdy waży kilka kB,
a zimny start trwa ułamek sekundy.
"""

import math  # math.isfinite - sprawdzenie, czy liczba nie jest NaN/nieskończonością
import struct  # zamiana liczby na bajty i z powrotem (do rzutowania na float32)

MAX_SAMPLES = 100  # ochrona przed bardzo dużymi żądaniami


def _to_float32(value):
    """scikit-learn porównuje cechy jako float32 - robimy to samo, żeby wynik
    był identyczny także dla wartości leżących dokładnie przy progu."""
    # "f" = 4-bajtowy float32: pakujemy liczbę i od razu ją odczytujemy (traci precyzję)
    return struct.unpack("f", struct.pack("f", value))[0]


def validate_features(values, n_features=4):
    """Sprawdza dane z żądania i zwraca listę próbek jako listy floatów.

    Zgłasza ValueError z czytelnym komunikatem (trafia do odpowiedzi HTTP 400).
    Zasady jak w `src.model.validate_features`, a dodatkowo w API:
      - wartości muszą być liczbami JSON (nie tekstem ani true/false),
      - najwyżej MAX_SAMPLES próbek w jednym żądaniu.
    """
    # całość musi być niepustą listą, np. [[5.1, 3.5, 1.4, 0.2]]
    if not isinstance(values, list) or not values:
        raise ValueError(
            "Pole 'features' musi być niepustą listą próbek, "
            "np. [[5.1, 3.5, 1.4, 0.2]]."
        )
    if len(values) > MAX_SAMPLES:  # za dużo próbek naraz
        raise ValueError(f"Najwyżej {MAX_SAMPLES} próbek w jednym żądaniu.")

    samples = []  # tu zbieramy sprawdzone próbki
    for index, sample in enumerate(values):  # index = numer próbki (0, 1, 2...)
        if not isinstance(sample, list):  # każda próbka też musi być listą
            raise ValueError(
                f"Próbka {index} musi być listą liczb, np. [5.1, 3.5, 1.4, 0.2]."
            )
        if len(sample) != n_features:  # i mieć dokładnie 4 liczby
            raise ValueError(
                f"Próbka {index} musi mieć {n_features} cechy, "
                f"otrzymano {len(sample)}."
            )
        row = []  # sprawdzone liczby jednej próbki
        for value in sample:  # sprawdzamy każdą cechę osobno
            # bool odrzucamy osobno, bo w Pythonie True też jest liczbą (1)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Próbka {index}: wszystkie cechy muszą być liczbami.")
            value = float(value)  # np. 5 -> 5.0
            if not math.isfinite(value):  # NaN lub nieskończoność
                raise ValueError(
                    f"Próbka {index}: dane nie mogą zawierać NaN ani nieskończoności."
                )
            if value < 0:  # wymiar kwiatu nie może być ujemny
                raise ValueError(
                    f"Próbka {index}: wymiary kwiatu nie mogą być ujemne."
                )
            row.append(value)  # liczba poprawna - dopisujemy
        samples.append(row)  # cała próbka poprawna - dopisujemy
    return samples  # lista poprawnych próbek


def _tree_proba(tree, sample):
    """Przechodzi drzewo od korzenia do liścia i zwraca rozkład klas w liściu."""
    node = 0  # zaczynamy od korzenia (węzeł numer 0)
    left, right = tree["left"], tree["right"]  # tablice "dokąd dalej"
    while left[node] != -1:  # -1 oznacza liść, czyli koniec drogi
        # pytanie węzła, np. "czy długość płatka <= 2.45 cm?"
        if sample[tree["feature"][node]] <= tree["threshold"][node]:
            node = left[node]  # tak -> idziemy w lewo
        else:
            node = right[node]  # nie -> idziemy w prawo
    return tree["value"][node]  # w liściu: szanse gatunków, np. [1.0, 0.0, 0.0]


def predict_proba(model, samples):
    """Średnie prawdopodobieństwa klas ze wszystkich drzew (jak w scikit-learn)."""
    n_classes = len(model["classes"])  # 3 gatunki
    n_trees = len(model["trees"])  # 100 drzew
    result = []  # wynik dla każdej próbki
    for sample in samples:
        sample32 = [_to_float32(v) for v in sample]  # ta sama precyzja co scikit-learn
        totals = [0.0] * n_classes  # suma szans od wszystkich drzew: [0, 0, 0]
        for tree in model["trees"]:  # pytamy każde drzewo
            for k, p in enumerate(_tree_proba(tree, sample32)):
                totals[k] += p  # dodajemy szansę gatunku k od tego drzewa
        result.append([t / n_trees for t in totals])  # średnia = suma / liczba drzew
    return result


def predict(model, values):
    """Waliduje dane i zwraca (gatunki, prawdopodobieństwa) dla każdej próbki."""
    samples = validate_features(values, model["n_features"])  # najpierw walidacja
    probas = predict_proba(model, samples)  # szanse dla każdej próbki
    # dla każdej próbki wybieramy gatunek z największą szansą
    labels = [model["classes"][max(range(len(p)), key=p.__getitem__)] for p in probas]
    return labels, probas  # np. (["setosa"], [[1.0, 0.0, 0.0]])
