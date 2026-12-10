"""Predykcja lasu losowego zapisanego w JSON (wynik `src.model.export_model_json`).

Czysty Python - brak numpy i scikit-learn, więc paczka Lambdy waży kilka kB,
a zimny start trwa ułamek sekundy.
"""

import math
import struct

MAX_SAMPLES = 100  # ochrona przed bardzo dużymi żądaniami


def _to_float32(value):
    """scikit-learn porównuje cechy jako float32 - robimy to samo, żeby wynik
    był identyczny także dla wartości leżących dokładnie przy progu."""
    return struct.unpack("f", struct.pack("f", value))[0]


def validate_features(values, n_features=4):
    """Sprawdza dane z żądania i zwraca listę próbek jako listy floatów.

    Zgłasza ValueError z czytelnym komunikatem (trafia do odpowiedzi HTTP 400).
    Zasady jak w `src.model.validate_features`, a dodatkowo w API:
      - wartości muszą być liczbami JSON (nie tekstem ani true/false),
      - najwyżej MAX_SAMPLES próbek w jednym żądaniu.
    """
    if not isinstance(values, list) or not values:
        raise ValueError(
            "Pole 'features' musi być niepustą listą próbek, "
            "np. [[5.1, 3.5, 1.4, 0.2]]."
        )
    if len(values) > MAX_SAMPLES:
        raise ValueError(f"Najwyżej {MAX_SAMPLES} próbek w jednym żądaniu.")

    samples = []
    for index, sample in enumerate(values):
        if not isinstance(sample, list):
            raise ValueError(
                f"Próbka {index} musi być listą liczb, np. [5.1, 3.5, 1.4, 0.2]."
            )
        if len(sample) != n_features:
            raise ValueError(
                f"Próbka {index} musi mieć {n_features} cechy, "
                f"otrzymano {len(sample)}."
            )
        row = []
        for value in sample:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Próbka {index}: wszystkie cechy muszą być liczbami.")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(
                    f"Próbka {index}: dane nie mogą zawierać NaN ani nieskończoności."
                )
            if value < 0:
                raise ValueError(
                    f"Próbka {index}: wymiary kwiatu nie mogą być ujemne."
                )
            row.append(value)
        samples.append(row)
    return samples


def _tree_proba(tree, sample):
    """Przechodzi drzewo od korzenia do liścia i zwraca rozkład klas w liściu."""
    node = 0
    left, right = tree["left"], tree["right"]
    while left[node] != -1:
        if sample[tree["feature"][node]] <= tree["threshold"][node]:
            node = left[node]
        else:
            node = right[node]
    return tree["value"][node]


def predict_proba(model, samples):
    """Średnie prawdopodobieństwa klas ze wszystkich drzew (jak w scikit-learn)."""
    n_classes = len(model["classes"])
    n_trees = len(model["trees"])
    result = []
    for sample in samples:
        sample32 = [_to_float32(v) for v in sample]
        totals = [0.0] * n_classes
        for tree in model["trees"]:
            for k, p in enumerate(_tree_proba(tree, sample32)):
                totals[k] += p
        result.append([t / n_trees for t in totals])
    return result


def predict(model, values):
    """Waliduje dane i zwraca (gatunki, prawdopodobieństwa) dla każdej próbki."""
    samples = validate_features(values, model["n_features"])
    probas = predict_proba(model, samples)
    labels = [model["classes"][max(range(len(p)), key=p.__getitem__)] for p in probas]
    return labels, probas
