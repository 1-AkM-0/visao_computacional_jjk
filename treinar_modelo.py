import csv
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


DATASET_PATH = "gestures.csv"
MODEL_OUTPUT_PATH = "gesture_model.pkl"
MAX_HANDS = 2
LANDMARKS_PER_HAND = 21
VALUES_PER_LANDMARK = 3
EXPECTED_COLUMNS = 1 + (MAX_HANDS * LANDMARKS_PER_HAND * VALUES_PER_LANDMARK) + 1


def load_dataset():
    with open(DATASET_PATH, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = list(reader)

    if not rows:
        return [], []

    labels = []
    features = []

    for row in rows:
        labels.append(row[0])
        features.append([float(value) for value in row[1:]])

    if len(header) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Dataset deveria ter {EXPECTED_COLUMNS} colunas, mas tem {len(header)}."
            " Se voce tinha um gestures.csv antigo, apague-o e colete os dados de novo."
        )

    return features, labels


def main():
    x, y = load_dataset()

    if not x:
        print("Dataset vazio. Rode coletar_dados.py antes de treinar.")
        return

    unique_labels = set(y)
    if len(unique_labels) < 2:
        print("Colete pelo menos dois gestos diferentes antes de treinar.")
        return

    label_counts = {label: y.count(label) for label in unique_labels}
    stratify = y if min(label_counts.values()) >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(classification_report(y_test, predictions))

    with open(MODEL_OUTPUT_PATH, "wb") as file:
        pickle.dump(model, file)

    print(f"Modelo salvo em {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
