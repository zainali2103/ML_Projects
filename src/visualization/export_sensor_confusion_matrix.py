"""
Build a factual confusion matrix for the sensor Random Forest.

Uses the same features and train/test split as train_sensor.py
(70/30, random_state=42, no stratify).

Loads models/sensor_model.pkl and evaluates on the test split of the
current sensor_data.csv. If the model file is missing, fits a temporary
forest for plotting only.

Output: docs/sensor_confusion_matrix.png

Run from project root:
  python src/visualization/export_sensor_confusion_matrix.py
"""
import os
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.dataset import DATASET_PATH

FEATURE_COLS = [
    "air_temp",
    "road_temp",
    "dew_point",
    "humidity",
    "wind_speed",
    "wind_direction",
    "precipitation_intensity",
    "visibility",
]
TARGET = "road_condition"
LABELS = [1, 2, 3, 4, 5, 6]
CLASS_NAMES = ["Dry", "Moist", "Wet", "Slush", "Snow", "Ice"]
MODEL_PATH = "models/sensor_model.pkl"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_PATH = os.path.join(ROOT, "docs", "sensor_confusion_matrix.png")


def main():
    if not os.path.isfile(DATASET_PATH):
        print(f"Missing {DATASET_PATH}")
        return

    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=FEATURE_COLS + [TARGET])
    df = df[df[TARGET].isin(LABELS)]
    if df.empty:
        print("No rows after filtering.")
        return

    X = df[FEATURE_COLS]
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    if os.path.isfile(MODEL_PATH):
        model = joblib.load(os.path.join(ROOT, MODEL_PATH))
        y_pred = model.predict(X_test)
    else:
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print("Note: no sensor_model.pkl — trained a temporary model for the plot.")

    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("Sensor model — confusion matrix (Random Forest, test set)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {OUT_PATH}")
    print("Matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=[f"T {n}" for n in CLASS_NAMES], columns=[f"P {n}" for n in CLASS_NAMES]))


if __name__ == "__main__":
    main()
