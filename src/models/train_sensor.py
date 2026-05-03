import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.dataset import DATASET_PATH


def train_sensor_model(model_path="models/sensor_model.pkl"):
    if not os.path.isfile(DATASET_PATH):
        print(f"No dataset at {DATASET_PATH}. Run ingestion and/or backfill_history.")
        return

    df = pd.read_csv(DATASET_PATH)
    feature_cols = [
        "air_temp",
        "road_temp",
        "dew_point",
        "humidity",
        "wind_speed",
        "wind_direction",
        "precipitation_intensity",
        "visibility",
    ]
    target_col = "road_condition"
    df = df.dropna(subset=feature_cols + [target_col])
    if df.empty:
        print("Dataset empty after dropna.")
        return

    X = df[feature_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    print(f"Training on {len(df)} rows from {DATASET_PATH}")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    if y_test.nunique() > 1:
        print(classification_report(y_test, y_pred, zero_division=0))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved {model_path}")


if __name__ == "__main__":
    train_sensor_model()
