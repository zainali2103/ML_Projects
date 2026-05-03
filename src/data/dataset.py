"""
Single training dataset: data/processed/sensor_data.csv
Ingestion appends each run; history backfill merges into the same file.
"""
import os
import pandas as pd

PROCESSED_DIR = "data/processed"
DATASET_PATH = os.path.join(PROCESSED_DIR, "sensor_data.csv")

FEATURE_COLUMNS = {
    1: "air_temp",
    3: "road_temp",
    9: "dew_point",
    21: "humidity",
    16: "wind_speed",
    18: "wind_direction",
    23: "precipitation_intensity",
    26: "visibility",
    167: "road_condition",
}


def row_from_station_payload(data, region=""):
    """One row from live /stations/{id}/data JSON."""
    if not data or "sensorValues" not in data:
        return None
    station_id = data.get("id")
    ts = data.get("dataUpdatedTime")
    if station_id is None or not ts:
        return None
    record = {"station_id": station_id, "timestamp": ts, "region": region or ""}
    for sensor in data["sensorValues"]:
        sid = sensor.get("id")
        if sid in FEATURE_COLUMNS:
            record[FEATURE_COLUMNS[sid]] = sensor.get("value")
    for name in FEATURE_COLUMNS.values():
        if name not in record or record[name] is None or (
            isinstance(record[name], float) and pd.isna(record[name])
        ):
            return None
    return record


def merge_into_dataset(new_rows):
    """Merge rows into sensor_data.csv; dedupe on station_id + timestamp."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    new_rows = new_rows.copy()
    new_rows["timestamp"] = pd.to_datetime(new_rows["timestamp"], utc=True)

    if os.path.isfile(DATASET_PATH):
        existing = pd.read_csv(DATASET_PATH)
        existing["timestamp"] = pd.to_datetime(existing["timestamp"], utc=True)
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows

    if "region" not in combined.columns:
        combined["region"] = ""
    combined = combined.dropna(subset=["station_id", "timestamp"])
    combined = combined.drop_duplicates(subset=["station_id", "timestamp"], keep="last")
    combined = combined.sort_values(["station_id", "timestamp"])
    combined["timestamp"] = combined["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    combined.to_csv(DATASET_PATH, index=False)
    return len(combined)
