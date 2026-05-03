"""
Merge all JSON under data/raw into sensor_data.csv (same file as ingestion).
Use after old snapshots exist, or to repair. Does not duplicate timestamps.
"""
import json
import os
import glob
import pandas as pd
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.dataset import FEATURE_COLUMNS, merge_into_dataset, DATASET_PATH


def path_to_region_station(path):
    """data/raw/Region/StationId/file.json"""
    parts = path.replace("\\", "/").split("/")
    try:
        i = parts.index("raw")
        region = parts[i + 1]
        sid = int(parts[i + 2])
        return region, sid
    except (ValueError, IndexError):
        return "", None


def row_from_json_file(file_path):
    region, _ = path_to_region_station(file_path)
    with open(file_path, "r") as f:
        data = json.load(f)
    row = {"station_id": data.get("id"), "timestamp": data.get("dataUpdatedTime"), "region": region}
    for sensor in data.get("sensorValues") or []:
        sid = sensor.get("id")
        if sid in FEATURE_COLUMNS:
            row[FEATURE_COLUMNS[sid]] = sensor.get("value")
    req = list(FEATURE_COLUMNS.values())
    if any(k not in row or row[k] is None for k in req):
        return None
    return row


if __name__ == "__main__":
    raw_dir = "data/raw"
    files = glob.glob(os.path.join(raw_dir, "**/*.json"), recursive=True)
    rows = []
    for fp in files:
        try:
            r = row_from_json_file(fp)
            if r:
                rows.append(r)
        except Exception as e:
            print(fp, e)

    if not rows:
        print("No valid rows from raw JSON.")
    else:
        n = merge_into_dataset(pd.DataFrame(rows))
        print(f"Merged into {DATASET_PATH}: {n} rows total.")
