"""
Download weather camera JPEGs labeled with RWS road_condition (sensor 167).
Run repeatedly over days to grow data/images/raw and image_index.csv.
"""
import os
import sys
from typing import List, Optional

import pandas as pd
import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import (
    API_HEADERS,
    DIGITRAFFIC_BASE_URL,
    IMAGE_INDEX_PATH,
    IMAGE_RAW_DIR,
    STATIONS,
    WEATHERCAM_IMAGE_BASE,
)
from src.data.camera_map import load_station_camera_map


def _road_condition_from_payload(data) -> Optional[float]:
    if not data or "sensorValues" not in data:
        return None
    for sensor in data["sensorValues"]:
        if sensor.get("id") == 167 and sensor.get("value") is not None:
            return float(sensor["value"])
    return None


def _fetch_station_data(station_id: int):
    url = f"{DIGITRAFFIC_BASE_URL}/stations/{station_id}/data"
    r = requests.get(url, headers=API_HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


def _download_jpeg(preset_id: str) -> bytes:
    url = f"{WEATHERCAM_IMAGE_BASE}/{preset_id}.jpg"
    r = requests.get(url, headers=API_HEADERS, timeout=60)
    r.raise_for_status()
    return r.content


def merge_image_index(rows: List[dict]) -> int:
    os.makedirs(os.path.dirname(IMAGE_INDEX_PATH), exist_ok=True)
    new_df = pd.DataFrame(rows)
    if new_df.empty:
        if os.path.isfile(IMAGE_INDEX_PATH):
            return len(pd.read_csv(IMAGE_INDEX_PATH))
        return 0
    if os.path.isfile(IMAGE_INDEX_PATH):
        old = pd.read_csv(IMAGE_INDEX_PATH)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    combined = combined.drop_duplicates(subset=["station_id", "timestamp"], keep="last")
    combined.to_csv(IMAGE_INDEX_PATH, index=False)
    return len(combined)


def main():
    cam_map = load_station_camera_map()
    new_rows = []

    for region, stations in STATIONS.items():
        for station_id in stations:
            key = str(station_id)
            if key not in cam_map:
                print(f"  {station_id}: no camera mapping, run python -m src.data.camera_map")
                continue
            preset_id = cam_map[key]["preset_id"]

            try:
                data = _fetch_station_data(station_id)
            except requests.RequestException as e:
                print(f"  {station_id}: weather API error {e}")
                continue

            rc = _road_condition_from_payload(data)
            if rc is None:
                print(f"  {station_id}: no road_condition (167), skip")
                continue
            rc_int = int(rc)
            if rc_int < 1 or rc_int > 6:
                print(f"  {station_id}: road_condition {rc_int} out of range, skip")
                continue

            ts = data.get("dataUpdatedTime")
            if not ts:
                continue

            try:
                jpeg = _download_jpeg(preset_id)
            except requests.RequestException as e:
                print(f"  {station_id}: camera download error {e}")
                continue

            ts_safe = ts.replace(":", "").replace("-", "")
            rel_dir = os.path.join(IMAGE_RAW_DIR, region, str(station_id))
            os.makedirs(rel_dir, exist_ok=True)
            fname = f"{ts_safe}_rc{rc_int}.jpg"
            rel_path = os.path.join(rel_dir, fname)
            with open(rel_path, "wb") as f:
                f.write(jpeg)

            new_rows.append(
                {
                    "path": rel_path,
                    "station_id": station_id,
                    "region": region,
                    "road_condition": rc_int,
                    "preset_id": preset_id,
                    "timestamp": ts,
                }
            )
            print(f"  saved {rel_path} (rc={rc_int})")

    n = merge_image_index(new_rows)
    print(f"\nimage_index: {IMAGE_INDEX_PATH} ({n} rows)")


if __name__ == "__main__":
    print("Ingest camera images (nearest preset + RWS label)\n")
    main()
    print("Done.")
