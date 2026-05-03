import requests
import os
import json
import sys
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.config import DIGITRAFFIC_BASE_URL, RAW_DATA_DIR, STATIONS
from src.data.dataset import row_from_station_payload, merge_into_dataset, DATASET_PATH

HEADERS = {"Digitraffic-User": "multimodal-road-prediction"}


class DigitrafficClient:
    def __init__(self, base_url=DIGITRAFFIC_BASE_URL):
        self.base_url = base_url

    def get_weather_data(self, station_id):
        url = f"{self.base_url}/stations/{station_id}/data"
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching station {station_id}: {e}")
            return None


def save_raw_data(data, station_id, region):
    timestamp = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    folder_path = os.path.join(RAW_DATA_DIR, region, str(station_id))
    os.makedirs(folder_path, exist_ok=True)
    path = os.path.join(folder_path, f"{timestamp}.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved: {path}")


if __name__ == "__main__":
    client = DigitrafficClient()
    new_rows = []

    print("Ingestion: fetch + raw JSON + append to sensor_data.csv\n")

    for region, stations in STATIONS.items():
        print(f"--- {region} ---")
        for station_id in stations:
            data = client.get_weather_data(station_id)
            if not data:
                continue
            save_raw_data(data, station_id, region)
            row = row_from_station_payload(data, region=region)
            if row:
                new_rows.append(row)
            else:
                print(f"  {station_id}: incomplete sensors, not added to dataset")

    if new_rows:
        n = merge_into_dataset(pd.DataFrame(new_rows))
        print(f"\nDataset updated: {DATASET_PATH} ({n} rows total)")
    else:
        print("\nNo new rows appended.")

    print("Done.")
