"""
Continuous data collection script.
Runs in an infinite loop, fetching both sensor data and camera images every 10 minutes.
Appends to the existing datasets without breaking them.
Stop by pressing Ctrl+C in the terminal.

Run with: python src/data/live_data_collector.py --target-images 3000
"""
import argparse
import os
import sys
import time
from datetime import datetime

import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# Import the existing ingestion functions
from src.data.ingestion import DigitrafficClient, save_raw_data
from src.data.dataset import row_from_station_payload, merge_into_dataset
from src.config import STATIONS
from src.data.camera_map import load_station_camera_map
from src.data.ingest_images import (
    IMAGE_INDEX_PATH,
    IMAGE_RAW_DIR,
    _download_jpeg,
    _road_condition_from_payload,
    merge_image_index,
)

def collect_once():
    print(f"\n--- Starting collection cycle at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
    
    # 1. Collect Sensor Data
    print("Fetching sensor data...")
    client = DigitrafficClient()
    new_sensor_rows = []
    
    # We also need the payloads for the image labels
    station_payloads = {}

    for region, stations in STATIONS.items():
        for station_id in stations:
            data = client.get_weather_data(station_id)
            if not data:
                continue
            
            station_payloads[str(station_id)] = data
            save_raw_data(data, station_id, region)
            
            row = row_from_station_payload(data, region=region)
            if row:
                new_sensor_rows.append(row)

    if new_sensor_rows:
        import pandas as pd
        n_sensors = merge_into_dataset(pd.DataFrame(new_sensor_rows))
        print(f"  -> Sensor dataset updated: {n_sensors} total rows.")
    else:
        print("  -> No new sensor rows appended.")

    # 2. Collect Image Data
    print("Fetching camera images...")
    cam_map = load_station_camera_map()
    new_image_rows = []

    for region, stations in STATIONS.items():
        for station_id in stations:
            key = str(station_id)
            if key not in cam_map:
                continue
            
            preset_id = cam_map[key]["preset_id"]
            data = station_payloads.get(key)
            
            if not data:
                continue

            rc = _road_condition_from_payload(data)
            if rc is None:
                continue
                
            rc_int = int(rc)
            if rc_int < 1 or rc_int > 6:
                continue

            ts = data.get("dataUpdatedTime")
            if not ts:
                continue

            try:
                jpeg = _download_jpeg(preset_id)
            except Exception as e:
                print(f"  {station_id}: camera download error {e}")
                continue

            ts_safe = ts.replace(":", "").replace("-", "")
            rel_dir = os.path.join(IMAGE_RAW_DIR, region, str(station_id))
            os.makedirs(rel_dir, exist_ok=True)
            fname = f"{ts_safe}_rc{rc_int}.jpg"
            rel_path = os.path.join(rel_dir, fname)
            
            # Only save if we don't already have this exact timestamp image
            if not os.path.exists(rel_path):
                with open(rel_path, "wb") as f:
                    f.write(jpeg)

                new_image_rows.append(
                    {
                        "path": rel_path,
                        "station_id": station_id,
                        "region": region,
                        "road_condition": rc_int,
                        "preset_id": preset_id,
                        "timestamp": ts,
                    }
                )

    if new_image_rows:
        n_images = merge_image_index(new_image_rows)
        print(f"  -> Image dataset updated: added {len(new_image_rows)} new images ({n_images} total).")
    else:
        print("  -> No new images added (already up to date).")
        
    print("--- Cycle complete ---\n")

def get_image_count():
    if not os.path.isfile(IMAGE_INDEX_PATH):
        return 0
    return len(pd.read_csv(IMAGE_INDEX_PATH))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--target-images",
        type=int,
        default=0,
        help="Stop automatically when image_index.csv reaches this row count (0 = run forever).",
    )
    p.add_argument(
        "--interval-seconds",
        type=int,
        default=600,
        help="Seconds between collection cycles (default 600 = 10 minutes).",
    )
    args = p.parse_args()

    print("Starting continuous data collection.")
    print("Press Ctrl+C to stop at any time.")
    print(f"Will fetch new data every {args.interval_seconds} seconds.")
    if args.target_images > 0:
        print(f"Target image rows: {args.target_images}")

    try:
        while True:
            if args.target_images > 0:
                current = get_image_count()
                print(f"Current image rows: {current}")
                if current >= args.target_images:
                    print(
                        f"Target reached ({current} >= {args.target_images}). Stopping collector."
                    )
                    break
            collect_once()
            # Wait before the next cycle
            for remaining in range(args.interval_seconds, 0, -1):
                sys.stdout.write(f"\rWaiting for next cycle... {remaining:3d} seconds remaining")
                sys.stdout.flush()
                time.sleep(1)
            sys.stdout.write("\r" + " " * 50 + "\r") # Clear the waiting line
    except KeyboardInterrupt:
        print("\n\nCollection stopped by user. Datasets are safely saved.")

if __name__ == "__main__":
    main()
