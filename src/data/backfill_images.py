"""
Fetch 24-hour historical images for all mapped stations.
Digitraffic provides ~144 images per day per camera preset.
"""
import os
import sys
import json
import requests
import pandas as pd
from datetime import datetime, timezone

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import STATIONS, API_HEADERS, IMAGE_RAW_DIR, IMAGE_INDEX_PATH
from src.data.camera_map import load_station_camera_map
from src.data.ingest_images import merge_image_index

# We need the sensor history to label the past images
from src.data.dataset import DATASET_PATH

def get_camera_history(camera_id: str):
    url = f"https://tie.digitraffic.fi/api/weathercam/v1/stations/{camera_id}/history"
    headers = API_HEADERS.copy()
    headers["Accept-Encoding"] = "gzip"
    try:
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"Error fetching history for {camera_id}: {e}")
        return None

def main():
    print("Starting script...")
    cam_map = load_station_camera_map()
    print("Loaded camera map.")
    
    # Load sensor dataset to match labels
    if not os.path.isfile(DATASET_PATH):
        print(f"No sensor dataset found at {DATASET_PATH}. Run backfill_history.py first.")
        return
        
    print(f"Loading sensor data from {DATASET_PATH}...")
    sensor_df = pd.read_csv(DATASET_PATH)
    sensor_df['timestamp'] = pd.to_datetime(sensor_df['timestamp'], utc=True)
    print(f"Loaded {len(sensor_df)} sensor rows.")
    
    new_rows = []
    
    for region, stations in STATIONS.items():
        for station_id in stations:
            key = str(station_id)
            if key not in cam_map:
                continue
                
            cam_info = cam_map[key]
            preset_id = cam_info["preset_id"]
            camera_id = cam_info["camera_station_id"]
            
            print(f"\nFetching 24h image history for RWS {station_id} (Camera {camera_id})")
            history_data = get_camera_history(camera_id)
            if not history_data or "presets" not in history_data:
                print("  No history data found.")
                continue
                
            # Find the right preset in the history
            preset_history = []
            for p in history_data["presets"]:
                if p.get("id") == preset_id or not preset_id: # fallback if ID missing in history
                    preset_history = p.get("history", [])
                    break
            
            if not preset_history:
                # Sometimes the history API doesn't list the preset ID explicitly, just takes the first
                preset_history = history_data["presets"][0].get("history", [])
                
            print(f"  Found {len(preset_history)} past images.")
            
            # Filter sensor data for this station
            st_sensor_df = sensor_df[sensor_df['station_id'] == station_id].copy()
            if st_sensor_df.empty:
                print(f"  No sensor data available to label images for {station_id}.")
                continue
                
            st_sensor_df = st_sensor_df.set_index('timestamp').sort_index()
            
            downloaded = 0
            for item in preset_history:
                img_time_str = item.get("lastModified")
                img_url = item.get("imageUrl")
                if not img_time_str or not img_url:
                    continue
                    
                img_time = pd.to_datetime(img_time_str, utc=True)
                
                # Find the nearest sensor reading within 15 minutes
                try:
                    idx = st_sensor_df.index.get_indexer([img_time], method='nearest', tolerance=pd.Timedelta('15min'))[0]
                except Exception:
                    idx = -1
                    
                if idx == -1:
                    continue # No matching sensor label close enough in time
                    
                matched_row = st_sensor_df.iloc[idx]
                rc = matched_row.get('road_condition')
                
                if pd.isna(rc):
                    continue
                    
                rc_int = int(rc)
                if rc_int < 1 or rc_int > 6:
                    continue
                    
                # We have a valid label and image URL! Let's download it.
                ts_safe = img_time_str.replace(":", "").replace("-", "")
                rel_dir = os.path.join(IMAGE_RAW_DIR, region, str(station_id))
                os.makedirs(rel_dir, exist_ok=True)
                fname = f"{ts_safe}_rc{rc_int}.jpg"
                rel_path = os.path.join(rel_dir, fname)
                
                if not os.path.exists(rel_path):
                    try:
                        img_r = requests.get(img_url, headers=API_HEADERS, timeout=10)
                        img_r.raise_for_status()
                        with open(rel_path, "wb") as f:
                            f.write(img_r.content)
                        downloaded += 1
                        if downloaded % 10 == 0:
                            print(f"    ...downloaded {downloaded} images so far")
                    except Exception as e:
                        print(f"  Failed to download {img_url}: {e}")
                        continue
                
                new_rows.append({
                    "path": rel_path,
                    "station_id": station_id,
                    "region": region,
                    "road_condition": rc_int,
                    "preset_id": preset_id,
                    "timestamp": img_time_str,
                })
                
            print(f"  Downloaded {downloaded} new images with valid labels.")

    if new_rows:
        n = merge_image_index(new_rows)
        print(f"\nDone! image_index.csv now has {n} rows.")
    else:
        print("\nNo new images added.")

if __name__ == "__main__":
    main()
