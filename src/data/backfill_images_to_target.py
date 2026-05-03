"""
Grow image dataset to a target row count using real Digitraffic data.

Because weather camera history is ~24h per camera, this script uses many
RWS stations (not only the 12 configured ones), maps each to nearest camera,
and downloads labeled images until image_index.csv reaches target.

Run:
  python src/data/backfill_images_to_target.py --target-images 3000 --max-stations 60
"""
import argparse
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import API_HEADERS, DIGITRAFFIC_BASE_URL, IMAGE_INDEX_PATH, IMAGE_RAW_DIR
from src.data.ingest_images import merge_image_index

WEATHERCAM_STATIONS_URL = "https://tie.digitraffic.fi/api/weathercam/v1/stations"


def haversine_km(lon1, lat1, lon2, lat2):
    r = 6371.0
    p = math.pi / 180.0
    a = (
        0.5
        - math.cos((lat2 - lat1) * p) / 2
        + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lon2 - lon1) * p)) / 2
    )
    return 2 * r * math.asin(math.sqrt(a))


def current_image_rows():
    if not os.path.isfile(IMAGE_INDEX_PATH):
        return 0
    return len(pd.read_csv(IMAGE_INDEX_PATH))


def get_weather_stations():
    url = f"{DIGITRAFFIC_BASE_URL}/stations"
    r = requests.get(url, headers=API_HEADERS, timeout=120)
    r.raise_for_status()
    return r.json().get("features", [])


def get_weathercam_stations():
    headers = dict(API_HEADERS)
    headers["Accept-Encoding"] = "gzip"
    r = requests.get(WEATHERCAM_STATIONS_URL, headers=headers, timeout=120)
    r.raise_for_status()
    return r.json().get("features", [])


def camera_candidates(cam_features):
    out = []
    for f in cam_features:
        props = f.get("properties", {})
        geom = f.get("geometry", {})
        coords = geom.get("coordinates", [])
        if len(coords) < 2:
            continue
        presets = props.get("presets") or []
        active = [p.get("id") for p in presets if p.get("inCollection")]
        if not active:
            continue
        out.append(
            {
                "camera_station_id": props.get("id"),
                "preset_id": active[0],
                "lon": float(coords[0]),
                "lat": float(coords[1]),
            }
        )
    return out


def map_station_to_camera(station_lon, station_lat, cams):
    return min(cams, key=lambda c: haversine_km(station_lon, station_lat, c["lon"], c["lat"]))


def fetch_sensor_167_history(station_id):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=1)
    url = f"{DIGITRAFFIC_BASE_URL}/stations/{station_id}/data/history"
    params = {
        "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    r = requests.get(url, params=params, headers=API_HEADERS, timeout=120)
    r.raise_for_status()
    vals = r.json().get("values") or []
    rows = []
    for v in vals:
        if int(v.get("id", -1)) != 167:
            continue
        val = v.get("value")
        if val is None:
            continue
        iv = int(val)
        if iv < 1 or iv > 6:
            continue
        rows.append({"timestamp": pd.to_datetime(v["measuredTime"], utc=True), "road_condition": iv})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    return df


def fetch_camera_history(camera_station_id):
    url = f"https://tie.digitraffic.fi/api/weathercam/v1/stations/{camera_station_id}/history"
    headers = dict(API_HEADERS)
    headers["Accept-Encoding"] = "gzip"
    r = requests.get(url, headers=headers, timeout=120)
    r.raise_for_status()
    return r.json()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target-images", type=int, default=3000)
    p.add_argument("--max-stations", type=int, default=60)
    p.add_argument("--tolerance-minutes", type=int, default=15)
    args = p.parse_args()

    start_rows = current_image_rows()
    print(f"Current image rows: {start_rows}")
    if start_rows >= args.target_images:
        print("Target already reached. Nothing to do.")
        return

    print("Fetching station metadata...")
    weather_feats = get_weather_stations()
    cam_feats = get_weathercam_stations()
    cams = camera_candidates(cam_feats)
    if not cams:
        print("No active camera presets found.")
        return

    # Base station list (we verify label availability via history endpoint)
    stations = []
    for f in weather_feats:
        props = f.get("properties", {})
        geom = f.get("geometry", {})
        coords = geom.get("coordinates", [])
        sid = props.get("id")
        if sid is None or len(coords) < 2:
            continue
        stations.append(
            {
                "station_id": int(sid),
                "name": props.get("name", ""),
                "lon": float(coords[0]),
                "lat": float(coords[1]),
            }
        )

    print(f"Candidate stations: {len(stations)}")
    stations = stations[: args.max_stations]
    print(f"Using first {len(stations)} stations.")

    tol = pd.Timedelta(minutes=args.tolerance_minutes)
    added_total = 0

    for idx, st in enumerate(stations, start=1):
        if current_image_rows() >= args.target_images:
            break

        sid = st["station_id"]
        nearest = map_station_to_camera(st["lon"], st["lat"], cams)
        cam_id = nearest["camera_station_id"]
        preset_id = nearest["preset_id"]

        print(f"\n[{idx}/{len(stations)}] RWS {sid} -> camera {cam_id} preset {preset_id}")

        try:
            s167 = fetch_sensor_167_history(sid)
            if s167.empty:
                print("  No valid sensor-167 labels in 24h, skipping.")
                continue

            ch = fetch_camera_history(cam_id)
            presets = ch.get("presets") or []
            hist = []
            for pitem in presets:
                pid = pitem.get("id")
                if pid == preset_id:
                    hist = pitem.get("history") or []
                    break
            if not hist and presets:
                hist = (presets[0].get("history") or [])
            if not hist:
                print("  No camera history rows, skipping.")
                continue
        except requests.RequestException as e:
            print(f"  API error: {e}")
            continue

        sidx = s167.set_index("timestamp").sort_index()
        new_rows = []
        downloaded = 0

        for h in hist:
            t = h.get("lastModified")
            url = h.get("imageUrl")
            if not t or not url:
                continue
            tpd = pd.to_datetime(t, utc=True)
            try:
                pos = sidx.index.get_indexer([tpd], method="nearest", tolerance=tol)[0]
            except Exception:
                pos = -1
            if pos == -1:
                continue
            rc = int(sidx.iloc[pos]["road_condition"])

            ts_safe = t.replace(":", "").replace("-", "")
            rel_dir = os.path.join(IMAGE_RAW_DIR, "auto", str(sid))
            os.makedirs(rel_dir, exist_ok=True)
            rel_path = os.path.join(rel_dir, f"{ts_safe}_rc{rc}.jpg")

            if not os.path.isfile(rel_path):
                try:
                    ir = requests.get(url, headers=API_HEADERS, timeout=45)
                    ir.raise_for_status()
                    with open(rel_path, "wb") as f:
                        f.write(ir.content)
                    downloaded += 1
                except requests.RequestException:
                    continue

            new_rows.append(
                {
                    "path": rel_path,
                    "station_id": sid,
                    "region": "Auto",
                    "road_condition": rc,
                    "preset_id": preset_id,
                    "timestamp": t,
                }
            )

        if new_rows:
            n = merge_image_index(new_rows)
            added_total += downloaded
            print(f"  downloaded={downloaded}, indexed_rows_now={n}")
        else:
            print("  No matched rows added.")

    final_rows = current_image_rows()
    print(f"\nDone. image_index rows: {final_rows} (added approx {final_rows - start_rows}).")
    if final_rows < args.target_images:
        print("Target not reached yet. Re-run with higher --max-stations.")


if __name__ == "__main__":
    main()
