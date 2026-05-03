"""
Map each RWS station_id to nearest Digitraffic weather camera preset.
Images: https://weathercam.digitraffic.fi/{presetId}.jpg
"""
import json
import math
import os
import sys
import time

import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import (
    API_HEADERS,
    CAMERA_MAP_PATH,
    DIGITRAFFIC_BASE_URL,
    STATIONS,
    WEATHERCAM_CACHE_PATH,
    WEATHERCAM_STATIONS_URL,
)

CACHE_MAX_AGE_SEC = 7 * 24 * 3600


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371.0
    p = math.pi / 180.0
    a = (
        0.5
        - math.cos((lat2 - lat1) * p) / 2
        + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lon2 - lon1) * p)) / 2
    )
    return 2 * r * math.asin(math.sqrt(a))


def _load_weathercam_features():
    print("Loading weathercam features...")
    os.makedirs(os.path.dirname(WEATHERCAM_CACHE_PATH), exist_ok=True)
    if os.path.isfile(WEATHERCAM_CACHE_PATH):
        age = time.time() - os.path.getmtime(WEATHERCAM_CACHE_PATH)
        if age < CACHE_MAX_AGE_SEC:
            print("Using cached weathercam features.")
            with open(WEATHERCAM_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)["features"]

    print("Fetching weathercam features from API...")
    r = requests.get(WEATHERCAM_STATIONS_URL, headers=API_HEADERS, timeout=120)
    r.raise_for_status()
    data = r.json()
    with open(WEATHERCAM_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data["features"]


def _camera_candidates(features):
    out = []
    for f in features:
        lon, lat = f["geometry"]["coordinates"][:2]
        presets = [
            p["id"]
            for p in f["properties"].get("presets", [])
            if p.get("inCollection")
        ]
        if not presets:
            continue
        out.append(
            {
                "camera_id": f["properties"]["id"],
                "lon": lon,
                "lat": lat,
                "preset_id": presets[0],
            }
        )
    return out


def _station_coords(station_id: int):
    url = f"{DIGITRAFFIC_BASE_URL}/stations/{station_id}"
    r = requests.get(url, headers=API_HEADERS, timeout=60)
    r.raise_for_status()
    geom = r.json().get("geometry") or {}
    coords = geom.get("coordinates") or []
    if len(coords) < 2:
        return None
    return float(coords[0]), float(coords[1])


def build_station_camera_map(force_refresh_cache: bool = False) -> dict:
    if force_refresh_cache and os.path.isfile(WEATHERCAM_CACHE_PATH):
        os.remove(WEATHERCAM_CACHE_PATH)

    features = _load_weathercam_features()
    cams = _camera_candidates(features)
    if not cams:
        raise RuntimeError("No weather cameras with active presets found.")

    station_ids = []
    for _region, stations in STATIONS.items():
        station_ids.extend(stations.keys())

    mapping = {}
    for sid in sorted(station_ids):
        coords = _station_coords(sid)
        if not coords:
            continue
        lon, lat = coords
        best = min(cams, key=lambda c: _haversine_km(lon, lat, c["lon"], c["lat"]))
        d = _haversine_km(lon, lat, best["lon"], best["lat"])
        mapping[str(sid)] = {
            "preset_id": best["preset_id"],
            "camera_station_id": best["camera_id"],
            "distance_km": round(d, 2),
        }

    os.makedirs(os.path.dirname(CAMERA_MAP_PATH), exist_ok=True)
    with open(CAMERA_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    return mapping


def load_station_camera_map() -> dict:
    print("Loading camera map...")
    if not os.path.isfile(CAMERA_MAP_PATH):
        print("Building camera map...")
        return build_station_camera_map()
    with open(CAMERA_MAP_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)
        print(f"Loaded camera map with {len(m)} stations.")
        return m


if __name__ == "__main__":
    m = build_station_camera_map()
    print(f"Wrote {CAMERA_MAP_PATH} ({len(m)} stations)")
    for k, v in sorted(m.items(), key=lambda x: int(x[0])):
        print(f"  {k}: preset {v['preset_id']} (~{v['distance_km']} km)")
