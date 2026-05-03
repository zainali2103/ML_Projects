"""Fetch live JPEG from Digitraffic weather camera preset."""
import json
import os
from typing import Optional

import requests

from src.config import API_HEADERS, CAMERA_MAP_PATH, WEATHERCAM_IMAGE_BASE


def load_preset_for_station(station_id: int) -> Optional[str]:
    if not os.path.isfile(CAMERA_MAP_PATH):
        return None
    with open(CAMERA_MAP_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)
    entry = m.get(str(station_id))
    if not entry:
        return None
    return entry.get("preset_id")


def fetch_preset_jpeg(preset_id: str, timeout: float = 45) -> Optional[bytes]:
    url = f"{WEATHERCAM_IMAGE_BASE}/{preset_id}.jpg"
    try:
        r = requests.get(url, headers=API_HEADERS, timeout=timeout)
        if r.status_code != 200:
            return None
        return r.content
    except requests.RequestException:
        return None
