# Configuration settings
import os

# Digitraffic API Endpoints
DIGITRAFFIC_BASE_URL = "https://tie.digitraffic.fi/api/weather/v1"
WEATHERCAM_STATIONS_URL = "https://tie.digitraffic.fi/api/weathercam/v1/stations"
# Preset image: https://weathercam.digitraffic.fi/{presetId}.jpg
WEATHERCAM_IMAGE_BASE = "https://weathercam.digitraffic.fi"

API_HEADERS = {"Digitraffic-User": "multimodal-road-prediction"}

# Data Paths
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
WEATHERCAM_CACHE_PATH = os.path.join(RAW_DATA_DIR, "weathercam_stations.json")
CAMERA_MAP_PATH = os.path.join(PROCESSED_DATA_DIR, "station_camera_preset.json")
IMAGE_RAW_DIR = "data/images/raw"
IMAGE_INDEX_PATH = os.path.join(PROCESSED_DATA_DIR, "image_index.csv")

# Model Parameters
PREDICTION_HORIZON_MINUTES = 30

# Selected Stations (3 per region) - NOW WITH NAMES
STATIONS = {
    "Helsinki": {
        1002: "Kehä III / Vantaa",
        1034: "Porvoonväylä / Sipoo",
        1045: "Länsiväylä / Espoo"
    },
    "Jyväskylä": {
        9014: "Jyväskylä Rantaväylä",
        9021: "Laukaa vt 9",
        9019: "Muurame vt 9"
    },
    "Oulu": {
        12059: "Oulu vt 4 / Haukipudas",
        12026: "Kempele vt 4",
        12019: "Liminka vt 8"
    },
    "Rovaniemi": {
        14034: "Rovaniemi vt 4 / Napapiiri",
        14068: "Sodankylä vt 4",
        19933: "Rovaniemi Airport Road"
    }
}
