# Multimodal Road Surface Condition Prediction

A multimodal machine-learning system that classifies the surface condition of Finnish roads (dry, moist, wet, slush, snow, ice) by combining live **weather-sensor data** with **roadside camera imagery**, served through an interactive Streamlit dashboard.

Built on open data from [Digitraffic](https://www.digitraffic.fi/en/), the real-time traffic API of the Finnish Transport Infrastructure Agency.

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

---

## Overview

Winter road safety depends on knowing the surface state, not just the air temperature. This project predicts the road-surface condition at selected stations across Finland by fusing two independent signals:

- **Sensor model** - a Random Forest trained on eight weather measurements (air and road temperature, dew point, humidity, wind, precipitation, visibility).
- **Vision model** - a fine-tuned ResNet-18 CNN that reads the live weather-camera image at the nearest preset to each station.

The two class-probability distributions are combined by **late fusion** (a weighted average), and the result is mapped to a plain-language safety recommendation. The dashboard also offers a short-horizon view (+30 / +60 min) that projects the temperature trend forward and re-runs the classifier.

### Road condition classes

The system predicts the RWS road-condition code (sensor `167`):

| Code | Condition | Risk |
|------|-----------|------|
| 1 | Dry    | Safe |
| 2 | Moist  | Safe |
| 3 | Wet    | Caution |
| 4 | Slush  | High |
| 5 | Snow   | High |
| 6 | Ice    | Extreme |

### Monitored regions

Twelve stations across four regions: **Helsinki**, **Jyväskylä**, **Oulu**, and **Rovaniemi** (three stations each, defined in `src/config.py`).

---

## Architecture

```mermaid
flowchart LR
    A[Digitraffic Weather API] -->|sensor JSON| B[Sensor pipeline]
    A2[Digitraffic Weathercam API] -->|JPEG| C[Image pipeline]
    B --> D[Random Forest<br/>8 weather features]
    C --> E[ResNet-18<br/>fine-tuned CNN]
    D -->|P_sensor 1-6| F[Late fusion<br/>weighted average]
    E -->|P_image 1-6| F
    F --> G[Predicted condition<br/>+ safety advice]
    G --> H[Streamlit dashboard]
```

See `docs/` for the detailed architecture and sensor-pipeline diagrams (`.drawio`).

---

## Project structure

```
Multi_Model_Road_Prediction_ML_Project/
├── app.py                     # Streamlit dashboard (entry point)
├── requirements.txt
├── SETUP_GUIDE.md             # Full cross-platform install guide
├── commands.txt               # Quick command reference
│
├── src/
│   ├── config.py              # API endpoints, data paths, station list
│   ├── data/
│   │   ├── ingestion.py       # Fetch sensor JSON, append to sensor_data.csv
│   │   ├── dataset.py         # Sensor-id -> feature mapping, dataset merge/dedup
│   │   ├── preprocessing.py   # Rebuild dataset from raw JSON snapshots
│   │   ├── camera_map.py      # Map each station to nearest weathercam preset
│   │   ├── camera_fetch.py    # Download a live preset JPEG
│   │   ├── ingest_images.py   # Download + label camera images (RWS code)
│   │   ├── live_data_collector.py  # Continuous sensor + image collection loop
│   │   └── backfill_*.py      # Historical backfill utilities
│   ├── models/
│   │   ├── train_sensor.py    # Train Random Forest -> models/sensor_model.pkl
│   │   ├── train_visual.py    # Fine-tune ResNet-18 -> models/visual_model.pth
│   │   ├── visual_model.py    # ResNet-18 architecture factory
│   │   ├── visual_inference.py# Load checkpoint, run CNN inference
│   │   ├── predict_visual.py  # CLI: predict one image
│   │   └── fusion.py          # Late-fusion of sensor + image probabilities
│   └── visualization/
│       └── export_figure*.py  # Confusion matrix + comparison figures
│
├── docs/                      # Architecture diagrams, exported figures
└── data/ , models/            # Generated locally (gitignored)
```

> **Note:** `data/` and `models/` are excluded from version control (see `.gitignore`). A fresh clone contains code only; you collect data and train the models locally, or restore them from a shared bundle.

---

## Getting started

### 1. Prerequisites

- Python 3.10 to 3.12 (64-bit)
- Network access (for `pip` and the Digitraffic APIs)

A full cross-platform walkthrough (Conda, venv, Windows/macOS/Linux, troubleshooting) is in **[SETUP_GUIDE.md](SETUP_GUIDE.md)**.

### 2. Install

```bash
git clone https://github.com/zainali2103/Multi_Model_Road_Prediction_ML_Project.git
cd Multi_Model_Road_Prediction_ML_Project

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Prepare data (first run only)

```bash
# Map each station to its nearest camera preset
python -m src.data.camera_map

# Collect live sensor data and labelled camera images
# (runs on a loop; Ctrl+C to stop, or set a target image count)
python src/data/live_data_collector.py --target-images 3000
```

Collection runs every 10 minutes by default. Because the dangerous conditions (slush, snow, ice) are rare, plan to collect across varied weather to get a usable class balance.

### 4. Train the models

```bash
python src/models/train_sensor.py      # -> models/sensor_model.pkl
python src/models/train_visual.py       # -> models/visual_model.pth
```

### 5. Run the dashboard

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

---

## How it works

**Sensor model.** `train_sensor.py` fits a `RandomForestClassifier` on eight weather features from `data/processed/sensor_data.csv`, targeting the road-condition code. At inference, `fusion.rf_proba_vector_6` maps the forest output onto a fixed length-6 probability vector, so classes the forest never saw during training are handled correctly.

**Vision model.** `train_visual.py` fine-tunes an ImageNet-pretrained ResNet-18 (`visual_model.py`) on camera JPEGs indexed in `image_index.csv`, each labelled with the concurrent RWS condition code. Training uses light augmentation, a stratified split with a fallback for sparse classes, and GPU (Apple MPS) when available.

**Fusion.** `fusion.fuse_probabilities` takes a weighted average of the sensor and image probability vectors; the dashboard slider controls the sensor-to-camera weight. If the camera image or CNN is unavailable, the system degrades gracefully to sensor-only.

**Short-horizon view.** For the +30 / +60 min settings, the app projects air and road temperature forward using their rate-of-change sensors and re-runs the classifier on the projected values.

---

## Configuration

All endpoints, data paths, and the monitored station list live in `src/config.py`. The Digitraffic APIs require a `Digitraffic-User` identification header, which is set there. No API key is needed.

---

## Known limitations

A few things to be aware of when reading results or extending the project:

- **Evaluation split.** The data is a time series sampled every 10 minutes, so a plain random train/test split places near-identical neighbouring samples in both sets and overstates accuracy. A temporal split (train on earlier dates, test on later) gives a more honest estimate.
- **Class imbalance.** Dry and moist dominate; the rare winter classes are the most safety-critical. Report macro-F1 and per-class recall alongside accuracy, and consider class weighting.
- **Label noise in imagery.** Each camera image is labelled by the nearest station's point sensor, and the nearest camera may not frame exactly the same stretch of road, so some image labels are approximate.
- **Horizon projection.** The +30/+60 min view extrapolates temperature only; it is a short projection on top of a nowcast, not a model trained on future targets.

---

## Tech stack

Python, PyTorch, torchvision, scikit-learn, pandas, NumPy, Streamlit, Plotly, Pillow, requests.

---

## Data source and attribution

Weather and camera data from **[Digitraffic](https://www.digitraffic.fi/en/)** (Fintraffic / Finnish Transport Infrastructure Agency), used under their open-data terms. This project is independent and not affiliated with Fintraffic.

---

## Author

**Ali Zain** - Data Analyst and Data Scientist
GitHub: [@zainali2103](https://github.com/zainali2103)

---

## License

No license file is currently included. Add one (for example MIT) if you want others to reuse the code.
