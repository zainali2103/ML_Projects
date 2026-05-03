# Figure 3 — Sensor pipeline flow

**File:** `sensor_pipeline_figure3.drawio`

## Open in diagrams.net

**File → Open from → Device** → select this file → export PDF/PNG for the thesis.

If an older file showed `d.setId is not a function`, re-download this version: it uses numeric cell IDs, no XML comments, and ASCII labels for compatibility with diagrams.net.

## What it shows (simplified overview)

1. **Digitraffic** weather API  
2. **Scripts** (listed in one box): ingestion, backfill, preprocessing, live collector  
3. **Raw JSON** under `data/raw/`  
4. **`dataset.py`** → merged **`sensor_data.csv`**  
5. **`train_sensor.py`**

For full technical detail (sensor IDs, dedupe rules), see `src/data/dataset.py` and the thesis text.

Align with `src/data/dataset.py`, `ingestion.py`, and `backfill_history.py`.
