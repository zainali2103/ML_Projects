# Figure 1 — System architecture diagram

**File:** `architecture_figure1.drawio`

## How to use

1. Open [diagrams.net](https://app.diagrams.net) (or the Draw.io desktop app).
2. **File → Open from → Device** and select `architecture_figure1.drawio`.
3. Adjust colours, fonts, or layout to match your thesis template (A4 width, university colours, etc.).
4. **File → Export as → PDF** or **PNG** for LaTeX/Word.

## What the diagram shows

- **Digitraffic** road weather API and weather camera API (sources).
- **Python scripts** for ingestion, backfill, camera mapping, and image labelling.
- **Stored data:** raw JSON, `sensor_data.csv`, `image_index.csv`, camera preset map.
- **Models:** Random Forest (sensors), ResNet-18 (images), late fusion.
- **Runtime:** Streamlit `app.py` with live data and fused output.

Align this figure with the narrative in `Thesis_Report.md` (Section 4).
