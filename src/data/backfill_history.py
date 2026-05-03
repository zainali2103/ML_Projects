"""
Load past road weather from Digitraffic history API into the same sensor_data.csv
as ingestion (merge + dedupe). Run once or occasionally to seed the dataset.

  python src/data/backfill_history.py --days 14
"""
import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import DIGITRAFFIC_BASE_URL, STATIONS, PROCESSED_DATA_DIR
from src.data.dataset import merge_into_dataset, DATASET_PATH, FEATURE_COLUMNS

HEADERS = {"Accept-Encoding": "gzip", "Digitraffic-User": "multimodal-road-prediction"}


def iter_station_ids():
    for region, stations in STATIONS.items():
        for sid in stations:
            yield region, sid


def fetch_history_chunk(station_id, start, end):
    url = f"{DIGITRAFFIC_BASE_URL}/stations/{station_id}/data/history"
    params = {
        "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    r = requests.get(url, params=params, headers=HEADERS, timeout=120)
    r.raise_for_status()
    return r.json().get("values") or []


def values_to_dataframe(station_id, region, values):
    if not values:
        return pd.DataFrame()
    df = pd.DataFrame(values)
    if "measuredTime" not in df.columns:
        return pd.DataFrame()
    df["time"] = pd.to_datetime(df["measuredTime"], utc=True)
    df["bucket"] = df["time"].dt.floor("10min")
    df = df[df["id"].isin(FEATURE_COLUMNS.keys())]
    if df.empty:
        return pd.DataFrame()
    wide = (
        df.groupby(["bucket", "id"], as_index=False)["value"]
        .last()
        .pivot(index="bucket", columns="id", values="value")
    )
    wide = wide.rename(columns=FEATURE_COLUMNS)
    wide = wide.sort_index().ffill().bfill().reset_index()
    wide["station_id"] = station_id
    wide["region"] = region
    wide["timestamp"] = wide["bucket"]
    wide = wide.drop(columns=["bucket"], errors="ignore")
    if "road_condition" not in wide.columns:
        return pd.DataFrame()
    wide = wide.dropna(subset=["road_condition"])
    feat = [c for c in FEATURE_COLUMNS.values() if c != "road_condition"]
    for c in feat:
        if c not in wide.columns:
            wide[c] = float("nan")
    wide = wide.dropna(subset=feat, how="all")
    cols = ["station_id", "region", "timestamp"] + list(FEATURE_COLUMNS.values())
    return wide[[c for c in cols if c in wide.columns]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--chunk-days", type=int, default=3)
    args = p.parse_args()

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    all_parts = []

    for region, station_id in iter_station_ids():
        print(f"Station {station_id} ({region})")
        t = start
        while t < end:
            te = min(t + timedelta(days=args.chunk_days), end)
            try:
                vals = fetch_history_chunk(station_id, t, te)
                sub = values_to_dataframe(station_id, region, vals)
                if not sub.empty:
                    all_parts.append(sub)
                    print(f"  {t.date()}–{te.date()}: +{len(sub)} rows")
            except Exception as e:
                print(f"  Error: {e}")
            t = te

    if not all_parts:
        print("No rows fetched.")
        return

    out = pd.concat(all_parts, ignore_index=True)
    n = merge_into_dataset(out)
    print(f"\nMerged into {DATASET_PATH} — {n} rows total.")


if __name__ == "__main__":
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    main()
