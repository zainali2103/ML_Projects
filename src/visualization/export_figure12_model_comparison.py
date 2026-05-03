"""
Figure 12 — Model comparison (sensor RF vs image CNN on held-out test splits).

- Sensor: same as train_sensor.py — sensor_data.csv, 70/30, random_state=42,
  features as in train_sensor; loads models/sensor_model.pkl (or fits temp RF).
- CNN: same as train_visual.py — image_index.csv, 80/20, random_state=42;
  loads models/visual_model.pth.

Note: modalities use different samples and split ratios; the chart compares
each model’s test performance under its training protocol, not a joint dataset.

Output: docs/figure12_model_comparison.png

Run from project root:
  python src/visualization/export_figure12_model_comparison.py
"""
import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import IMAGE_INDEX_PATH
from src.data.dataset import DATASET_PATH
from src.models.visual_model import get_visual_model

FEATURE_COLS = [
    "air_temp",
    "road_temp",
    "dew_point",
    "humidity",
    "wind_speed",
    "wind_direction",
    "precipitation_intensity",
    "visibility",
]
TARGET = "road_condition"
LABELS_16 = [1, 2, 3, 4, 5, 6]
NUM_CLASSES = 6
SENSOR_MODEL = "models/sensor_model.pkl"
VISUAL_MODEL = "models/visual_model.pth"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_PATH = os.path.join(ROOT, "docs", "figure12_model_comparison.png")


class _EvalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        path = row["path"]
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)
        img = Image.open(path).convert("RGB")
        label = int(row["road_condition"]) - 1
        return self.transform(img), label


def _pick_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sensor_metrics():
    if not os.path.isfile(DATASET_PATH):
        return None, None
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=FEATURE_COLS + [TARGET])
    df = df[df[TARGET].isin(LABELS_16)]
    if df.empty:
        return None, None
    X = df[FEATURE_COLS]
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    path = os.path.join(ROOT, SENSOR_MODEL)
    if os.path.isfile(path):
        model = joblib.load(path)
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro = f1_score(y_test, y_pred, average="macro", zero_division=0, labels=LABELS_16)
    return acc, macro


def cnn_metrics():
    if not os.path.isfile(IMAGE_INDEX_PATH):
        return None, None
    df = pd.read_csv(IMAGE_INDEX_PATH)
    df = df.dropna(subset=["path", "road_condition"])
    df["road_condition"] = df["road_condition"].astype(int)
    df = df[(df["road_condition"] >= 1) & (df["road_condition"] <= NUM_CLASSES)]
    ok = []
    for _, row in df.iterrows():
        p = row["path"]
        if not os.path.isabs(p):
            p = os.path.join(ROOT, p)
        if os.path.isfile(p):
            ok.append(row)
    df = pd.DataFrame(ok)
    if len(df) < 8:
        return None, None

    strat = None
    if df["road_condition"].value_counts().min() >= 2:
        strat = df["road_condition"]
    try:
        _, te = train_test_split(df, test_size=0.2, random_state=42, stratify=strat)
    except ValueError:
        _, te = train_test_split(df, test_size=0.2, random_state=42)

    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    loader = DataLoader(_EvalDataset(te, eval_tf), batch_size=8, shuffle=False, num_workers=0)

    ckpt_path = os.path.join(ROOT, VISUAL_MODEL)
    if not os.path.isfile(ckpt_path):
        return None, None
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    model = get_visual_model(num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    device = _pick_device()
    model = model.to(device)
    model.eval()

    all_y, all_p = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy()
            all_p.extend(pred)
            all_y.extend(y.numpy())

    # Map 0-based preds to 1-6 for F1 with same labels as sensor
    y_true_16 = np.array(all_y) + 1
    y_pred_16 = np.array(all_p) + 1
    acc = accuracy_score(all_y, all_p)
    macro = f1_score(y_true_16, y_pred_16, average="macro", zero_division=0, labels=LABELS_16)
    return acc, macro


def main():
    s_acc, s_f1 = sensor_metrics()
    c_acc, c_f1 = cnn_metrics()

    names = []
    accs = []
    f1s = []
    if s_acc is not None:
        names.append("Random Forest\n(sensors)")
        accs.append(s_acc)
        f1s.append(s_f1)
    else:
        print("Sensor metrics unavailable (missing data or model).")

    if c_acc is not None:
        names.append("ResNet-18\n(images)")
        accs.append(c_acc)
        f1s.append(c_f1)
    else:
        print("CNN metrics unavailable (missing image_index, images, or visual_model.pth).")

    if not names:
        print("Nothing to plot.")
        return

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - w / 2, accs, w, label="Accuracy", color="steelblue")
    ax.bar(x + w / 2, f1s, w, label="Macro-F1", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Test-set comparison (each model’s own train/test protocol)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {OUT_PATH}")
    for n, a, f in zip(names, accs, f1s):
        print(f"  {n.replace(chr(10), ' ')}: acc={a:.3f}, macro-F1={f:.3f}")


if __name__ == "__main__":
    main()
