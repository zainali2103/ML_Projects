"""
Figure 11 — CNN training results (factual evaluation on held-out test split).

Same protocol as train_visual.py: image_index.csv, 80/20 split, random_state=42,
stratify when each class has ≥2 samples. Loads models/visual_model.pth.

Output: docs/figure11_cnn_training_results.png

Run from project root:
  python src/visualization/export_figure11_cnn_training_results.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import IMAGE_INDEX_PATH
from src.models.visual_model import get_visual_model

NUM_CLASSES = 6
MODEL_PATH = "models/visual_model.pth"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_PATH = os.path.join(ROOT, "docs", "figure11_cnn_training_results.png")

CLASS_NAMES = ["Dry", "Moist", "Wet", "Slush", "Snow", "Ice"]
IDX_LABELS = list(range(NUM_CLASSES))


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


def _load_frame():
    if not os.path.isfile(IMAGE_INDEX_PATH):
        print(f"Missing {IMAGE_INDEX_PATH}")
        return None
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
        print(f"Need at least 8 images on disk; have {len(df)}.")
        return None
    return df


def main():
    df = _load_frame()
    if df is None:
        return

    strat = None
    vc = df["road_condition"].value_counts()
    if vc.min() >= 2:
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

    ckpt_path = os.path.join(ROOT, MODEL_PATH)
    if not os.path.isfile(ckpt_path):
        print(f"Missing {ckpt_path}. Run: python src/models/train_visual.py")
        return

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

    acc = accuracy_score(all_y, all_p)
    macro_f1 = f1_score(all_y, all_p, average="macro", zero_division=0)
    report = classification_report(
        all_y, all_p, labels=IDX_LABELS, target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
    per_f1 = [report[c]["f1-score"] for c in CLASS_NAMES]

    cm = confusion_matrix(all_y, all_p, labels=IDX_LABELS)

    fig, (ax_cm, ax_bar) = plt.subplots(1, 2, figsize=(12.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax_cm, cmap="Greens", colorbar=True, values_format="d")
    ax_cm.set_title("ResNet-18 — confusion matrix (test set)")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")

    x = np.arange(len(CLASS_NAMES))
    ax_bar.bar(x, per_f1, color="seagreen", alpha=0.85)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel("F1-score (per class)")
    ax_bar.set_title("Per-class F1 on test set")
    ax_bar.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"CNN evaluation — test accuracy = {acc:.3f}, macro-F1 = {macro_f1:.3f} "
        f"(n_test = {len(te)}, split 80/20, random_state=42)",
        fontsize=11,
        y=1.02,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {OUT_PATH}")
    print(classification_report(all_y, all_p, labels=IDX_LABELS, target_names=CLASS_NAMES, zero_division=0))


if __name__ == "__main__":
    main()
