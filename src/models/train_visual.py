"""
Fine-tune pretrained ResNet-18 on JPEGs listed in data/processed/image_index.csv.
Uses Apple Silicon GPU (MPS) when available, otherwise CPU — no cloud required.
Run from project root: python src/models/train_visual.py
"""
import os
import sys

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.config import IMAGE_INDEX_PATH
from src.models.visual_model import get_visual_model

NUM_CLASSES = 6
MODEL_OUT = "models/visual_model.pth"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def pick_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RoadImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        path = row["path"]
        if not os.path.isabs(path):
            path = os.path.join(PROJECT_ROOT, path)
        img = Image.open(path).convert("RGB")
        label = int(row["road_condition"]) - 1
        return self.transform(img), label


def train_visual(
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 1e-4,
    model_path: str = MODEL_OUT,
):
    print("Starting visual training...")
    if not os.path.isfile(IMAGE_INDEX_PATH):
        print(f"No {IMAGE_INDEX_PATH}. Run: python src/data/ingest_images.py (repeat over days).")
        return

    print("Loading image index...")
    df = pd.read_csv(IMAGE_INDEX_PATH)
    df = df.dropna(subset=["path", "road_condition"])
    df["road_condition"] = df["road_condition"].astype(int)
    df = df[(df["road_condition"] >= 1) & (df["road_condition"] <= NUM_CLASSES)]

    print(f"Checking {len(df)} images on disk...")
    ok = []
    for i, row in df.iterrows():
        if i > 0 and i % 100 == 0:
            print(f"  ...checked {i} images")
        p = row["path"]
        if not os.path.isabs(p):
            p = os.path.join(PROJECT_ROOT, p)
        if os.path.isfile(p):
            ok.append(row)
    df = pd.DataFrame(ok)
    print(f"Found {len(df)} valid images.")
    if len(df) < 8:
        print(f"Need at least 8 images on disk; have {len(df)}. Ingest more: python src/data/ingest_images.py")
        return

    device = pick_device()
    print(f"Device: {device}")

    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    strat = None
    vc = df["road_condition"].value_counts()
    if vc.min() >= 2:
        strat = df["road_condition"]
    try:
        tr, te = train_test_split(
            df, test_size=0.2, random_state=42, stratify=strat
        )
    except ValueError:
        tr, te = train_test_split(df, test_size=0.2, random_state=42)

    train_ds = RoadImageDataset(tr, train_tf)
    test_ds = RoadImageDataset(te, eval_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = get_visual_model(num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        print(f"Epoch {ep}/{epochs}  train_loss={total / max(n, 1):.4f}")

    model.eval()
    all_y, all_p = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy()
            all_p.extend(pred)
            all_y.extend(y.numpy())

    print(f"Test accuracy: {accuracy_score(all_y, all_p):.3f}")
    print(classification_report(all_y, all_p, zero_division=0))

    labels = list(range(1, NUM_CLASSES + 1))
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_classes": NUM_CLASSES,
            "road_condition_labels": labels,
        },
        model_path,
    )
    print(f"Saved {model_path}")


if __name__ == "__main__":
    train_visual()
