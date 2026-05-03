"""
Load trained visual model and print predicted road_condition (1–6) for one JPEG.
  python src/models/predict_visual.py path/to/image.jpg
"""
import argparse
import os
import sys

from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.models.visual_inference import VisualModelBundle

MODEL_PATH = "models/visual_model.pth"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def predict_one(image_path: str, model_path: str = MODEL_PATH):
    path = image_path if os.path.isabs(image_path) else os.path.join(PROJECT_ROOT, image_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    bundle = VisualModelBundle.try_load(model_path)
    if bundle is None:
        raise FileNotFoundError(f"Train first: {model_path}")
    img = Image.open(path).convert("RGB")
    return bundle.predict_pil(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="Path to .jpg / .png")
    ap.add_argument("--model", default=MODEL_PATH)
    args = ap.parse_args()
    code, prob = predict_one(args.image, args.model)
    names = {1: "Dry", 2: "Moist", 3: "Wet", 4: "Slush", 5: "Snow", 6: "Ice"}
    print(f"Predicted road_condition: {code} ({names.get(code, '?')})")
    print("Class probabilities (1–6):", " ".join(f"{p:.3f}" for p in prob))


if __name__ == "__main__":
    main()
