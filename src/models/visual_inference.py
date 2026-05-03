"""
Load trained ResNet checkpoint and run inference on PIL images (bytes or Image).
Used by Streamlit and predict_visual CLI.
"""
import os
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.models.visual_model import get_visual_model

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_VISUAL_PATH = os.path.join(_PROJECT_ROOT, "models", "visual_model.pth")


def pick_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_checkpoint(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class VisualModelBundle:
    """Holds loaded CNN + preprocess; None if file missing."""

    def __init__(self, model: torch.nn.Module, device: torch.device, num_classes: int):
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self._tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @classmethod
    def try_load(cls, model_path: Optional[str] = None) -> Optional["VisualModelBundle"]:
        path = model_path or DEFAULT_VISUAL_PATH
        if not os.path.isabs(path):
            path = os.path.join(_PROJECT_ROOT, path)
        if not os.path.isfile(path):
            return None
        ckpt = _load_checkpoint(path)
        n_cls = int(ckpt.get("num_classes", 6))
        model = get_visual_model(num_classes=n_cls, pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        device = pick_device()
        model.to(device)
        model.eval()
        return cls(model, device, n_cls)

    def predict_pil(self, img: Image.Image) -> Tuple[int, np.ndarray]:
        self.model.eval()
        x = self._tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
        code = int(prob.argmax()) + 1
        return code, prob

    def predict_bytes(self, jpeg_bytes: bytes) -> Tuple[int, np.ndarray]:
        import io

        img = Image.open(io.BytesIO(jpeg_bytes))
        return self.predict_pil(img)
