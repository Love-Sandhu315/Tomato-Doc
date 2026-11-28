"""
cnn_inference.py
================
Loads the trained EfficientNetV2-S model and runs inference
on a PIL image. Used by app.py.
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms, models
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# PlantVillage tomato class names (must match training order)
# ─────────────────────────────────────────────────────────────────
CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Human-readable short names (displayed in UI + passed to RAG)
SHORT_NAMES = {
    "Tomato___Bacterial_spot":                        "Bacterial Spot",
    "Tomato___Early_blight":                          "Early Blight",
    "Tomato___Late_blight":                           "Late Blight",
    "Tomato___Leaf_Mold":                             "Leaf Mold",
    "Tomato___Septoria_leaf_spot":                    "Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite":  "Spider Mites",
    "Tomato___Target_Spot":                           "Target Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":         "Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus":                   "Tomato Mosaic Virus",
    "Tomato___healthy":                               "Healthy",
}

DISEASE_SEVERITY = {
    "Bacterial Spot":         ("High",      "#f97316"),
    "Early Blight":           ("Medium",    "#eab308"),
    "Late Blight":            ("Very High", "#ef4444"),
    "Leaf Mold":              ("Medium",    "#eab308"),
    "Septoria Leaf Spot":     ("Medium",    "#eab308"),
    "Spider Mites":           ("Medium",    "#eab308"),
    "Target Spot":            ("Medium",    "#eab308"),
    "Yellow Leaf Curl Virus": ("Very High", "#ef4444"),
    "Tomato Mosaic Virus":    ("High",      "#f97316"),
    "Healthy":                ("None",      "#22c55e"),
}

IMG_SIZE = 224
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────
# TRANSFORMS  (must match val_tf from training)
# ─────────────────────────────────────────────────────────────────
INFER_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────────────────────────
def load_model(model_path: str) -> nn.Module:
    """Load trained EfficientNetV2-S from .pth file."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")

    num_classes = len(CLASSES)
    model = models.efficientnet_v2_s(weights=None)
    in_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_feats, 512),
        nn.SiLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )

    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    return model


# ─────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────
def predict(model: nn.Module, pil_image: Image.Image) -> dict:
    """
    Run inference on a PIL image.

    Returns:
        {
          "class":       raw class string,
          "label":       human readable name,
          "confidence":  float (0-1),
          "severity":    severity string,
          "sev_color":   hex color,
          "probs":       {label: prob} dict sorted by prob desc,
          "top5":        list of (label, prob) top 5,
        }
    """
    img_tensor = INFER_TF(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(img_tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    idx        = int(probs.argmax())
    pred_class = CLASSES[idx]
    label      = SHORT_NAMES[pred_class]
    confidence = float(probs[idx])
    severity, sev_color = DISEASE_SEVERITY.get(label, ("Unknown", "#94a3b8"))

    # All probs as {short_name: prob}
    prob_dict = {SHORT_NAMES[CLASSES[i]]: float(probs[i])
                 for i in range(len(CLASSES))}
    prob_dict_sorted = dict(sorted(prob_dict.items(),
                                   key=lambda x: x[1], reverse=True))

    top5 = list(prob_dict_sorted.items())[:5]

    return {
        "class":      pred_class,
        "label":      label,
        "confidence": confidence,
        "severity":   severity,
        "sev_color":  sev_color,
        "probs":      prob_dict_sorted,
        "top5":       top5,
    }
