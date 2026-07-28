"""Calibra umbrales por clase usando SOLO validation.

Busca el umbral de confianza mínimo que alcanza la precisión objetivo para cada
clase cuando esa clase es la predicción top-1. Evita usar test para ajustar la
inferencia y reduce falsos positivos como SUV -> pickup.
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    BATCH_SIZE,
    MAX_CLASS_THRESHOLD,
    MIN_CALIBRATION_PREDICTIONS,
    MIN_CLASS_THRESHOLD,
    MODEL_DIR,
    PROCESSED_DIR,
    TARGET_CLASS_PRECISION,
    THRESHOLD_STEP,
)
from data import make_loaders
from model import build_model


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    checkpoint = torch.load(
        MODEL_DIR / "vehicle_classifier_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    class_names = checkpoint["class_names"]
    _, val_ds, _, _, val_loader, _ = make_loaders(
        PROCESSED_DIR,
        batch_size=BATCH_SIZE,
    )
    if val_ds.classes != class_names:
        raise RuntimeError("Las clases de validation no coinciden con el checkpoint")

    device = get_device()
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    all_probs = []
    all_labels = []
    with torch.no_grad():
        for images, labels in val_loader:
            probs = F.softmax(model(images.to(device)), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)

    thresholds = {}
    print(f"Objetivo de precision por clase: {TARGET_CLASS_PRECISION:.0%}\n")

    grid = np.arange(
        MIN_CLASS_THRESHOLD,
        MAX_CLASS_THRESHOLD + 1e-9,
        THRESHOLD_STEP,
    )

    for class_idx, class_name in enumerate(class_names):
        best_threshold = MIN_CLASS_THRESHOLD
        found = False
        best_precision = 0.0
        best_count = 0

        for threshold in grid:
            mask = (predicted == class_idx) & (confidence >= threshold)
            count = int(mask.sum())
            if count < MIN_CALIBRATION_PREDICTIONS:
                continue
            precision = float((labels[mask] == class_idx).mean())
            if precision > best_precision:
                best_precision = precision
                best_count = count
            if precision >= TARGET_CLASS_PRECISION:
                best_threshold = float(round(threshold, 2))
                found = True
                best_precision = precision
                best_count = count
                break

        # Si no alcanza el objetivo, dejamos el mínimo global. El margen y EMA
        # siguen aportando control; no queremos un threshold extremo sin datos.
        thresholds[class_name] = best_threshold
        status = "OK" if found else "sin objetivo; fallback"
        print(
            f"{class_name:7s}: threshold={best_threshold:.2f} | "
            f"precision={best_precision:.3f} | n={best_count} | {status}"
        )

    output = MODEL_DIR / "thresholds.json"
    with output.open("w", encoding="utf-8") as file:
        json.dump(thresholds, file, indent=2)

    print(f"\nGuardado: {output}")


if __name__ == "__main__":
    main()
