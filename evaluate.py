import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from config import BATCH_SIZE, MODEL_DIR, PROCESSED_DIR
from data import ensure_dataset_ready, eval_transform
from model import build_model


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def print_top_confusions(matrix: np.ndarray, class_names: list[str], limit: int = 8):
    pairs = []
    for real_idx, real_name in enumerate(class_names):
        for pred_idx, pred_name in enumerate(class_names):
            if real_idx == pred_idx:
                continue
            count = int(matrix[real_idx, pred_idx])
            if count > 0:
                pairs.append((count, real_name, pred_name))

    pairs.sort(reverse=True)
    if pairs:
        print("\nConfusiones principales:")
        for count, real_name, pred_name in pairs[:limit]:
            print(f"  {real_name:8s} -> {pred_name:8s}: {count}")


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa un checkpoint sobre un dataset de test.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODEL_DIR / "vehicle_classifier_best.pt",
        help="Ruta al checkpoint .pt a evaluar.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Directorio con train/val/test. Default: data/processed.",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset:    {args.data_dir}")
    if "epoch" in checkpoint:
        print(f"Época del checkpoint: {checkpoint['epoch']}")
    if "val_acc" in checkpoint:
        print(f"Val accuracy del checkpoint: {checkpoint['val_acc']:.2%}")

    # Loader directo SOLO de test: hace falta evaluación con únicamente el
    # split test presente (AC2). No usamos make_loaders porque construye
    # ImageFolder de train/val/test y torchvision 0.28 lanza FileNotFoundError
    # [WinError 3] si falta train/val, aun con allow_empty=True. Los parámetros
    # replican exactamente los del test_loader de make_loaders.
    ensure_dataset_ready(args.data_dir, splits=("test",))
    test_ds = ImageFolder(args.data_dir / "test", transform=eval_transform())
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        persistent_workers=False,
    )
    if test_ds.classes != class_names:
        raise RuntimeError(
            f"Clases del checkpoint {class_names} != clases del test {test_ds.classes}"
        )

    print(f"Imágenes de test: {len(test_ds)}")

    device = get_device()
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    ))

    matrix = confusion_matrix(y_true, y_pred)
    print("Matriz de confusión (filas=real, columnas=predicción):")
    print(matrix)
    print_top_confusions(matrix, class_names)


if __name__ == "__main__":
    main()

