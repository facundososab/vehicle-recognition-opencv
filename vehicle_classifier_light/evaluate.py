import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from config import MODEL_DIR, PROCESSED_DIR
from data import make_loaders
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
    checkpoint_path = MODEL_DIR / "vehicle_classifier_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]

    _, _, test_ds, _, _, test_loader = make_loaders(PROCESSED_DIR)
    if test_ds.classes != class_names:
        raise RuntimeError(
            f"Clases del checkpoint {class_names} != clases del test {test_ds.classes}"
        )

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
