import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    BATCH_SIZE,
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODEL_DIR,
    PROCESSED_DIR,
    SEED,
    WEIGHT_DECAY,
)
from data import ensure_dataset_ready, make_loaders
from model import build_model

# Mixup alpha: 0.3 es un valor conservador que suaviza fronteras car/SUV/pickup
# sin degradar la precisión en ejemplos fáciles. Valores más altos (0.4–0.5)
# aumentan la regularización pero pueden ralentizar la convergencia.
MIXUP_ALPHA = 0.3


def get_device():
    if torch.backends.mps.is_available():
        print("MPS (Apple Silicon) disponible, usando GPU.")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("CUDA disponible, usando GPU.")
        print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
        return torch.device("cuda")
    print("No hay GPU disponible, usando CPU.")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(dataset, num_classes: int, device: torch.device) -> torch.Tensor:
    """Calcula pesos de clase inversos a la frecuencia para CrossEntropyLoss.

    Para clases perfectamente balanceadas los pesos son todos iguales.
    Si hay desequilibrio residual (p.ej. van tiene más muestras que car),
    los pesos compensan automáticamente sin necesidad de ajuste manual.
    """
    counts = torch.zeros(num_classes)
    for _, label in dataset:
        counts[label] += 1

    # Peso = N_total / (num_classes * count_i). Normalizado para que sumen num_classes.
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights.to(device)


def run_train_epoch(model, loader, criterion, device, optimizer):
    """Época de entrenamiento con soporte para labels suaves (Mixup).

    Cuando Mixup está activo, los labels son tensores flotantes (distribuciones
    de probabilidad) en vez de índices enteros. CrossEntropyLoss de PyTorch ≥ 2.0
    acepta ambos formatos automáticamente.

    La accuracy reportada durante training con Mixup es aproximada (se usa
    argmax del label mezclado como ground truth), pero el val_acc sí es exacto
    porque val/test nunca usan Mixup.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.enable_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * images.size(0)

            # Para accuracy: si labels es 2D (Mixup) usamos argmax como proxy
            if labels.dim() == 2:
                hard_labels = labels.argmax(dim=1)
            else:
                hard_labels = labels
            correct += (logits.argmax(dim=1) == hard_labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def run_val_epoch(model, loader, criterion, device, num_classes: int):
    """Época de validación con accuracy total y por clase.

    Val/test nunca usan Mixup — las labels siempre son índices enteros,
    y la accuracy es exacta y comparable entre runs.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    class_correct = torch.zeros(num_classes)
    class_total = torch.zeros(num_classes)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            # Val nunca tiene labels 2D, pero convertimos por seguridad
            if labels.dim() == 2:
                labels = labels.argmax(dim=1)

            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            for c in range(num_classes):
                mask = labels == c
                class_correct[c] += (preds[mask] == c).sum().item()
                class_total[c] += mask.sum().item()

    per_class_acc = {
        c: float(class_correct[c] / class_total[c]) if class_total[c] > 0 else 0.0
        for c in range(num_classes)
    }
    return total_loss / total, correct / total, per_class_acc


def main():
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-flight: verifica que data/processed tenga train/val/test con
    # imágenes ANTES de construir cualquier ImageFolder/DataLoader (evita el
    # FileNotFoundError [WinError 3] crudo cuando falta el dataset).
    ensure_dataset_ready(PROCESSED_DIR)

    train_ds, val_ds, _, train_loader, val_loader, _ = make_loaders(
        PROCESSED_DIR,
        batch_size=BATCH_SIZE,
        mixup_alpha=MIXUP_ALPHA,
    )
    class_names = train_ds.classes
    num_classes = len(class_names)

    device = get_device()
    print(f"Device: {device}")
    print(f"Clases ({num_classes}): {class_names}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    print(f"Mixup alpha: {MIXUP_ALPHA}")

    model = build_model(num_classes, pretrained=True).to(device)

    # Class weights: penaliza más los errores sobre clases con menos muestras.
    # Reduce el bias hacia la clase mayoritaria (o la más "fácil" de predecir).
    class_weights = compute_class_weights(train_ds, num_classes, device)
    print(f"Class weights: { {name: f'{w:.3f}' for name, w in zip(class_names, class_weights.cpu())} }")

    # IMPORTANTE: cuando se usa Mixup, las labels son distribuciones suaves.
    # CrossEntropyLoss de PyTorch ≥ 2.0 acepta tanto índices (int) como
    # distribuciones (float tensor), así que funciona con y sin Mixup.
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING,
    )
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0
    best_path = MODEL_DIR / "vehicle_classifier_best.pt"
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc = run_train_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc, per_class_acc = run_val_epoch(
            model, val_loader, criterion, device, num_classes
        )
        scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]

        # Log de accuracy por clase: permite detectar bias (van, suv, etc.)
        # sin tener que correr evaluate.py después de cada época.
        per_class_str = " | ".join(
            f"{class_names[c]} {per_class_acc[c]:.0%}"
            for c in range(num_classes)
        )

        history.append({
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_per_class_acc": {class_names[c]: per_class_acc[c] for c in range(num_classes)},
        })

        improved = val_loss < (best_val_loss - EARLY_STOPPING_MIN_DELTA)
        marker = ""

        if improved:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch": epoch,
            }, best_path)
            marker = "  <-- mejor val_loss"
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"lr {lr:.2e} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
            f"val loss {val_loss:.4f} acc {val_acc:.2%}{marker}"
        )
        print(f"  Per-class val acc: {per_class_str}")

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping: {EARLY_STOPPING_PATIENCE} épocas sin "
                "mejora suficiente de val_loss."
            )
            break

    with open(MODEL_DIR / "history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    print(f"\nMejor modelo: {best_path}")
    print(f"Mejor val_loss: {best_val_loss:.4f}")
    print(f"Validation accuracy en ese checkpoint: {best_val_acc:.2%}")


if __name__ == "__main__":
    main()
