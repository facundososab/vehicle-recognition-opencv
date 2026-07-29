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
from data import make_loaders
from model import build_model


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def main():
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, _, train_loader, val_loader, _ = make_loaders(
        PROCESSED_DIR,
        batch_size=BATCH_SIZE,
    )
    class_names = train_ds.classes

    device = get_device()
    print(f"Device: {device}")
    print(f"Clases ({len(class_names)}): {class_names}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = build_model(len(class_names), pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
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
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device
        )
        scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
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
