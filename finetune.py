import argparse
import json
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    BATCH_SIZE, EARLY_STOPPING_MIN_DELTA, EARLY_STOPPING_PATIENCE,
    LABEL_SMOOTHING, WEIGHT_DECAY, SEED, PROCESSED_DIR, CUSTOM_DIR, MODEL_DIR,
    FINETUNE_LR, FINETUNE_MAX_EPOCHS, FINETUNE_FREEZE_BACKBONE_EPOCHS, CUSTOM_WEIGHT
)
from data import CUSTOM_PREP_HINT, ensure_dataset_ready, make_loaders, make_combined_loaders
from model import build_model

def get_device() -> torch.device:
    """Obtiene el dispositivo disponible (MPS, CUDA o CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def set_seed(seed: int) -> None:
    """Configura la semilla para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def compute_class_weights(dataset, num_classes: int, device: torch.device) -> torch.Tensor:
    """Calcula pesos de clase inversos a la frecuencia para CrossEntropyLoss.

    Para clases perfectamente balanceadas los pesos son todos iguales.
    Si hay desequilibrio residual, los pesos compensan automáticamente.
    """
    counts = torch.zeros(num_classes)
    for _, label in dataset:
        counts[label] += 1
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights.to(device)

def run_train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer,
) -> Tuple[float, float]:
    """Entrenamiento con soporte para labels suaves (Mixup)."""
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
            hard_labels = labels.argmax(dim=1) if labels.dim() == 2 else labels
            correct += (logits.argmax(dim=1) == hard_labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total

def run_val_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> Tuple[float, float, dict]:
    """Corre una época de validación y devuelve accuracy por clase."""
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
            if labels.dim() == 2:
                labels = labels.argmax(dim=1)
            logits = model(images)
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

def main() -> None:
    parser = argparse.ArgumentParser(description="Script de fine-tuning para el modelo de reconocimiento de vehículos.")
    parser.add_argument("--checkpoint", type=str, default=str(MODEL_DIR / "vehicle_classifier_best.pt"), help="Ruta al checkpoint del modelo entrenado.")
    parser.add_argument("--lr", type=float, default=FINETUNE_LR, help="Tasa de aprendizaje para fine-tuning.")
    parser.add_argument("--epochs", type=int, default=FINETUNE_MAX_EPOCHS, help="Número máximo de épocas.")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=FINETUNE_FREEZE_BACKBONE_EPOCHS, help="Épocas con el backbone congelado.")
    parser.add_argument("--custom-weight", type=float, default=CUSTOM_WEIGHT, help="Peso para el dataset custom al combinar.")
    parser.add_argument("--custom-only", action="store_true", help="Si se especifica, solo usa el dataset custom.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Tamaño de lote.")
    parser.add_argument("--mixup-alpha", type=float, default=0.3, help="Alpha para Mixup (0=desactivado).")
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    print(f"Usando dispositivo: {device}")

    # Cargar checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: No se encontró el checkpoint en {checkpoint_path}")
        return

    print(f"Cargando checkpoint desde {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint.get('class_names', [])
    num_classes = len(class_names)
    
    if num_classes == 0:
        print("Error: No se encontraron clases en el checkpoint.")
        return

    print(f"Clases detectadas ({num_classes}): {class_names}")

    # Cargar datasets
    if args.custom_only:
        print(f"Usando solo dataset custom desde {CUSTOM_DIR}")
        # Pre-flight con hint del pipeline custom (prepare_custom.py genera data/custom).
        ensure_dataset_ready(CUSTOM_DIR, hint=CUSTOM_PREP_HINT)
        train_ds, val_ds, test_ds, train_loader, val_loader, test_loader = make_loaders(
            CUSTOM_DIR, args.batch_size, mixup_alpha=args.mixup_alpha
        )
    else:
        print(f"Usando datasets combinados: {PROCESSED_DIR} y {CUSTOM_DIR} con peso custom={args.custom_weight}")
        # Pre-flight SOLO de PROCESSED_DIR: CUSTOM_DIR es opcional y conserva
        # el comportamiento AVISO-skip existente en make_combined_loaders.
        ensure_dataset_ready(PROCESSED_DIR)
        train_ds, val_ds, test_ds, train_loader, val_loader, test_loader = make_combined_loaders(
            [PROCESSED_DIR, CUSTOM_DIR],
            args.batch_size,
            args.custom_weight,
            mixup_alpha=args.mixup_alpha,
        )

    print(f"Tamaños de datasets - Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Verificar que los nombres de las clases coincidan
    if hasattr(train_ds, 'classes'):
        ds_classes = train_ds.classes
        if ds_classes != class_names:
            print("Advertencia: Las clases del dataset no coinciden con las del checkpoint.")
            print(f"Clases del dataset: {ds_classes}")
            print(f"Clases del checkpoint: {class_names}")

    # Construir modelo
    model = build_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    # Class weights: reduce bias hacia clases sobrerepresentadas (ej: van).
    class_weights = compute_class_weights(train_ds, num_classes, device)
    print(f"Class weights: { {name: f'{w:.3f}' for name, w in zip(class_names, class_weights.cpu())} }")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING,
    )

    history: list[dict] = []

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_path = MODEL_DIR / "vehicle_classifier_finetuned.pt"
    epochs_no_improve = 0

    optimizer = None
    scheduler = None

    for epoch in range(1, args.epochs + 1):
        # Lógica de congelamiento / descongelamiento
        if epoch <= args.freeze_backbone_epochs:
            if epoch == 1:
                print(f"Congelando backbone por {args.freeze_backbone_epochs} épocas...")
                for name, param in model.named_parameters():
                    if not name.startswith("classifier"):
                        param.requires_grad = False
                    else:
                        param.requires_grad = True
                # Solo pasamos el clasificador al optimizador
                optimizer = optim.AdamW(model.classifier.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-7)
        else:
            if epoch == args.freeze_backbone_epochs + 1:
                print("Descongelando el backbone para fine-tuning completo...")
                for param in model.parameters():
                    param.requires_grad = True
                # Re-crear optimizador con todos los parámetros
                optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-7)

        print(f"\nÉpoca {epoch}/{args.epochs}")
        print("-" * 20)
        
        train_loss, train_acc = run_train_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, per_class_acc = run_val_epoch(
            model, val_loader, criterion, device, num_classes
        )

        if scheduler is not None:
            scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]

        # Log de accuracy por clase para detectar bias.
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
            epochs_no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': class_names,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'epoch': epoch,
            }, best_path)
            marker = "  <-- mejor val_loss"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"lr {lr:.2e} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
            f"val loss {val_loss:.4f} acc {val_acc:.2%}{marker}"
        )
        print(f"  Per-class val acc: {per_class_str}")

        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping: {EARLY_STOPPING_PATIENCE} épocas sin "
                "mejora suficiente de val_loss."
            )
            break

    hist_path = MODEL_DIR / "history_finetune.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\nMejor modelo: {best_path}")
    print(f"Mejor val_loss: {best_val_loss:.4f}")
    print(f"Validation accuracy en ese checkpoint: {best_val_acc:.2%}")
    print(f"Historial guardado en: {hist_path}")

if __name__ == '__main__':
    main()
