import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    BATCH_SIZE,
    CLASSIFIER_LR_MULTIPLIER,
    EARLY_STOPPING_MIN_DELTA,
    EARLY_STOPPING_PATIENCE,
    FINETUNE_LEARNING_RATE,
    FINETUNE_MAX_EPOCHS,
    GRAD_CLIP_NORM,
    HEAD_EPOCHS,
    HEAD_LEARNING_RATE,
    LABEL_SMOOTHING,
    MODEL_DIR,
    PROCESSED_DIR,
    SEED,
    UNFREEZE_LAST_BLOCKS,
    WEIGHT_DECAY,
)
from data import make_loaders
from model import (
    build_model,
    freeze_feature_extractor,
    trainable_parameters,
    unfreeze_last_feature_blocks,
)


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


def set_frozen_batchnorm_eval(model) -> None:
    """Mantiene en eval() los BatchNorm pertenecientes a bloques congelados."""
    for module in model.modules():
        if not isinstance(module, nn.modules.batchnorm._BatchNorm):
            continue

        parameters = list(module.parameters(recurse=False))
        if parameters and all(not parameter.requires_grad for parameter in parameters):
            module.eval()


def set_all_batchnorm_eval(model) -> None:
    """
    Congela las estadísticas running_mean/running_var de todos los BatchNorm.

    Los pesos affine (weight/bias) pueden seguir recibiendo gradientes si el
    bloque está descongelado; eval() solo evita recalcular estadísticas con un
    dataset pequeño y batches chicos.
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    freeze_all_batchnorm: bool = False,
):
    training = optimizer is not None
    model.train(training)

    if training:
        if freeze_all_batchnorm:
            set_all_batchnorm_eval(model)
        else:
            set_frozen_batchnorm_eval(model)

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
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters(model),
                    max_norm=GRAD_CLIP_NORM,
                )
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def save_checkpoint(model, path, class_names, phase, epoch, val_loss, val_acc):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "phase": phase,
            "epoch": epoch,
            "val_loss": val_loss,
            "val_acc": val_acc,
        },
        path,
    )


def run_phase(
    *,
    phase_name,
    model,
    train_loader,
    val_loader,
    criterion,
    device,
    optimizer,
    scheduler,
    epochs,
    class_names,
    best_path,
    history,
    global_best,
    early_stopping,
    freeze_all_batchnorm: bool = False,
):
    # El mejor global decide qué checkpoint termina guardado.
    global_best_val_loss, global_best_val_acc = global_best

    # El mejor local controla el early stopping de ESTA fase solamente.
    # Así fine-tuning no se corta por no superar inmediatamente a la fase head.
    phase_best_val_loss = float("inf")
    phase_best_val_acc = 0.0
    no_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            freeze_all_batchnorm=freeze_all_batchnorm,
        )
        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        if scheduler is not None:
            scheduler.step(val_loss)

        lrs = sorted({group["lr"] for group in optimizer.param_groups})
        lr_text = "/".join(f"{lr:.1e}" for lr in lrs)

        history.append(
            {
                "phase": phase_name,
                "epoch": epoch,
                "lr": lrs,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        # 1) Mejora local: reinicia patience aunque todavía no sea mejor
        # que el checkpoint de una fase anterior.
        local_improved = val_loss < (
            phase_best_val_loss - EARLY_STOPPING_MIN_DELTA
        )
        if local_improved:
            phase_best_val_loss = val_loss
            phase_best_val_acc = val_acc
            no_improvement = 0
        else:
            no_improvement += 1

        # 2) Mejora global: solamente entonces reemplazamos best.pt.
        global_improved = val_loss < (
            global_best_val_loss - EARLY_STOPPING_MIN_DELTA
        )

        marker = ""
        if global_improved:
            global_best_val_loss = val_loss
            global_best_val_acc = val_acc
            save_checkpoint(
                model,
                best_path,
                class_names,
                phase_name,
                epoch,
                val_loss,
                val_acc,
            )
            marker = "  <-- mejor val_loss global"
        elif local_improved:
            marker = "  <-- mejora dentro de la fase"

        print(
            f"[{phase_name}] Epoch {epoch:02d}/{epochs} | lr {lr_text} | "
            f"train loss {train_loss:.4f} acc {train_acc:.2%} | "
            f"val loss {val_loss:.4f} acc {val_acc:.2%}{marker}"
        )

        if early_stopping and no_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"[{phase_name}] Early stopping: "
                f"{EARLY_STOPPING_PATIENCE} épocas sin mejora dentro de la fase."
            )
            break

    print(
        f"[{phase_name}] Mejor val_loss de la fase: "
        f"{phase_best_val_loss:.4f} | acc {phase_best_val_acc:.2%}"
    )

    return global_best_val_loss, global_best_val_acc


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
    best_path = MODEL_DIR / "vehicle_classifier_best.pt"
    history = []
    global_best = (float("inf"), 0.0)

    # FASE 1: solo classifier head.
    print("\n=== Fase 1: classifier head (features congeladas) ===")
    freeze_feature_extractor(model)

    optimizer = optim.AdamW(
        trainable_parameters(model),
        lr=HEAD_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1,
        min_lr=1e-6,
    )

    global_best = run_phase(
        phase_name="head",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=HEAD_EPOCHS,
        class_names=class_names,
        best_path=best_path,
        history=history,
        global_best=global_best,
        early_stopping=False,
        freeze_all_batchnorm=False,
    )

    # Partimos del mejor checkpoint global (en este punto, el mejor de fase 1).
    checkpoint = torch.load(
        best_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    # FASE 2: últimos bloques con LR bajo.
    print(
        f"\n=== Fase 2: fine-tuning últimos {UNFREEZE_LAST_BLOCKS} bloques ==="
    )
    unfreeze_last_feature_blocks(model, UNFREEZE_LAST_BLOCKS)

    feature_params = [
        parameter
        for parameter in model.features.parameters()
        if parameter.requires_grad
    ]
    classifier_params = [
        parameter
        for parameter in model.classifier.parameters()
        if parameter.requires_grad
    ]

    optimizer = optim.AdamW(
        [
            {
                "params": feature_params,
                "lr": FINETUNE_LEARNING_RATE,
            },
            {
                "params": classifier_params,
                "lr": FINETUNE_LEARNING_RATE * CLASSIFIER_LR_MULTIPLIER,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    global_best = run_phase(
        phase_name="finetune",
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=FINETUNE_MAX_EPOCHS,
        class_names=class_names,
        best_path=best_path,
        history=history,
        global_best=global_best,
        early_stopping=True,
        # Dataset pequeño + batch chico: mantenemos BN estable respecto a ImageNet.
        freeze_all_batchnorm=True,
    )

    with open(MODEL_DIR / "history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    best_val_loss, best_val_acc = global_best
    print(f"\nMejor modelo: {best_path}")
    print(f"Mejor val_loss global: {best_val_loss:.4f}")
    print(f"Validation accuracy en ese checkpoint: {best_val_acc:.2%}")


if __name__ == "__main__":
    main()