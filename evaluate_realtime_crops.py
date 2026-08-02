import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import (
    CUSTOM_RAW_DIR,
    FINE_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODEL_DIR,
    VIDEO_CLASSIFIER_CONF,
    VIDEO_CLASSIFY_MIN_SIZE,
    VIDEO_CLASS_MARGIN,
    VIDEO_EARLY_CONF,
    VIDEO_MIN_CROP_SIZE,
)
from realtime import classify_tier, load_classifier, preprocess_crop, softmax

# El tier lo decide classify_tier() de realtime.py (single source of truth): la
# evaluación refleja exactamente el hot path. El preprocesado fino también se
# importa (preprocess_crop) — validamos el artefacto DESPLEGADO, no una copia.

CHUNK = 32  # mismo batch del hot path (realtime.py)


def _squash_preprocess(crop_bgr: np.ndarray) -> np.ndarray:
    """Contra-factual: el preprocesado 1:1 previo al fix de aspect-ratio.
    Un solo resize a IMG_SIZE (squash), INTER_AREA en upscale, y la misma
    normalización CHW + IMAGENET. El interpolador exacto previo no está en el
    repo (fix-classifier-errors lo reemplazó); se reconstruye de su descripción.
    Solo se usa para el % de desacuerdo entre variantes (validación de baseline).
    """
    img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))


def summarize(values: np.ndarray) -> str:
    q = np.percentile(values, [0, 25, 50, 75, 100])
    return (
        f"min={q[0]:.4f} p25={q[1]:.4f} med={q[2]:.4f} "
        f"p75={q[3]:.4f} max={q[4]:.4f}"
    )


def ascii_histogram(values: np.ndarray, bins: int = 20, width: int = 36) -> list[str]:
    hist, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    max_count = max(int(hist.max()), 1)
    lines = []
    for i, count in enumerate(hist):
        bar = "#" * int(round(count / max_count * width))
        lines.append(f"    [{edges[i]:.2f}, {edges[i + 1]:.2f}): {bar} {count}")
    return lines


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


def gate_passes(conf: np.ndarray, margin: np.ndarray, conf_gate: float, margin_gate: float) -> np.ndarray:
    return (conf >= conf_gate) & (margin >= margin_gate)


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> list[float | None]:
    accs: list[float | None] = []
    for c in range(n_classes):
        mask = y_true == c
        total = int(mask.sum())
        if total == 0:
            accs.append(None)
        else:
            accs.append(float((y_pred[mask] == c).sum()) / total)
    return accs


def parse_grid(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa el clasificador fino DESPLEGADO (cv2.dnn) sobre crops "
                    "reales etiquetados de data/custom_raw.",
    )
    parser.add_argument("--data-dir", type=Path, default=CUSTOM_RAW_DIR,
                        help="Directorio con un subdirectorio por clase fina.")
    parser.add_argument("--onnx", type=Path, default=MODEL_DIR / "vehicle_classifier.onnx",
                        help="Modelo ONNX a evaluar (mismo del deploy).")
    parser.add_argument("--classes", type=Path, default=MODEL_DIR / "classes.json",
                        help="JSON con las clases finas (orden del modelo).")
    parser.add_argument("--conf-a", type=float, default=VIDEO_CLASSIFIER_CONF,
                        help="Gate de confianza set A (default = config).")
    parser.add_argument("--margin-a", type=float, default=VIDEO_CLASS_MARGIN,
                        help="Gate de margen set A (default = config).")
    parser.add_argument("--early-a", type=float, default=VIDEO_EARLY_CONF,
                        help="Early gate set A (default = config).")
    parser.add_argument("--conf-b", type=float, default=VIDEO_CLASSIFIER_CONF,
                        help="Gate de confianza set B (default = config).")
    parser.add_argument("--margin-b", type=float, default=VIDEO_CLASS_MARGIN,
                        help="Gate de margen set B (default = config).")
    parser.add_argument("--early-b", type=float, default=VIDEO_EARLY_CONF,
                        help="Early gate set B (default = config).")
    parser.add_argument("--sweep", action="store_true",
                        help="Imprime el grid conf x margin y la lista de early gates.")
    parser.add_argument("--variant", choices=["aspect", "squash"], default="aspect",
                        help="Variante de preprocesado PRINCIPAL (la otra se calcula "
                             "igual para el %% de desacuerdo).")
    parser.add_argument("--conf-grid", default="",
                        help="Valores de conf para el sweep (ej. '0.40,0.50,0.60').")
    parser.add_argument("--margin-grid", default="",
                        help="Valores de margin para el sweep.")
    parser.add_argument("--early-grid", default="",
                        help="Valores de early para el sweep.")
    args = parser.parse_args()

    # --- Carga de datos -----------------------------------------------------
    data_dir: Path = args.data_dir
    paths: list[Path] = []
    labels: list[str] = []
    min_sides: list[int] = []
    tiers: list[str] = []

    for cls in FINE_CLASSES:
        cls_dir = data_dir / cls
        if not cls_dir.is_dir():
            print(f"AVISO: no existe {cls_dir} — clase '{cls}' sin crops.")
            continue
        for p in sorted(cls_dir.rglob("*.jpg")):
            img = cv2.imread(str(p))
            if img is None:
                print(f"AVISO: no se pudo leer {p} — se omite.")
                continue
            h, w = img.shape[:2]
            min_side = min(h, w)
            paths.append(p)
            labels.append(cls)
            min_sides.append(min_side)
            tiers.append(classify_tier(min_side))

    if not paths:
        print(
            f"No se encontraron crops etiquetados en {data_dir}. "
            "Ejecutá primero extract_crops.py (ver README, sección "
            "'Evaluación de crops reales')."
        )
        return 1

    print("=" * 72)
    print("EVALUACIÓN DE CROPS REALES (ruta desplegada: cv2.dnn + preprocess_crop)")
    print("=" * 72)
    print(f"Datos: {data_dir}")
    print("\nCrops etiquetados:")
    for cls in FINE_CLASSES:
        print(f"  {cls:8s}: {labels.count(cls)}")
    print(f"  {'total':8s}: {len(paths)}")

    min_sides_arr = np.asarray(min_sides)
    tiers_arr = np.asarray(tiers)
    below_floor = min_sides_arr < VIDEO_MIN_CROP_SIZE
    coarse_mask = (min_sides_arr >= VIDEO_MIN_CROP_SIZE) & (min_sides_arr < VIDEO_CLASSIFY_MIN_SIZE)
    fine_mask = min_sides_arr >= VIDEO_CLASSIFY_MIN_SIZE
    floor_mask = min_sides_arr >= VIDEO_MIN_CROP_SIZE

    print("\nDivisión por tier (lado menor del crop expandido):")
    print(f"  < {VIDEO_MIN_CROP_SIZE} (bajo floor de detección): {int(below_floor.sum())}")
    if below_floor.any():
        print("    AVISO: el extractor debería excluir estos crops (--min-crop-size).")
    print(f"  [{VIDEO_MIN_CROP_SIZE}, {VIDEO_CLASSIFY_MIN_SIZE}) (tier coarse): {int(coarse_mask.sum())}")
    print(f"  >= {VIDEO_CLASSIFY_MIN_SIZE} (tier fine): {int(fine_mask.sum())}")

    if not floor_mask.any():
        print("\nNo hay crops >= floor de detección: no se calculan métricas de clasificación.")
        return 0

    # --- Modelo (ruta desplegada) ------------------------------------------
    try:
        net, class_names = load_classifier(args.onnx, args.classes)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        print("Regenerá el modelo con: python export_onnx.py")
        return 1
    except RuntimeError as exc:
        print(f"Error: {exc}")
        print("Regenerá el modelo con: python export_onnx.py")
        return 1

    class_index = {name: i for i, name in enumerate(class_names)}
    y_true = np.asarray([class_index[lbl] for lbl in labels])
    n_classes = len(class_names)

    # --- Inferencia batch (aspect desplegado + squash contra-factual) --------
    n_chunks = (len(paths) + CHUNK - 1) // CHUNK
    print(f"\nInferencia sobre {len(paths)} crops (chunks de {CHUNK}, CPU)...", flush=True)
    probs_aspect = np.zeros((len(paths), n_classes), dtype=np.float32)
    probs_squash = np.zeros((len(paths), n_classes), dtype=np.float32)
    for chunk_i, start in enumerate(range(0, len(paths), CHUNK), 1):
        chunk = paths[start:start + CHUNK]
        imgs = []
        valid_idx = []
        for j, p in enumerate(chunk):
            img = cv2.imread(str(p))
            if img is None:
                continue
            imgs.append(img)
            valid_idx.append(start + j)
        if not imgs:
            print(f"  chunk {chunk_i}/{n_chunks} (0 crops válidos)", flush=True)
            continue
        aspect_batch = np.stack([preprocess_crop(img) for img in imgs])
        squash_batch = np.stack([_squash_preprocess(img) for img in imgs])
        net.setInput(aspect_batch)
        probs_aspect[valid_idx] = softmax(net.forward())
        net.setInput(squash_batch)
        probs_squash[valid_idx] = softmax(net.forward())
        print(f"  chunk {chunk_i}/{n_chunks} ({len(imgs)} crops)", flush=True)

    if args.variant == "squash":
        probs_primary, probs_other = probs_squash, probs_aspect
        print("NOTA: --variant squash — el reporte usa el preprocesado 1:1 "
              "contra-factual, no la ruta desplegada.")
    else:
        probs_primary, probs_other = probs_aspect, probs_squash

    sorted_primary = np.sort(probs_primary, axis=1)[:, ::-1]
    conf_all = sorted_primary[:, 0]
    margin_all = sorted_primary[:, 0] - sorted_primary[:, 1]
    argmax_idx = probs_primary.argmax(axis=1)

    sorted_other = np.sort(probs_other, axis=1)[:, ::-1]
    conf_other = sorted_other[:, 0]
    margin_other = sorted_other[:, 0] - sorted_other[:, 1]
    argmax_other = probs_other.argmax(axis=1)

    # --- Reporte sobre crops >= floor ---------------------------------------
    conf_floor = conf_all[floor_mask]
    margin_floor = margin_all[floor_mask]
    print("\n" + "-" * 72)
    print(f"Distribución de confianza (top-1) — crops >= floor (n={len(conf_floor)}):")
    print("  " + summarize(conf_floor))
    for line in ascii_histogram(conf_floor):
        print(line)
    print(f"\nDistribución de margen (top-1 - top-2) — crops >= floor (n={len(margin_floor)}):")
    print("  " + summarize(margin_floor))
    for line in ascii_histogram(margin_floor):
        print(line)

    passes_a = gate_passes(conf_all, margin_all, args.conf_a, args.margin_a)
    passes_b = gate_passes(conf_all, margin_all, args.conf_b, args.margin_b)
    unknown_a = 1.0 - float(passes_a[floor_mask].mean())
    unknown_b = 1.0 - float(passes_b[floor_mask].mean())

    print("\n" + "-" * 72)
    print("Tasa de desconocidos (crops que fallan las gates) — crops >= floor:")
    print(f"  set A (conf={args.conf_a:.2f} margin={args.margin_a:.2f}): {unknown_a:.1%}")
    print(f"  set B (conf={args.conf_b:.2f} margin={args.margin_b:.2f}): {unknown_b:.1%}")
    print("  NOTA: acá es la PRIMERA observación (sin EMA). En realtime el EMA "
          "(alpha=0.20) suele BAJAR la tasa; este número es un límite superior "
          "conservador. La tasa del early gate sí es exacta (usa el mismo conf).")

    classified_mask = floor_mask & passes_b
    n_classified = int(classified_mask.sum())
    print(f"\nCrops >= floor que pasan las gates B (clasificados): {n_classified}")

    if n_classified > 0:
        y_true_c = y_true[classified_mask]
        y_pred_c = argmax_idx[classified_mask]
        print("\nReporte por clase (crops clasificados, set B):")
        print(classification_report(
            y_true_c, y_pred_c, labels=list(range(n_classes)),
            target_names=class_names, digits=4, zero_division=0,
        ))
        matrix = confusion_matrix(y_true_c, y_pred_c, labels=list(range(n_classes)))
        print("Matriz de confusión (filas=real, columnas=predicción):")
        print(matrix)
        print_top_confusions(matrix, class_names)
    else:
        matrix = np.zeros((n_classes, n_classes), dtype=int)

    # --- Antes vs después (gates A vs B) -------------------------------------
    print("\n" + "-" * 72)
    print("Antes vs después (gates):")
    accs = {}
    for name, gate_conf, gate_margin in (("A", args.conf_a, args.margin_a),
                                         ("B", args.conf_b, args.margin_b)):
        passes = gate_passes(conf_all, margin_all, gate_conf, gate_margin)
        sel = floor_mask & passes
        unknown = 1.0 - float(passes[floor_mask].mean())
        if int(sel.sum()) > 0:
            acc = accuracy_score(y_true[sel], argmax_idx[sel])
            pcls = per_class_accuracy(y_true[sel], argmax_idx[sel], n_classes)
        else:
            acc = None
            pcls = [None] * n_classes
        accs[name] = (unknown, acc, pcls)
        print(f"  set {name} (conf={gate_conf:.2f} margin={gate_margin:.2f} "
              f"early={args.early_a if name == 'A' else args.early_b:.2f}):")
        print(f"    unknown (>= floor): {unknown:.1%}")

    print("  accuracy por clase sobre CLASIFICADOS (>= floor):")
    print("    " + "".join(f"{c:>12s}" for c in class_names))
    for name in ("A", "B"):
        _, acc, pcls = accs[name]
        row = []
        for v in pcls:
            row.append("      n/a" if v is None else f"{v:12.2%}")
        print(f"    {name}: " + "".join(row))
    print("    (n/a = clase sin crops clasificados con ese set de gates)")

    # --- Variante aspect vs squash -------------------------------------------
    disagree = float((argmax_idx[floor_mask] != argmax_other[floor_mask]).mean())
    print("\n" + "-" * 72)
    print(f"Desacuerdo aspect vs squash (argmax, crops >= floor): {disagree:.1%}")
    print("  (baseline validation: objetivo ~0-10%; era 38%/74% antes del fix de aspect-ratio)")
    print("Variantes (gates set B):")
    for vname, conf, margin, argmax in (("aspect", conf_all, margin_all, argmax_idx),
                                        ("squash", conf_other, margin_other, argmax_other)):
        passes = gate_passes(conf, margin, args.conf_b, args.margin_b)
        sel = floor_mask & passes
        unknown = 1.0 - float(passes[floor_mask].mean())
        if int(sel.sum()) > 0:
            acc = accuracy_score(y_true[sel], argmax[sel])
        else:
            acc = None
        acc_txt = "n/a" if acc is None else f"{acc:.2%}"
        print(f"  {vname:7s}: unknown (>= floor)={unknown:.1%}  acc clasificados={acc_txt}")

    # --- Tier sub-floor: coarse fallback vs fine-guess counterfactual --------
    n_coarse = int(coarse_mask.sum())
    if n_coarse > 0:
        car_idx = class_index["car"]
        proj_gt = np.full(n_coarse, car_idx)
        coarse_pred = np.full(n_coarse, car_idx)  # el fallback siempre predice "car"
        fine_guess_pred = argmax_idx[coarse_mask]
        coarse_acc = accuracy_score(proj_gt, coarse_pred)
        fine_guess_acc = accuracy_score(proj_gt, fine_guess_pred)
        print("\n" + "-" * 72)
        print(f"Tier sub-floor [{VIDEO_MIN_CROP_SIZE}, {VIDEO_CLASSIFY_MIN_SIZE}) "
              f"(n={n_coarse}) — lo que el guard evita:")
        print(f"  coarse fallback (label de YOLO proyectado) : {coarse_acc:.2%}")
        print(f"  fine-guess counterfactual (argmax sin guard): {fine_guess_acc:.2%}")
        print("  LIMITACIÓN: el coarse real de YOLO al momento de extraer no se ")
        print("  persiste; todos los crops sub-floor se puntúan como coarse=car;")
        print("  un crop de un track YOLO=truck etiquetado pickup se puntúa mal.")

    # --- Sweep de gates -------------------------------------------------------
    if args.sweep:
        conf_grid = parse_grid(args.conf_grid) if args.conf_grid else [0.40, 0.45, 0.50, 0.55, 0.60]
        margin_grid = parse_grid(args.margin_grid) if args.margin_grid else [0.05, 0.10, 0.15, 0.20, 0.25]
        early_list = parse_grid(args.early_grid) if args.early_grid else [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
        print("\n" + "-" * 72)
        print(f"Sweep de gates — crops >= floor (n={int(floor_mask.sum())}):")
        y_true_floor = y_true[floor_mask]
        argmax_floor = argmax_idx[floor_mask]
        conf_floor_all = conf_all[floor_mask]
        margin_floor_all = margin_all[floor_mask]
        for conf_g in conf_grid:
            for margin_g in margin_grid:
                passes = (conf_floor_all >= conf_g) & (margin_floor_all >= margin_g)
                unknown = 1.0 - float(passes.mean())
                if bool(passes.any()):
                    acc = accuracy_score(y_true_floor[passes], argmax_floor[passes])
                    acc_txt = f"{acc:.2%}"
                else:
                    acc_txt = "n/a"
                print(f"  conf={conf_g:.2f} margin={margin_g:.2f} -> "
                      f"unknown={unknown:.1%} acc={acc_txt}")
        print("\nEarly gate — pass rate (conf top-1 >= valor, primera observación):")
        for early_g in early_list:
            rate = float((conf_floor_all >= early_g).mean())
            print(f"  early={early_g:.2f} -> pass_rate={rate:.1%}")

    print("\n" + "=" * 72)
    print("Determinismo: el orden de crops es fijo (paths ordenados) y la inferencia")
    print("es CPU (cv2.dnn) sin aleatoriedad — dos corridas con los mismos datos y")
    print("gates dan números idénticos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
