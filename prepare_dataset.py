"""Convierte el dataset de carrocerías en 4 clases balanceadas.

Mapeo:
- Sedan + Hatchback -> car
- Pick-Up -> pickup
- SUV -> suv
- VAN -> van

Coupe y Convertible se ignoran intencionalmente: para una cámara vial fija
preferimos que `car` represente principalmente sedanes/hatchbacks comunes.
"""

import argparse
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from config import (
    DEFAULT_MAX_PER_CLASS,
    FINE_CLASSES,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SOURCE_TO_TARGET = {
    "sedan": "car",
    "hatchback": "car",
    "pickup": "pickup",
    "suv": "suv",
    "van": "van",
}


@dataclass(frozen=True)
class Record:
    path: Path
    source_class: str
    target_class: str


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def detect_source_class(path: Path) -> str | None:
    for part in reversed(path.parts[:-1]):
        key = normalize(part)
        if key in SOURCE_TO_TARGET:
            return key
    return None


def discover_records(raw_dir: Path) -> list[Record]:
    records: list[Record] = []
    seen: set[Path] = set()

    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        source_class = detect_source_class(path)
        if source_class is None:
            continue

        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)

        records.append(
            Record(
                path=path,
                source_class=source_class,
                target_class=SOURCE_TO_TARGET[source_class],
            )
        )

    if not records:
        raise RuntimeError(
            "No encontré imágenes etiquetadas dentro de data/raw. "
            "Ejecutá primero: python download_dataset.py"
        )

    return records


def round_robin_select(
    records: list[Record],
    count: int,
    rng: random.Random,
) -> list[Record]:
    """Muestrea balanceando subclases fuente.

    Para `car`, por ejemplo, alterna Sedan/Hatchback para que una de ellas no
    domine la clase final.
    """
    by_source: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_source[record.source_class].append(record)

    for items in by_source.values():
        rng.shuffle(items)

    source_names = sorted(by_source)
    selected: list[Record] = []
    indices = {name: 0 for name in source_names}

    while len(selected) < count:
        added = False
        for name in source_names:
            index = indices[name]
            items = by_source[name]
            if index >= len(items):
                continue
            selected.append(items[index])
            indices[name] += 1
            added = True
            if len(selected) >= count:
                break
        if not added:
            break

    rng.shuffle(selected)
    return selected


def split_records(records: list[Record], rng: random.Random):
    records = list(records)
    rng.shuffle(records)
    n = len(records)

    n_train = int(round(n * TRAIN_RATIO))
    n_val = int(round(n * VAL_RATIO))

    # Evita que el redondeo deje test vacío en datasets pequeños.
    n_train = min(n_train, max(0, n - 2)) if n >= 3 else n
    n_val = min(n_val, max(0, n - n_train - 1)) if n - n_train >= 2 else 0

    train = records[:n_train]
    val = records[n_train:n_train + n_val]
    test = records[n_train + n_val:]
    return train, val, test


def link_or_copy(src: Path, dst: Path, force_copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    if not force_copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass

    shutil.copy2(src, dst)


def write_records(
    records: list[Record],
    split: str,
    target_class: str,
    output_dir: Path,
    force_copy: bool,
):
    target_dir = output_dir / split / target_class
    target_dir.mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(records):
        name = f"{record.source_class}_{index:05d}_{record.path.name}"
        link_or_copy(record.path, target_dir / name, force_copy)


def main():
    parser = argparse.ArgumentParser(
        description="Prepara car/pickup/suv/van balanceados para EfficientNet."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CLASS,
        help="Máximo total por clase final. Default: 1000.",
    )
    parser.add_argument("--clean", action="store_true")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copia imágenes en vez de crear hard links.",
    )
    args = parser.parse_args()

    rng = random.Random(SEED)
    records = discover_records(args.raw_dir)

    source_counts = Counter(r.source_class for r in records)
    target_counts = Counter(r.target_class for r in records)

    print("Imágenes encontradas por clase fuente:")
    for name in sorted(source_counts):
        print(f"  {name:10s}: {source_counts[name]}")

    print("\nDisponibles después del mapeo:")
    for name in FINE_CLASSES:
        print(f"  {name:10s}: {target_counts[name]}")

    missing = [name for name in FINE_CLASSES if target_counts[name] == 0]
    if missing:
        raise RuntimeError(
            "Faltan clases requeridas en el dataset: " + ", ".join(missing)
        )

    requested = args.max_per_class if args.max_per_class > 0 else min(
        target_counts[name] for name in FINE_CLASSES
    )
    effective = min(requested, *(target_counts[name] for name in FINE_CLASSES))

    if effective < requested:
        print(
            f"\nAVISO: se pidieron {requested} por clase, pero la clase más "
            f"pequeña permite {effective}. Se usarán {effective} por clase."
        )

    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    for split in ("train", "val", "test"):
        for class_name in FINE_CLASSES:
            (args.output_dir / split / class_name).mkdir(parents=True, exist_ok=True)

    print(f"\nSeleccionando {effective} imágenes por clase final...")
    for class_name in FINE_CLASSES:
        pool = [r for r in records if r.target_class == class_name]
        selected = round_robin_select(pool, effective, rng)
        train, val, test = split_records(selected, rng)

        write_records(train, "train", class_name, args.output_dir, args.copy)
        write_records(val, "val", class_name, args.output_dir, args.copy)
        write_records(test, "test", class_name, args.output_dir, args.copy)

        source_mix = Counter(r.source_class for r in selected)
        mix = ", ".join(f"{k}={v}" for k, v in sorted(source_mix.items()))
        print(
            f"  {class_name:10s}: train={len(train):4d} "
            f"val={len(val):4d} test={len(test):4d} | {mix}"
        )

    print(f"\nDataset preparado en: {args.output_dir}")
    if not args.copy:
        print("Se usaron hard links cuando el filesystem lo permitió.")


if __name__ == "__main__":
    main()
