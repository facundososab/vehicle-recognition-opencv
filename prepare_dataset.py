"""Prepara el dataset base + hard examples propios.

Dataset base:
- Sedan + Hatchback -> car
- Pick-Up -> pickup
- SUV -> suv
- VAN -> van

Hard examples opcionales:
    data/custom/train/{car,pickup,suv,van}/...
    data/custom/val/{car,pickup,suv,van}/...
    data/custom/test/{car,pickup,suv,van}/...

Los custom se respetan en el split donde los colocaste; nunca se mezclan entre
train/val/test. Esto evita fuga de datos si extraés ejemplos desde videos.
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
    CUSTOM_DIR,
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


def discover_base_records(raw_dir: Path) -> list[Record]:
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
        records.append(Record(path, source_class, SOURCE_TO_TARGET[source_class]))

    if not records:
        raise RuntimeError(
            "No encontré imágenes etiquetadas dentro de data/raw. "
            "Ejecutá primero: python download_dataset.py"
        )
    return records


def discover_custom_records(custom_dir: Path, split: str, class_name: str) -> list[Record]:
    root = custom_dir / split / class_name
    if not root.exists():
        return []
    return [
        Record(path, f"custom_{class_name}", class_name)
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def round_robin_select(records: list[Record], count: int, rng: random.Random) -> list[Record]:
    by_source: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_source[record.source_class].append(record)
    for items in by_source.values():
        rng.shuffle(items)

    names = sorted(by_source)
    selected: list[Record] = []
    indices = {name: 0 for name in names}
    while len(selected) < count:
        added = False
        for name in names:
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
    n_train = min(n_train, max(0, n - 2)) if n >= 3 else n
    n_val = min(n_val, max(0, n - n_train - 1)) if n - n_train >= 2 else 0
    return (
        records[:n_train],
        records[n_train:n_train + n_val],
        records[n_train + n_val:],
    )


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


def write_records(records, split, class_name, output_dir, force_copy, prefix):
    target_dir = output_dir / split / class_name
    target_dir.mkdir(parents=True, exist_ok=True)
    for index, record in enumerate(records):
        safe_name = record.path.name.replace(" ", "_")
        name = f"{prefix}_{record.source_class}_{index:05d}_{safe_name}"
        link_or_copy(record.path, target_dir / name, force_copy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--custom-dir", type=Path, default=CUSTOM_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--max-per-class", type=int, default=DEFAULT_MAX_PER_CLASS)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()

    rng = random.Random(SEED)
    records = discover_base_records(args.raw_dir)
    source_counts = Counter(r.source_class for r in records)
    target_counts = Counter(r.target_class for r in records)

    print("Imágenes base encontradas:")
    for name in sorted(source_counts):
        print(f"  {name:10s}: {source_counts[name]}")

    requested = args.max_per_class if args.max_per_class > 0 else min(
        target_counts[name] for name in FINE_CLASSES
    )
    effective = min(requested, *(target_counts[name] for name in FINE_CLASSES))
    if effective < requested:
        print(f"AVISO: se usarán {effective} imágenes base por clase.")

    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    for split in ("train", "val", "test"):
        for class_name in FINE_CLASSES:
            (args.output_dir / split / class_name).mkdir(parents=True, exist_ok=True)

    print(f"\nBase: seleccionando {effective} por clase...")
    totals = {split: Counter() for split in ("train", "val", "test")}

    for class_name in FINE_CLASSES:
        pool = [r for r in records if r.target_class == class_name]
        selected = round_robin_select(pool, effective, rng)
        train, val, test = split_records(selected, rng)
        for split, items in (("train", train), ("val", val), ("test", test)):
            write_records(items, split, class_name, args.output_dir, args.copy, "base")
            totals[split][class_name] += len(items)

    # Hard examples: se agregan al split explícito definido por el usuario.
    custom_total = 0
    if args.custom_dir.exists():
        print("\nHard examples propios:")
        for split in ("train", "val", "test"):
            for class_name in FINE_CLASSES:
                items = discover_custom_records(args.custom_dir, split, class_name)
                if not items:
                    continue
                write_records(items, split, class_name, args.output_dir, args.copy, "custom")
                totals[split][class_name] += len(items)
                custom_total += len(items)
                print(f"  {split:5s}/{class_name:6s}: +{len(items)}")

    print("\nTotales finales:")
    for split in ("train", "val", "test"):
        text = ", ".join(f"{c}={totals[split][c]}" for c in FINE_CLASSES)
        print(f"  {split:5s}: {text}")

    if custom_total == 0:
        print(
            "\nNo se encontraron hard examples. Es opcional. Para mejorar "
            "SUV vs pickup usá data/custom/train/{suv,pickup}/..."
        )
    print(f"\nDataset preparado en: {args.output_dir}")


if __name__ == "__main__":
    main()
