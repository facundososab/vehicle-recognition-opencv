import argparse
import csv
import os
import random
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from config import (
    BMD45_DIR,
    CLASSES,
    CUSTOM_DIR,
    DEFAULT_MAX_PER_CLASS,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# MIO-TCD. Se descubre car, pero la política de fuentes de abajo lo excluye
# intencionalmente: MIO-TCD agrupa SUVs dentro de Car y ahora queremos separar
# ambas categorías.
MIO_SOURCE_TO_TARGET = {
    "bus": "bus",
    "car": "car",
    "motorcycle": "motorcycle",
    "pickuptruck": "pickup",
    "workvan": "van",
    "singleunittruck": "truck",
    "articulatedtruck": "truck",
}

# Política final de fuentes. Esta es la parte clave del nuevo entrenamiento.
# car y suv usan BMD-45 para evitar etiquetas contradictorias con MIO-TCD.
CLASS_SOURCE_POLICY = {
    "bus": {"mio", "custom"},
    "car": {"bmd45", "custom"},
    "motorcycle": {"mio", "custom"},
    "pickup": {"mio", "custom"},
    "suv": {"bmd45", "custom"},
    "truck": {"mio", "custom"},
    "van": {"mio", "bmd45", "custom"},
}

SPLIT_ALIASES = {
    "train": {"train", "training"},
    "val": {"val", "valid", "validation"},
    "test": {"test", "testing"},
}


@dataclass(frozen=True)
class Record:
    path: Path
    class_name: str
    split: str | None
    source: str


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def split_from_path(path: Path) -> str | None:
    parts = {normalize(part) for part in path.parts}
    for split, aliases in SPLIT_ALIASES.items():
        if parts.intersection(aliases):
            return split
    return None


def target_from_mio_label(label: str) -> str | None:
    return MIO_SOURCE_TO_TARGET.get(normalize(label))


def collect_mio_from_class_directories(raw_dir: Path) -> list[Record]:
    records = []
    source_names = set(MIO_SOURCE_TO_TARGET)

    for directory in raw_dir.rglob("*"):
        if not directory.is_dir():
            continue
        normalized_dir = normalize(directory.name)
        if normalized_dir not in source_names:
            continue

        target = MIO_SOURCE_TO_TARGET[normalized_dir]
        split = split_from_path(directory)
        for image in directory.rglob("*"):
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                records.append(Record(image, target, split, "mio"))

    return records


def build_image_index(raw_dir: Path):
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    print("Indexando imágenes MIO-TCD para resolver etiquetas CSV...")
    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        by_name.setdefault(path.name.lower(), path)
        by_stem.setdefault(path.stem.lower(), path)
    return by_name, by_stem


def resolve_image_reference(raw_dir, csv_path, value, by_name, by_stem):
    value = value.strip().strip('"').strip("'")
    if not value:
        return None

    candidate = Path(value)
    for direct in (csv_path.parent / candidate, raw_dir / candidate):
        if direct.is_file() and direct.suffix.lower() in IMAGE_EXTENSIONS:
            return direct

    name = candidate.name.lower()
    stem = candidate.stem.lower()
    if name in by_name:
        return by_name[name]
    if stem in by_stem:
        return by_stem[stem]

    for ext in (".jpg", ".jpeg", ".png"):
        key = f"{name}{ext}" if not candidate.suffix else name
        if key in by_name:
            return by_name[key]
    return None


def collect_mio_from_csv(raw_dir: Path) -> list[Record]:
    csv_files = list(raw_dir.rglob("*.csv"))
    if not csv_files:
        return []

    by_name, by_stem = build_image_index(raw_dir)
    records = []
    seen = set()

    for csv_path in csv_files:
        split = split_from_path(csv_path) or split_from_path(Path(csv_path.stem))
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
                for row in csv.reader(file):
                    if not row:
                        continue

                    target = next(
                        (target_from_mio_label(cell) for cell in row if target_from_mio_label(cell)),
                        None,
                    )
                    if target is None:
                        continue

                    image_value = None
                    for cell in row:
                        cell = cell.strip()
                        if Path(cell).suffix.lower() in IMAGE_EXTENSIONS or cell.isdigit():
                            image_value = cell
                            break
                    if image_value is None:
                        continue

                    image = resolve_image_reference(
                        raw_dir, csv_path, image_value, by_name, by_stem
                    )
                    if image is None:
                        continue

                    key = (image.resolve(), target)
                    if key not in seen:
                        seen.add(key)
                        records.append(Record(image, target, split, "mio"))
        except UnicodeDecodeError:
            continue

    return records


def collect_mio_records(raw_dir: Path) -> list[Record]:
    if not raw_dir.exists():
        return []
    records = collect_mio_from_class_directories(raw_dir)
    if records:
        print(f"MIO-TCD por carpetas: {len(records)} imágenes")
        return records
    records = collect_mio_from_csv(raw_dir)
    if records:
        print(f"MIO-TCD por CSV: {len(records)} imágenes")
    return records


def collect_imagefolder_records(base_dir: Path, source: str) -> list[Record]:
    """Lee carpetas split/clase/*.jpg, usado por BMD-45 y custom."""
    records = []
    if not base_dir.exists():
        return records

    for split in ("train", "val", "test"):
        split_dir = base_dir / split
        if not split_dir.exists():
            continue
        for class_name in CLASSES:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue
            for image in class_dir.rglob("*"):
                if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
                    records.append(Record(image, class_name, split, source))
    return records


def unique_records(items: list[Record]) -> list[Record]:
    result = []
    seen = set()
    for item in items:
        key = item.path.resolve()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def source_pools(items: list[Record], rng: random.Random):
    pools = defaultdict(list)
    for item in unique_records(items):
        pools[item.source].append(item)
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def balanced_take(pools: dict[str, list[Record]], count: int, rng: random.Random):
    """Toma de forma aproximadamente uniforme entre las fuentes disponibles."""
    selected = []
    while len(selected) < count:
        active = [source for source, pool in pools.items() if pool]
        if not active:
            break
        rng.shuffle(active)
        for source in active:
            if len(selected) >= count:
                break
            selected.append(pools[source].pop())
    return selected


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


def write_split(items, split, class_name, output_dir, force_copy):
    target = output_dir / split / class_name
    target.mkdir(parents=True, exist_ok=True)
    for idx, record in enumerate(items):
        dst = target / f"{idx:05d}_{record.source}_{record.path.name}"
        link_or_copy(record.path, dst, force_copy)


def main():
    parser = argparse.ArgumentParser(
        description="Combina MIO-TCD + crops BMD-45 para el clasificador de vehículos."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--bmd45-dir", type=Path, default=BMD45_DIR)
    parser.add_argument("--custom-dir", type=Path, default=CUSTOM_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--max-per-class", type=int, default=DEFAULT_MAX_PER_CLASS)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()

    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    records = []
    records.extend(collect_mio_records(args.raw_dir))
    records.extend(collect_imagefolder_records(args.bmd45_dir, "bmd45"))
    records.extend(collect_imagefolder_records(args.custom_dir, "custom"))

    if not records:
        raise RuntimeError("No se encontraron datos MIO-TCD, BMD-45 ni custom.")

    # Aplica la política para evitar que MIO-TCD/car contradiga a BMD-45/SUV.
    records = [
        record
        for record in records
        if record.source in CLASS_SOURCE_POLICY[record.class_name]
    ]

    grouped = defaultdict(list)
    for record in records:
        grouped[record.class_name].append(record)

    rng = random.Random(SEED)
    grand_total = 0
    print("\nPreparando dataset combinado:")

    for class_name in CLASSES:
        class_records = grouped[class_name]
        if not class_records:
            raise RuntimeError(
                f"No hay imágenes válidas para {class_name}. "
                "Para suv ejecutá primero download_bmd45.py."
            )

        limit = args.max_per_class if args.max_per_class > 0 else len(class_records)
        limit = min(limit, len(class_records))
        desired_test = max(1, int(round(limit * TEST_RATIO)))
        desired_val = max(1, int(round(limit * VAL_RATIO)))
        desired_train = max(1, limit - desired_test - desired_val)

        test_candidates = [r for r in class_records if r.split == "test"]
        val_candidates = [r for r in class_records if r.split == "val"]
        train_candidates = [
            r for r in class_records if r.split in {"train", None}
        ]

        test_pools = source_pools(test_candidates, rng)
        val_pools = source_pools(val_candidates, rng)
        train_pools = source_pools(train_candidates, rng)

        test = balanced_take(test_pools, desired_test, rng)

        # Si no existe validation oficial, se extrae del pool de train.
        val = balanced_take(val_pools, desired_val, rng)
        if len(val) < desired_val:
            val.extend(balanced_take(train_pools, desired_val - len(val), rng))

        train = balanced_take(train_pools, desired_train, rng)

        # Si el test oficial no alcanza, completa al final desde train restante.
        if len(test) < desired_test:
            test.extend(balanced_take(train_pools, desired_test - len(test), rng))

        total = len(train) + len(val) + len(test)
        if total < max(10, int(limit * 0.7)):
            raise RuntimeError(
                f"Muy pocas imágenes para {class_name}: {total}/{limit}."
            )

        write_split(train, "train", class_name, args.output_dir, args.copy)
        write_split(val, "val", class_name, args.output_dir, args.copy)
        write_split(test, "test", class_name, args.output_dir, args.copy)

        sources = sorted({r.source for r in train + val + test})
        print(
            f"{class_name:12s}: total={total:4d} | train={len(train):4d} "
            f"val={len(val):4d} test={len(test):4d} | fuentes={','.join(sources)}"
        )
        grand_total += total

    print(f"\nListo. Total procesado: {grand_total} imágenes")
    print(f"Destino: {args.output_dir}")
    print("Siguiente paso: python train.py")


if __name__ == "__main__":
    main()
