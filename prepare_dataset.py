import argparse
import random
import re
import shutil
from pathlib import Path

from config import CLASSES, PROCESSED_DIR, RAW_DIR, SEED

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Nombres esperados en el dataset recomendado.
# Se hace match exacto tras normalizar para no confundir "Bike" con "Easy-Bike".
ALIASES = {
    "bus": {"bus"},
    "hatchback": {"hatchback"},
    "motorcycle": {"bike", "motorcycle", "motorbike"},
    "pickup": {"pickup", "pickuptruck", "pickupvehicle"},
    "sedan": {"sedan"},
    "suv": {"suv", "sportutilityvehicle"},
    "truck": {"truck"},
}


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def find_source_dirs(raw_dir: Path, target: str) -> list[Path]:
    valid_names = {normalize_name(x) for x in ALIASES[target]}
    found = []
    for path in raw_dir.rglob("*"):
        if path.is_dir() and normalize_name(path.name) in valid_names:
            found.append(path)
    return found


def collect_images(dirs: list[Path]) -> list[Path]:
    images = []
    seen = set()
    for directory in dirs:
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                resolved = path.resolve()
                if resolved not in seen:
                    images.append(path)
                    seen.add(resolved)
    return images


def split_items(items: list[Path], train_ratio: float, val_ratio: float):
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return (
        items[:n_train],
        items[n_train:n_train + n_val],
        items[n_train + n_val:],
    )


def copy_split(items: list[Path], split: str, class_name: str, output_dir: Path):
    target_dir = output_dir / split / class_name
    target_dir.mkdir(parents=True, exist_ok=True)
    for idx, src in enumerate(items):
        dst = target_dir / f"{idx:05d}_{src.name}"
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="0 = usar todas. Ej.: 800 limita cada clase a 800 imágenes.",
    )
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train-ratio + val-ratio debe ser menor que 1")

    if not args.raw_dir.exists():
        raise FileNotFoundError(
            f"No existe {args.raw_dir}. Descargá/descomprimí el dataset dentro de esa carpeta."
        )

    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    rng = random.Random(SEED)
    print(f"Dataset origen: {args.raw_dir}")
    print(f"Dataset destino: {args.output_dir}\n")

    total = 0
    for class_name in CLASSES:
        dirs = find_source_dirs(args.raw_dir, class_name)
        images = collect_images(dirs)
        rng.shuffle(images)

        if args.max_per_class > 0:
            images = images[: args.max_per_class]

        if not images:
            print(f"[ERROR] {class_name}: no se encontraron imágenes")
            continue

        train, val, test = split_items(images, args.train_ratio, args.val_ratio)
        copy_split(train, "train", class_name, args.output_dir)
        copy_split(val, "val", class_name, args.output_dir)
        copy_split(test, "test", class_name, args.output_dir)

        total += len(images)
        print(
            f"{class_name:12s}: total={len(images):4d} | "
            f"train={len(train):4d} val={len(val):4d} test={len(test):4d}"
        )

    print(f"\nListo. Total procesado: {total} imágenes")
    print("Revisá que las 7 clases tengan suficientes imágenes antes de entrenar.")


if __name__ == "__main__":
    main()
