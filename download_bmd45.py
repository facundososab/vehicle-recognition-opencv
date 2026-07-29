"""Extrae un subconjunto pequeño de BMD-45 sin descargar el dataset completo.

BMD-45 ocupa mucho espacio en su totalidad. Este script usa Hugging Face
Datasets en modo streaming y guarda solamente crops de:

- Hatchback + Sedan -> car
- SUV -> suv
- Van -> van

Los crops de train salen del split train oficial. Los crops de test salen del
split val oficial de BMD-45 para mantener separación entre imágenes fuente.
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from PIL import Image

from config import BMD45_DIR, SEED

DATASET_ID = "iisc-aim/BMD-45"

CATEGORY_NAMES = [
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Bus",
    "Truck",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Mini-bus",
    "Tempo-traveller",
    "Bicycle",
    "Van",
    "Other",
]

CATEGORY_TO_TARGET = {
    "Hatchback": "car",
    "Sedan": "car",
    "SUV": "suv",
    "Van": "van",
}

TARGETS = tuple(sorted(set(CATEGORY_TO_TARGET.values())))


def category_name(value) -> str | None:
    if isinstance(value, str):
        return value
    try:
        idx = int(value)
    except (TypeError, ValueError):
        return None
    if 0 <= idx < len(CATEGORY_NAMES):
        return CATEGORY_NAMES[idx]
    return None


def padded_crop(
    image: Image.Image,
    bbox,
    padding: float,
    min_size: int,
) -> Image.Image | None:
    # BMD-45 usa COCO: [x, y, width, height].
    x, y, width, height = map(float, bbox)
    if width < min_size or height < min_size:
        return None

    pad_x = width * padding
    pad_y = height * padding

    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(image.width, int(round(x + width + pad_x)))
    y2 = min(image.height, int(round(y + height + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    if crop.width < min_size or crop.height < min_size:
        return None
    return crop


def extract_split(
    hf_split: str,
    output_split: str,
    per_class: int,
    output_dir: Path,
    padding: float,
    min_size: int,
    shuffle_buffer: int,
):
    print(f"\nStreaming BMD-45/{hf_split} -> {output_split}")

    dataset = load_dataset(
        DATASET_ID,
        split=hf_split,
        streaming=True,
    )
    dataset = dataset.shuffle(seed=SEED, buffer_size=shuffle_buffer)

    counts = Counter({target: 0 for target in TARGETS})
    frames_seen = 0

    for sample in dataset:
        frames_seen += 1
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")

        objects = sample.get("objects") or {}
        bboxes = objects.get("bbox") or []
        categories = objects.get("categories") or []

        for object_index, (bbox, category) in enumerate(zip(bboxes, categories)):
            name = category_name(category)
            target = CATEGORY_TO_TARGET.get(name or "")
            if target is None or counts[target] >= per_class:
                continue

            crop = padded_crop(
                image,
                bbox,
                padding=padding,
                min_size=min_size,
            )
            if crop is None:
                continue

            target_dir = output_dir / output_split / target
            target_dir.mkdir(parents=True, exist_ok=True)
            filename = (
                f"bmd45_{hf_split}_{frames_seen:06d}_"
                f"{object_index:02d}_{counts[target]:05d}.jpg"
            )
            crop.save(target_dir / filename, format="JPEG", quality=92)
            counts[target] += 1

        if all(counts[target] >= per_class for target in TARGETS):
            break

        if frames_seen % 250 == 0:
            state = ", ".join(f"{k}={counts[k]}" for k in TARGETS)
            print(f"Frames leídos: {frames_seen} | {state}")

    print(f"Frames leídos: {frames_seen}")
    for target in TARGETS:
        print(f"  {target:4s}: {counts[target]}/{per_class}")

    missing = [target for target in TARGETS if counts[target] < per_class]
    if missing:
        print(
            "AVISO: no se alcanzó la cuota de: " + ", ".join(missing) + ". "
            "Podés continuar igualmente o bajar --train-per-class/--test-per-class."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Extrae crops car/SUV/van de BMD-45 mediante streaming."
    )
    parser.add_argument("--output-dir", type=Path, default=BMD45_DIR)
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--test-per-class", type=int, default=200)
    parser.add_argument("--padding", type=float, default=0.05)
    parser.add_argument("--min-size", type=int, default=48)
    parser.add_argument("--shuffle-buffer", type=int, default=2000)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    extract_split(
        hf_split="train",
        output_split="train",
        per_class=args.train_per_class,
        output_dir=args.output_dir,
        padding=args.padding,
        min_size=args.min_size,
        shuffle_buffer=args.shuffle_buffer,
    )
    # BMD-45 no publica anotaciones de su test. Usamos el val oficial como
    # nuestro pool de test externo.
    extract_split(
        hf_split="val",
        output_split="test",
        per_class=args.test_per_class,
        output_dir=args.output_dir,
        padding=args.padding,
        min_size=args.min_size,
        shuffle_buffer=args.shuffle_buffer,
    )

    print(f"\nCrops guardados en: {args.output_dir}")
    print("Siguiente paso: python prepare_dataset.py --clean --max-per-class 1200")


if __name__ == "__main__":
    main()
