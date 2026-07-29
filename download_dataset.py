"""Descarga un dataset pequeño de carrocerías directamente dentro del proyecto.

Dataset: ademboukhris/cars-body-type-cropped
Clases originales: Convertible, Coupe, Hatchback, Pick-Up, SUV, Sedan, VAN.

No usa ~/.cache/kagglehub: output_dir apunta a data/raw.
"""

import argparse
import shutil

import kagglehub

from config import RAW_DIR

DATASET_ID = "ademboukhris/cars-body-type-cropped"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Borra data/raw antes de descargar.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza una nueva descarga aunque data/raw ya tenga contenido.",
    )
    args = parser.parse_args()

    if args.clean and RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Descargando {DATASET_ID}...")
    path = kagglehub.dataset_download(
        DATASET_ID,
        output_dir=str(RAW_DIR),
        force_download=args.force,
    )

    print(f"Dataset disponible en: {path}")
    print(f"Directorio esperado por el proyecto: {RAW_DIR}")


if __name__ == "__main__":
    main()
