from pathlib import Path
import shutil

import kagglehub


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def main():
    print("Descargando dataset...")

    downloaded_path = Path(
        kagglehub.dataset_download(
            "ilhamhasib/vehicle-classification-dataset"
        )
    )

    print(f"Dataset descargado en: {downloaded_path}")

    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for item in downloaded_path.iterdir():
        destination = RAW_DIR / item.name

        if item.is_dir():
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)

    print(f"Dataset copiado a: {RAW_DIR}")


if __name__ == "__main__":
    main()