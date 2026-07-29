import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path

from config import DOWNLOAD_DIR, RAW_DIR

# Enlace oficial expuesto por la página de MIO-TCD.
MIO_TCD_CLASSIFICATION_URL = (
    "https://tcd.miovision.com/static/dataset/MIO-TCD-Classification.tar"
)
ARCHIVE_NAME = "MIO-TCD-Classification.tar"


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        print(f"El archivo ya existe: {destination}")
        return

    print("Descargando MIO-TCD Classification...")
    print("Aviso: el dataset oficial completo es grande. Se descarga una sola vez.")

    with urllib.request.urlopen(url) as response, destination.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        last_report_mb = -100

        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break

            output.write(chunk)
            downloaded += len(chunk)
            downloaded_mb = downloaded // (1024 * 1024)

            if downloaded_mb - last_report_mb >= 100:
                last_report_mb = downloaded_mb
                if total:
                    percent = downloaded / total * 100
                    print(f"  {downloaded_mb} MB ({percent:.1f}%)")
                else:
                    print(f"  {downloaded_mb} MB")

    print(f"Descarga terminada: {destination}")


def is_safe_member(base_dir: Path, member_name: str) -> bool:
    target = (base_dir / member_name).resolve()
    base = base_dir.resolve()
    return target == base or base in target.parents


def extract_archive(archive: Path, destination: Path, force: bool) -> None:
    if destination.exists() and any(destination.iterdir()):
        if not force:
            raise RuntimeError(
                f"{destination} ya contiene archivos. "
                "Usá --force si querés reemplazarlos."
            )
        shutil.rmtree(destination)

    destination.mkdir(parents=True, exist_ok=True)
    print(f"Extrayendo en: {destination}")

    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        unsafe = [m.name for m in members if not is_safe_member(destination, m.name)]
        if unsafe:
            raise RuntimeError(f"El TAR contiene rutas inseguras: {unsafe[:3]}")
        tar.extractall(destination)

    print("Extracción terminada.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descarga e importa MIO-TCD Classification al proyecto."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help=(
            "Usar un MIO-TCD-Classification.tar ya descargado en vez de "
            "descargarlo de nuevo."
        ),
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="No borrar el TAR después de extraerlo.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reemplazar data/raw si ya contiene archivos.",
    )
    args = parser.parse_args()

    if args.archive is not None:
        archive = args.archive.expanduser().resolve()
        if not archive.exists():
            raise FileNotFoundError(f"No existe el archivo: {archive}")
        downloaded_by_script = False
    else:
        archive = DOWNLOAD_DIR / ARCHIVE_NAME
        download_file(MIO_TCD_CLASSIFICATION_URL, archive)
        downloaded_by_script = True

    extract_archive(archive, RAW_DIR, force=args.force)

    if downloaded_by_script and not args.keep_archive:
        archive.unlink(missing_ok=True)
        print(f"TAR eliminado para liberar espacio: {archive}")

    print(f"Dataset crudo disponible en: {RAW_DIR}")
    print(
        "Siguiente paso recomendado:\n"
        "  python prepare_dataset.py --clean --max-per-class 1200"
    )


if __name__ == "__main__":
    main()
