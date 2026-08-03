import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder

from config import BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

# Extensiones de imagen reconocidas (mismo set que prepare_dataset.py /
# prepare_custom.py). Filtra falsos positivos de archivos sueltos.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Hint de preparación del dataset (espejo de prepare_dataset.py:88-92).
DEFAULT_PREP_HINT = "Ejecutá primero: python prepare_dataset.py --clean --max-per-class 1000"
# Hint para el pipeline custom (prepare_custom.py genera data/custom).
CUSTOM_PREP_HINT = "Ejecutá primero: python prepare_custom.py"


def _has_image(split_dir: Path) -> bool:
    """Devuelve True si el directorio contiene al menos un archivo de imagen.

    Busca con rglob (encuentra imágenes anidadas split/clase/img, como espera
    ImageFolder) y corta en la primera coincidencia. La verificación de
    extensión evita falsos positivos por archivos que no son imágenes.
    """
    for candidate in split_dir.rglob("*"):
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return True
    return False


def ensure_dataset_ready(base_dir, splits=("train", "val", "test"), hint=None):
    """Pre-flight check del dataset antes de construir cualquier ImageFolder/DataLoader.

    Verificación pura de filesystem (pathlib) — sin torch/torchvision, sin
    DataLoader y sin spawn de workers, por lo que es segura para ejecutarse
    en el proceso main. En caso de fallo imprime un mensaje amigable en
    stderr y lanza RuntimeError (NUNCA FileNotFoundError), con el hint de
    preparación correspondiente.

    Args:
        base_dir: raíz del dataset con un subdirectorio por split (layout ImageFolder).
        splits: nombres de splits a verificar. Default: train+val+test.
                ``("test",)`` permite uso solo-evaluación.
        hint: mensaje de ayuda opcional. Default: DEFAULT_PREP_HINT.

    Returns:
        None en éxito (silencioso).
    """
    hint = hint or DEFAULT_PREP_HINT
    base = Path(base_dir)
    if not base.is_dir():
        msg = f"No encontré el dataset en {base}. {hint}"
        print(msg, file=sys.stderr)
        raise RuntimeError(msg)
    for split in splits:
        split_dir = base / split
        if not split_dir.is_dir():
            msg = f"Falta el split '{split}' en {base}. {hint}"
            print(msg, file=sys.stderr)
            raise RuntimeError(msg)
        if not _has_image(split_dir):
            msg = f"El split '{split}' en {base} no tiene imágenes. {hint}"
            print(msg, file=sys.stderr)
            raise RuntimeError(msg)


class MixupCollate:
    """Collate function con Mixup, serializable para multiprocessing en Windows.

    Una closure (función local) no puede picklarse con el método 'spawn' que
    usa Windows (y Python 3.14+ en general). Esta clase reemplaza la closure
    y es completamente picklable porque no captura variables del entorno externo.

    Mixup mezcla pares aleatorios de imágenes y etiquetas con un coeficiente
    λ ~ Beta(alpha, alpha). Suaviza las fronteras entre clases ambiguas
    (car ↔ SUV, car ↔ pickup) y mejora la calibración de confianza del modelo.
    """

    def __init__(self, alpha: float, num_classes: int):
        self.alpha = alpha
        self.num_classes = num_classes

    def __call__(self, batch):
        images, labels = zip(*batch)
        images = torch.stack(images)
        labels = torch.tensor(labels, dtype=torch.long)

        labels_oh = torch.zeros(len(labels), self.num_classes)
        labels_oh.scatter_(1, labels.unsqueeze(1), 1.0)

        lam = float(np.random.beta(self.alpha, self.alpha))
        idx = torch.randperm(len(images))

        mixed_images = lam * images + (1 - lam) * images[idx]
        mixed_labels = lam * labels_oh + (1 - lam) * labels_oh[idx]

        return mixed_images, mixed_labels


class LowResSimulation:
    """Simula crops CCTV low-res: downscale a lado menor [min_side,max_side]
    y upscale al tamaño original. Espeja realtime.preprocess_crop
    (INTER_AREA down / INTER_CUBIC up, round() en ambos ejes).
    PIL(RGB)->PIL(RGB); picklable (sin lambdas)."""

    def __init__(self, p: float = 0.5, min_side: int = 32, max_side: int = 120):
        self.p = p
        self.min_side = min_side
        self.max_side = max_side

    def __call__(self, img):
        if np.random.random() >= self.p:
            return img
        arr = np.asarray(img)                      # PIL RGB -> HxWx3 uint8
        h, w = arr.shape[:2]
        target = int(np.random.randint(self.min_side, self.max_side + 1))
        scale = target / min(h, w)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        small = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)   # down
        up_scale = min(h, w) / min(nh, nw)                                # >= 1
        uw, uh = max(1, round(nw * up_scale)), max(1, round(nh * up_scale))
        up = cv2.resize(small, (uw, uh), interpolation=cv2.INTER_CUBIC)   # up
        return Image.fromarray(up)


def train_transform():
    return transforms.Compose([
        # Recorte más agresivo: simula ver el vehículo parcialmente (ocluido,
        # cortado por bordes del frame) como pasa en video CCTV real.
        # IMPORTANTE: primero resize preservando aspecto, luego crop aleatorio.
        # Así el modelo entrena mayormente con proporciones reales del vehículo.
        transforms.Resize(int(IMG_SIZE * 1.15)),  # escala lado menor, preserva ratio
        transforms.RandomCrop(IMG_SIZE),           # recorte aleatorio sin deformar
        transforms.RandomHorizontalFlip(p=0.5),
        # Más deformación de perspectiva para simular ángulo de cámara elevada.
        transforms.RandomPerspective(
            distortion_scale=0.30,
            p=0.40,
        ),
        transforms.RandomRotation(12),
        # Simula la degradación del path de serving: los crops reales CCTV de
        # 40-100px llegan al clasificador upscaleados a IMG_SIZE. Degrada la
        # resolución de entrenamiento con la MISMA política de interpolación
        # que realtime.preprocess_crop (INTER_AREA down / INTER_CUBIC up).
        # La clase maneja su propio p=0.5: NO envolver en RandomApply.
        LowResSimulation(),
        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.30,
                contrast=0.30,
                saturation=0.25,
                hue=0.05,
            )
        ], p=0.75),
        # Simula motion blur y baja resolución de cámaras CCTV.
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.5)),
        ], p=0.40),
        # Sharpness aleatoria: algunas cámaras sobre-afilan la imagen.
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.15),
        transforms.RandomAutocontrast(p=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        # Erasing: simula partes del vehículo ocluidas por otros objetos.
        transforms.RandomErasing(
            p=0.35,
            scale=(0.02, 0.15),
            ratio=(0.3, 3.3),
        ),
    ])


def eval_transform():
    """Transforma para validación/test preservando las proporciones del vehículo.

    IMPORTANTE: NO usar Resize((H, W)) — eso aplasta/estira y destruye la info
    de proporción (alto/ancho) que es la feature clave para distinguir car, SUV
    y pickup. En cambio: escalar el lado menor y recortar el centro.
    """
    return transforms.Compose([
        transforms.Resize(IMG_SIZE),       # escala el lado menor a IMG_SIZE, preserva ratio
        transforms.CenterCrop(IMG_SIZE),   # recorta el centro sin deformar proporciones
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def mixup_collate(alpha: float = 0.3, num_classes: int = 4) -> MixupCollate:
    """Atajo para crear un MixupCollate. Mantenido por compatibilidad."""
    return MixupCollate(alpha=alpha, num_classes=num_classes)


def make_loaders(base_dir: Path, batch_size: int = BATCH_SIZE, mixup_alpha: float = 0.0):
    train_ds = ImageFolder(base_dir / "train", transform=train_transform())
    val_ds = ImageFolder(base_dir / "val", transform=eval_transform())
    test_ds = ImageFolder(base_dir / "test", transform=eval_transform())

    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise RuntimeError("Las clases de train/val/test no coinciden")

    num_classes = len(train_ds.classes)
    common = dict(
        batch_size=batch_size,
        num_workers=2,
        persistent_workers=False,
    )
    # MixupCollate es una clase (picklable) — compatible con multiprocessing spawn.
    train_collate = MixupCollate(mixup_alpha, num_classes) if mixup_alpha > 0 else None
    train_loader = DataLoader(
        train_ds, shuffle=True, collate_fn=train_collate, **common
    )
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader


def make_combined_loaders(
    base_dirs: list[Path],
    batch_size: int = BATCH_SIZE,
    custom_weight: float = 1.0,
    mixup_alpha: float = 0.0,
):
    """Combina datasets de múltiples directorios con oversampling opcional.

    El primer directorio se considera el "base" (weight=1.0). Los demás reciben
    ``custom_weight`` como factor de muestreo para que no se pierdan entre el
    dataset más grande.
    """
    train_datasets: list[ImageFolder] = []
    val_datasets: list[ImageFolder] = []
    test_datasets: list[ImageFolder] = []

    reference_classes: list[str] | None = None

    for i, base_dir in enumerate(base_dirs):
        train_dir = base_dir / "train"
        val_dir = base_dir / "val"
        test_dir = base_dir / "test"

        if not train_dir.exists():
            print(f"AVISO: {train_dir} no existe, se omite.")
            continue

        # Los datasets secundarios (custom) pueden tener clases vacías si
        # todavía no se etiquetaron suficientes tracks.  allow_empty evita
        # que ImageFolder lance FileNotFoundError en esos casos.
        allow_empty = i > 0
        t_ds = ImageFolder(train_dir, transform=train_transform(), allow_empty=allow_empty)
        v_ds = ImageFolder(val_dir, transform=eval_transform(), allow_empty=allow_empty)
        te_ds = ImageFolder(test_dir, transform=eval_transform(), allow_empty=allow_empty)

        if len(t_ds) == 0:
            print(f"AVISO: {train_dir} no tiene imágenes, se omite.")
            continue

        if reference_classes is None:
            reference_classes = t_ds.classes
        else:
            if t_ds.classes != reference_classes:
                raise RuntimeError(
                    f"Clases de {base_dir} ({t_ds.classes}) no coinciden con "
                    f"las de referencia ({reference_classes})"
                )

        print(f"  {base_dir.name}: train={len(t_ds)} val={len(v_ds)} test={len(te_ds)}")
        train_datasets.append(t_ds)
        val_datasets.append(v_ds)
        test_datasets.append(te_ds)

    if not train_datasets:
        raise RuntimeError("No se encontró ningún dataset válido.")

    # Construir sampler con pesos para oversampling del dataset custom.
    sample_weights: list[float] = []
    for i, ds in enumerate(train_datasets):
        weight = custom_weight if i > 0 else 1.0
        sample_weights.extend([weight] * len(ds))

    combined_train = ConcatDataset(train_datasets)
    combined_val = ConcatDataset(val_datasets)
    combined_test = ConcatDataset(test_datasets)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    num_classes = len(reference_classes) if reference_classes else 4
    train_collate = MixupCollate(mixup_alpha, num_classes) if mixup_alpha > 0 else None
    common = dict(
        batch_size=batch_size,
        num_workers=2,
        persistent_workers=False,
    )
    train_loader = DataLoader(
        combined_train, sampler=sampler, collate_fn=train_collate, **common
    )
    val_loader = DataLoader(combined_val, shuffle=False, **common)
    test_loader = DataLoader(combined_test, shuffle=False, **common)

    # Crear objetos proxy para que .classes funcione.
    combined_train.classes = reference_classes  # type: ignore[attr-defined]
    combined_val.classes = reference_classes  # type: ignore[attr-defined]
    combined_test.classes = reference_classes  # type: ignore[attr-defined]

    return (
        combined_train,
        combined_val,
        combined_test,
        train_loader,
        val_loader,
        test_loader,
    )
