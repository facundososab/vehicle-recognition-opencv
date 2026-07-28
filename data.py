from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from config import BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


def train_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(6),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.20,
            hue=0.04,
        ),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(
            p=0.15,
            scale=(0.02, 0.12),
            ratio=(0.5, 2.0),
        ),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_loaders(base_dir: Path, batch_size: int = BATCH_SIZE):
    train_ds = ImageFolder(base_dir / "train", transform=train_transform())
    val_ds = ImageFolder(base_dir / "val", transform=eval_transform())
    test_ds = ImageFolder(base_dir / "test", transform=eval_transform())

    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise RuntimeError("Las clases de train/val/test no coinciden")

    common = dict(batch_size=batch_size, num_workers=2)
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader
