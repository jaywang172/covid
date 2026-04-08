"""ImageFolder loading, optional morphology, Albumentations, and stratified splits."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder

from morphology import morph_pipeline_xray

# Project roots can contain folders such as lightning_logs or __pycache__;
# restrict ImageFolder to the three chest X-ray classes only.
_CANONICAL_CLASSES: Tuple[str, ...] = ("covid", "normal", "pneumonia")


class ChestThreeClassFolder(ImageFolder):
    """Scan only covid / normal / pneumonia folders and ignore all others."""

    @staticmethod
    def find_classes(directory: str | Path) -> Tuple[List[str], Dict[str, int]]:
        root = Path(directory)
        allowed = {c.lower() for c in _CANONICAL_CLASSES}
        found: List[str] = []
        for p in sorted(root.iterdir()):
            if not p.is_dir():
                continue
            if p.name.lower() not in allowed:
                continue
            found.append(p.name)
        if not found:
            raise FileNotFoundError(
                f"No {_CANONICAL_CLASSES} subfolders were found under {directory!s}; "
                "please place the images into covid, normal, and pneumonia folders."
            )
        order = {n.lower(): i for i, n in enumerate(_CANONICAL_CLASSES)}
        found.sort(key=lambda name: order.get(name.lower(), 99))
        class_to_idx = {c: i for i, c in enumerate(found)}
        return found, class_to_idx


def get_transforms(
    img_size: int,
    train: bool,
) -> A.Compose:
    if train:
        return A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.Rotate(limit=10, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                A.GaussNoise(p=0.15),
                A.Normalize(mean=(0.5,), std=(0.5,), max_pixel_value=255.0),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.5,), std=(0.5,), max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )


class ChestXrayFolderDataset(Dataset):
    """
    Wrap an ImageFolder dataset with RGB-to-grayscale conversion,
    optional morphology, and tensor output in [1, H, W] format.
    """

    def __init__(
        self,
        folder: ImageFolder,
        transform: A.Compose,
        use_morphology: bool = False,
    ):
        self.folder = folder
        self.transform = transform
        self.use_morphology = use_morphology

    def __len__(self) -> int:
        return len(self.folder)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        pil, label = self.folder[index]
        rgb = np.array(pil.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if self.use_morphology:
            gray = morph_pipeline_xray(gray)
        augmented = self.transform(image=gray)
        image = augmented["image"]
        if image.ndim == 2:
            image = image.unsqueeze(0)
        elif image.shape[0] != 1:
            image = image[:1]
        return image, int(label)


def stratified_indices(
    targets: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build train/val/test indices from the full target vector.
    The test split is created first, then the validation split is taken from the remainder.
    If any class is too small for stratification, the function falls back to random splitting.
    """
    n = len(targets)
    indices = np.arange(n)
    n_classes = int(targets.max()) + 1 if targets.size else 0
    counts = np.bincount(targets, minlength=n_classes)
    strat_outer = targets if int(counts.min()) >= 2 else None
    n_test = int(np.ceil(n * test_size)) if isinstance(test_size, float) and test_size < 1.0 else int(test_size)
    if strat_outer is not None and n_test < n_classes:
        strat_outer = None
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=strat_outer,
        random_state=seed,
    )
    rel_val = val_size / (1.0 - test_size)
    tv_targets = targets[train_val_idx]
    tv_counts = np.bincount(tv_targets, minlength=n_classes)
    strat_inner = tv_targets if int(tv_counts.min()) >= 2 else None
    n_tv = len(train_val_idx)
    n_val = int(np.ceil(n_tv * rel_val)) if rel_val < 1.0 else int(rel_val)
    if strat_inner is not None and n_val < n_classes:
        strat_inner = None
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=rel_val,
        stratify=strat_inner,
        random_state=seed,
    )
    return train_idx, val_idx, test_idx


def make_loaders(
    data_root: str,
    img_size: int,
    batch_size: int,
    num_workers: int,
    use_morphology: bool,
    seed: int = 42,
    test_frac: float = 0.15,
    val_frac: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader, ImageFolder, list[str]]:
    base = ChestThreeClassFolder(data_root)
    classes = base.classes
    targets = np.array(base.targets)
    train_idx, val_idx, test_idx = stratified_indices(targets, test_size=test_frac, val_size=val_frac, seed=seed)

    train_ds = ChestXrayFolderDataset(
        base,
        get_transforms(img_size, train=True),
        use_morphology=use_morphology,
    )
    val_ds = ChestXrayFolderDataset(
        base,
        get_transforms(img_size, train=False),
        use_morphology=use_morphology,
    )
    test_ds = ChestXrayFolderDataset(
        base,
        get_transforms(img_size, train=False),
        use_morphology=use_morphology,
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        Subset(train_ds, train_idx.tolist()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        Subset(val_ds, val_idx.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        Subset(test_ds, test_idx.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, test_loader, base, classes
