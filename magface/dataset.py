"""Loads a face dataset laid out as one folder per identity:

    data_dir/
        person_a/*.jpg
        person_b/*.jpg
        ...

Run `python -m magface.align` first if these images aren't already 112x112
aligned crops -- see align.py.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

IMAGE_SIZE = 112
NORM_MEAN = [0.5, 0.5, 0.5]
NORM_STD = [0.5, 0.5, 0.5]


def build_transforms(train):
    ops = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        ops.append(transforms.RandomHorizontalFlip())
    ops += [transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)]
    return transforms.Compose(ops)


def build_dataloaders(data_dir, batch_size=64, val_split=0.1, num_workers=4, seed=42):
    """Returns (train_loader, val_loader, class_to_idx).

    Uses torchvision.datasets.ImageFolder, so `data_dir` must contain one
    sub-folder per identity. The split is a plain random split (not
    stratified per-identity) -- fine for a first pass; re-balance yourself
    if some identities have very few images.
    """
    full_train = datasets.ImageFolder(data_dir, transform=build_transforms(train=True))
    full_eval = datasets.ImageFolder(data_dir, transform=build_transforms(train=False))

    n_val = max(1, int(len(full_train) * val_split))
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(range(len(full_train)), [n_train, n_val], generator=generator)

    train_set = torch.utils.data.Subset(full_train, list(train_indices))
    val_set = torch.utils.data.Subset(full_eval, list(val_indices))

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, full_train.class_to_idx
