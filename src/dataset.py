"""Dataset loading and augmentation pipeline."""
import os
from pathlib import Path
from typing import Tuple, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image


class ASLTransforms:
    """Custom transforms for ASL dataset."""

    @staticmethod
    def get_train_transforms(image_size: int) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    @staticmethod
    def get_val_transforms(image_size: int) -> transforms.Compose:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


class ASLDataset(Dataset):
    """ASL Sign Language Dataset."""

    def __init__(self, root_dir: str, transform: Optional[transforms.Compose] = None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        self.classes = sorted([
            d.name for d in self.root_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}

        self.samples = self._collect_samples()
        print(f"[ASLDataset] Found {len(self.classes)} classes, {len(self.samples)} images")

    def _collect_samples(self) -> List[Tuple[str, int]]:
        samples = []
        extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in extensions:
                    samples.append((str(img_path), self.class_to_idx[class_name]))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def create_data_loaders(
    data_dir: str, image_size: int, batch_size: int,
    num_workers: int = 4, val_split: float = 0.15, test_split: float = 0.15,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:

    train_transform = ASLTransforms.get_train_transforms(image_size)
    val_transform = ASLTransforms.get_val_transforms(image_size)

    full_dataset = ASLDataset(data_dir, transform=train_transform)
    class_to_idx = full_dataset.class_to_idx

    total_size = len(full_dataset)
    test_size = int(total_size * test_split)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size - test_size

    train_ds, val_ds, test_ds = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    val_ds.dataset = ASLDataset(data_dir, transform=val_transform)
    test_ds.dataset = ASLDataset(data_dir, transform=val_transform)

    def create_subset(ds, transform):
        subset = ASLDataset(data_dir, transform=transform)
        subset.samples = [subset.samples[i] for i in ds.indices]
        return subset

    val_ds = create_subset(val_ds, val_transform)
    test_ds = create_subset(test_ds, val_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)

    print(f"\n[DataLoaders] Train: {len(train_loader.dataset)}, "
          f"Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")
    return train_loader, val_loader, test_loader, class_to_idx