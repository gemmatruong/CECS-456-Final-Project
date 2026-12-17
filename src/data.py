"""PyTorch Dataset and transforms.

Training images get random augmentation (applied on the fly, every epoch).
Validation and test images get a fixed, deterministic resize + normalisation.
"""
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.utils import PROJECT_ROOT, project_path


def build_transforms(cfg, train):
    size = cfg["data"]["image_size"]
    normalize = T.Normalize(cfg["data"]["mean"], cfg["data"]["std"])
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # no hue shift: colour is a disease cue
            T.ToTensor(),
            normalize,
        ])
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        normalize,
    ])


class LeafDataset(Dataset):
    def __init__(self, frame, transform):
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(PROJECT_ROOT / self.paths[idx]) as img:
            img = img.convert("RGB")
        return self.transform(img), self.labels[idx], idx


def load_manifest(cfg):
    return pd.read_csv(project_path(cfg["paths"]["manifest"]))


def make_loader(cfg, frame, train, batch_size=None, num_workers=None, seed=None):
    """DataLoader for one split. Only the training loader shuffles and augments."""
    ds = LeafDataset(frame.reset_index(drop=True), build_transforms(cfg, train))
    nw = cfg["data"]["num_workers"] if num_workers is None else num_workers
    g = torch.Generator()
    g.manual_seed(cfg["seed"] if seed is None else seed)
    return DataLoader(
        ds,
        batch_size=batch_size or cfg["train"]["batch_size"],
        shuffle=train,
        num_workers=nw,
        persistent_workers=nw > 0,
        generator=g,
        pin_memory=torch.cuda.is_available(),
    )
