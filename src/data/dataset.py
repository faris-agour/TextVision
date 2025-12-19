#dataset.py
from __future__ import annotations
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import torchvision.transforms as T

class OCRDataset(Dataset):
    def __init__(self, labels_path: Path, img_dir: Path, transform=None):
        self.img_dir = Path(img_dir)
        self.transform = transform

        with open(labels_path, "r", encoding="utf-8") as f:
            # filename \t text \t counter
            self.lines = [l.rstrip("\n").split("\t") for l in f if l.strip()]

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        filename, text = self.lines[idx][0], self.lines[idx][1]
        img_path = self.img_dir / filename

        img = Image.open(img_path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, text

def default_transform():
    return T.Compose([
        T.Resize((32, 128)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])
