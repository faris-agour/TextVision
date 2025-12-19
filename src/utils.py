
#utils.py
from __future__ import annotations
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, List
import os

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def list_images(directory: Path) -> List[Path]:
    return [Path(root) / f
            for root, _, files in os.walk(directory)
            for f in files
            if f.lower().endswith(IMG_EXTS)]

def find_image_for_stem(directory: Path, stem: str) -> Optional[Path]:
    for ext in IMG_EXTS:
        p = directory / f"{stem}{ext}"
        if p.exists():
            return p
    return None

def polygon_to_bbox(poly: dict) -> Tuple[int,int,int,int]:
    xs = [poly["x0"], poly["x1"], poly["x2"], poly["x3"]]
    ys = [poly["y0"], poly["y1"], poly["y2"], poly["y3"]]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return int(x1), int(y1), int(x2), int(y2)

def sanitize_text(t: str) -> str:
    # Keep as-is; just strip outer whitespace
    return (t or "").strip()
