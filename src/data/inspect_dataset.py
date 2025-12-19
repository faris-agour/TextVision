# inspect_dataset.py
# Visualize a few raw images and their polygons. Saves output to preview.png (headless safe).

from __future__ import annotations
import argparse, json, random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

from . import config as cfg
from .utils import find_image_for_stem

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train","test"], default="train")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", type=str, default="preview.png")
    args = ap.parse_args()

    data_dir = cfg.RAW_TRAIN_DIR if args.split == "train" else cfg.RAW_TEST_DIR
    json_files = list(Path(data_dir).glob("*.json"))
    if not json_files:
        raise SystemExit(f"No JSON files found in: {data_dir}")

    random.shuffle(json_files)
    json_files = json_files[:args.n]

    cols = 4
    rows = (len(json_files) + cols - 1) // cols
    plt.figure(figsize=(4*cols, 4*rows))

    for i, jp in enumerate(json_files, start=1):
        stem = jp.stem
        img_path = find_image_for_stem(Path(data_dir), stem)
        if img_path is None:
            continue

        img = Image.open(img_path).convert("RGB")
        ann = json.loads(jp.read_text(encoding="utf-8"))

        ax = plt.subplot(rows, cols, i)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(img_path.name, fontsize=9)

        # Expect list of dicts: {"text": "...", "polygon": {...}}
        for a in ann:
            poly = a.get("polygon", {})
            pts = [
                (poly.get("x0",0), poly.get("y0",0)),
                (poly.get("x1",0), poly.get("y1",0)),
                (poly.get("x2",0), poly.get("y2",0)),
                (poly.get("x3",0), poly.get("y3",0)),
            ]
            ax.add_patch(Polygon(pts, fill=False, linewidth=1))

    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
