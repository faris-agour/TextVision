# build_word_dataset.py
# Create word crops dataset from raw train/test folders (images + json).
# Outputs: data/word_dataset/images and labels.txt (filename\ttext\tcounter)

from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
from PIL import Image

from src import config as cfg
from src.utils import ensure_dir, find_image_for_stem, polygon_to_bbox, sanitize_text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train","test"], default="train")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    data_dir = cfg.RAW_TRAIN_DIR if args.split == "train" else cfg.RAW_TEST_DIR

    out_dir = cfg.WORD_DATASET_DIR if args.split == "train" else (cfg.ROOT / "data" / "word_dataset_test")
    out_img_dir = out_dir / "images"
    labels_file = out_dir / "labels.txt"

    if args.overwrite and out_dir.exists():
        shutil.rmtree(out_dir)

    ensure_dir(out_img_dir)

    json_files = sorted(Path(data_dir).glob("*.json"))
    if not json_files:
        raise SystemExit(f"No JSON files found in: {data_dir}")

    counter = 0
    with open(labels_file, "w", encoding="utf-8") as lf:
        for jp in json_files:
            stem = jp.stem
            img_path = find_image_for_stem(Path(data_dir), stem)
            if img_path is None:
                continue

            img = Image.open(img_path).convert("RGB")
            ann = json.loads(jp.read_text(encoding="utf-8"))

            for a in ann:
                text = sanitize_text(a.get("text",""))
                if not text:
                    continue

                # Skip special placeholder tokens like %math%, %SC%
                if text.startswith("%") and text.endswith("%"):
                    continue
                poly = a.get("polygon", {})
                x1,y1,x2,y2 = polygon_to_bbox(poly)

                # Clamp to image bounds
                x1 = max(0, min(x1, img.width-1))
                x2 = max(1, min(x2, img.width))
                y1 = max(0, min(y1, img.height-1))
                y2 = max(1, min(y2, img.height))

                if x2 <= x1 or y2 <= y1:
                    continue
                if (x2 - x1) < 4 or (y2 - y1) < 4:
                    continue

                crop = img.crop((x1,y1,x2,y2))
                out_name = f"{stem}_{counter}.jpg"
                crop.save(out_img_dir / out_name)

                lf.write(f"{out_name}\t{text}\t{counter}\n")
                counter += 1
                if counter % 5000 == 0 and counter > 0:
                    print(f"Progress: {counter} crops...")

    print(f"Dataset ready: {out_dir}")
    print(f"Total crops: {counter}")
    print(f"Labels: {labels_file}")

if __name__ == "__main__":
    main()
