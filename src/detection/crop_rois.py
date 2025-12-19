#crop_rois.py
import sys
from pathlib import Path
import json
import numpy as np
import cv2
from PIL import Image
from craft_text_detector import Craft

def box_key(b):
    cx = float(b[:, 0].mean())
    cy = float(b[:, 1].mean())
    return (cy, cx)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def main(image_path: str, out_root: str = "data/crops"):
    image_path = Path(image_path)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)

    out_root = Path(out_root)
    out_dir = out_root / image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    pil_img = Image.open(image_path).convert("RGB")
    np_img = np.array(pil_img, dtype=np.uint8)
    h, w = np_img.shape[:2]

    craft = Craft(
        output_dir=None,
        crop_type="box",
        cuda=True,
        text_threshold=0.7,
        link_threshold=0.55,
        low_text=0.4,
    )

    pred = craft.detect_text(str(image_path))
    raw_boxes = pred.get("boxes", [])

    boxes = []
    for b in raw_boxes:
        if b is None:
            continue
        b = np.array(b)
        if b.shape == (8,):
            b = b.reshape((4, 2))
        if b.shape == (4, 2):
            boxes.append(b.astype(int))

    boxes = sorted(boxes, key=box_key)
    print(f"Detected boxes: {len(boxes)}")

    # save geometry
    boxes_meta = []
    for i, b in enumerate(boxes):
        boxes_meta.append({"id": i, "box": b.tolist()})

    with open(out_dir / "boxes.json", "w", encoding="utf-8") as jf:
        json.dump(boxes_meta, jf, indent=2)

    manifest_path = out_dir / "crops.txt"
    n_saved = 0

    from src.detection.warp_crop import warp_quad

    with open(manifest_path, "w", encoding="utf-8") as f:
        for i, b in enumerate(boxes):
            crop = warp_quad(np_img, b)
            if crop is None or crop.size == 0:
                continue

            crop_name = f"{image_path.stem}_{i:04d}.jpg"
            crop_path = out_dir / crop_name

            cv2.imwrite(str(crop_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            f.write(f"{crop_path}\n")
            n_saved += 1

    craft.unload_craftnet_model()
    craft.unload_refinenet_model()

    print(f"Saved {n_saved} crops to: {out_dir}")
    print(f"Manifest: {manifest_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.crop_rois <path_to_image> [out_root]")
        sys.exit(1)

    img = sys.argv[1]
    out_root = sys.argv[2] if len(sys.argv) >= 3 else "data/crops"
    main(img, out_root)
