# src/ocr_pipeline.py
import sys
from pathlib import Path
import subprocess
import json
import numpy as np
from src.layout.postprocess_layout import reading_order_boxes


def run(cmd):
    print(">>", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def main(image: str, out_root: str = "data/crops", ckpt: str | None = None):
    image = Path(image)
    if not image.exists():
        raise FileNotFoundError(image)

    # 1) crop + geometry (detector)
    run([sys.executable, "-m", "src.detection.crop_rois", str(image), out_root])

    crops_dir = Path(out_root) / image.stem
    boxes_path = crops_dir / "boxes.json"
    if not boxes_path.exists():
        raise FileNotFoundError(boxes_path)

    with open(boxes_path, "r", encoding="utf-8") as f:
        boxes_meta = json.load(f)

    boxes = [np.array(bm["box"], dtype=int) for bm in boxes_meta]


    ordered_boxes, lines = reading_order_boxes(boxes)

    # Flatten indices for recognition pass
    ordered_indices = []
    for ln in lines:
        ordered_indices.extend(ln)

    crop_paths = [crops_dir / f"{image.stem}_{i:04d}.jpg" for i in ordered_indices]

    # 2) Recognize each crop
    results_path = crops_dir / "ocr.txt"
    preds = {}  # crop_name -> pred_text
    confs = {}  # crop_name -> conf_val (float)

    with open(results_path, "w", encoding="utf-8") as out:
        for crop_path in crop_paths:
            if not crop_path.exists():
                continue

            cmd = [sys.executable, "-m", "src.recognition.predict_image", "--image", str(crop_path)]
            if ckpt:
                cmd += ["--ckpt", ckpt]

            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                print("\n=== predict_image FAILED ===")
                print("CMD:", " ".join(cmd))
                print("STDOUT:\n", p.stdout)
                print("STDERR:\n", p.stderr)
                raise SystemExit(p.returncode)

            stdout_lines = (p.stdout or "").splitlines()

            pred_text = ""
            conf_val = None

            for s in stdout_lines:
                s = s.strip()
                if s.startswith("PRED"):
                    pred_text = s.split(":", 1)[1].strip()
                elif s.startswith("CONF"):
                    try:
                        conf_val = float(s.split(":", 1)[1].strip())
                    except Exception:
                        conf_val = None

            preds[crop_path.name] = pred_text
            if conf_val is not None:
                confs[crop_path.name] = conf_val

            if conf_val is None:
                out.write(f"{crop_path.name}\t{pred_text}\n")
            else:
                out.write(f"{crop_path.name}\t{pred_text}\t{conf_val:.4f}\n")

    print("Saved word-level OCR:", results_path)

    # 3) Build line-level text using `lines`
    sentences = []
    for ln in lines:
        words = []
        for idx in ln:
            crop_name = f"{image.stem}_{idx:04d}.jpg"
            w = preds.get(crop_name, "")
            if w:
                words.append(w)
        if words:
            sentences.append(" ".join(words))

    lines_path = crops_dir / "ocr_lines.txt"
    with open(lines_path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")

    print("Saved line-level OCR:", lines_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.ocr_pipeline <image> [out_root] [ckpt]")
        sys.exit(1)

    image = sys.argv[1]
    out_root = sys.argv[2] if len(sys.argv) >= 3 else "data/crops"
    ckpt = sys.argv[3] if len(sys.argv) >= 4 else None
    main(image, out_root, ckpt)
