# split_data.py
# Split labels.txt into train.txt and val.txt

from __future__ import annotations
import argparse, random
from pathlib import Path

from src import config as cfg
from src.utils import ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    labels_path = cfg.LABELS_FILE
    if not labels_path.exists():
        raise SystemExit(f"Missing labels file: {labels_path}. Run build_word_dataset first.")

    lines = labels_path.read_text(encoding="utf-8").splitlines()
    lines = [l for l in lines if l.strip()]

    random.seed(args.seed)
    random.shuffle(lines)

    n_train = int(args.train_ratio * len(lines))
    train_lines = lines[:n_train]
    val_lines = lines[n_train:]

    ensure_dir(cfg.WORD_DATASET_DIR)

    cfg.TRAIN_TXT.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    cfg.VAL_TXT.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    print(f"Saved: {cfg.TRAIN_TXT} ({len(train_lines)})")
    print(f"Saved: {cfg.VAL_TXT} ({len(val_lines)})")

if __name__ == "__main__":
    main()
