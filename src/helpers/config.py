from pathlib import Path

# Project root (the folder that contains src/, data/, notebooks/)
ROOT = Path(__file__).resolve().parents[1]

# Raw dataset folders (contain images + json)
RAW_TRAIN_DIR = ROOT / "data" / "train"
RAW_TEST_DIR  = ROOT / "data" / "test"

# Output word dataset
WORD_DATASET_DIR = ROOT / "data" / "word_dataset"
WORD_IMG_DIR     = WORD_DATASET_DIR / "images"
LABELS_FILE      = WORD_DATASET_DIR / "labels.txt"

# Splits
TRAIN_TXT = WORD_DATASET_DIR / "train.txt"
VAL_TXT   = WORD_DATASET_DIR / "val.txt"

# Checkpoints
CKPT_DIR  = ROOT / "data" / "checkpoints"
