from __future__ import annotations
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config as cfg
from src.data.dataset import OCRDataset, default_transform
from src.data.charset import id2char as id2char_94, VOCAB_SIZE as VOCAB_94


# ---- YOUR CRNN ARCH ----
class CRNN(nn.Module):
    def __init__(self, img_h=32, num_channels=1, num_classes=10, hidden_size=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(num_channels, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            nn.Conv2d(512, 512, 2, 1, 0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        conv = self.cnn(x)                   # [B,512,1,W]
        b, c, h, w = conv.size()
        conv = conv.permute(0, 3, 1, 2)      # [B,W,512,1]
        conv = conv.reshape(b, w, c * h)     # [B,W,512]
        out, _ = self.rnn(conv)              # [B,W,2H]
        out = self.dropout(out)
        out = self.fc(out)                   # [B,W,num_classes]
        return out


def to_grayscale_tensor(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4 and x.size(1) == 3:
        x = x.mean(dim=1, keepdim=True)
    return x


def decode_with_charset(best_ids: torch.Tensor, id2char: dict[int, str]) -> list[str]:
    # best_ids: [B,W]
    texts = []
    for seq in best_ids:
        prev = None
        chars = []
        for idx in seq.tolist():
            if idx == 0:
                prev = None
                continue
            if prev == idx:
                continue
            prev = idx
            chars.append(id2char.get(idx, ""))
        texts.append("".join(chars))
    return texts


def decode_as_ids(best_ids: torch.Tensor) -> list[str]:
    # fallback when charset is unknown (e.g., old 96-class model)
    texts = []
    for seq in best_ids:
        prev = None
        out = []
        for idx in seq.tolist():
            if idx == 0:
                prev = None
                continue
            if prev == idx:
                continue
            prev = idx
            out.append(str(idx))
        texts.append(" ".join(out))
    return texts


@torch.no_grad()
def eval_split(model, loader, device, id2char=None, max_batches: int | None = None):
    model.eval()
    total = 0
    correct = 0

    for b_idx, (imgs, texts) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break

        imgs = to_grayscale_tensor(imgs.to(device))
        logits = model(imgs)                 # [B,W,C]
        best_ids = logits.log_softmax(-1).argmax(-1)  # [B,W]

        if id2char is None:
            preds = decode_as_ids(best_ids)
        else:
            preds = decode_with_charset(best_ids, id2char)

        for gt, pr in zip(texts, preds):
            total += 1
            if gt == pr:
                correct += 1

    acc = correct / total if total else 0.0
    return acc, correct, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["val", "train"], default="val")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--max_batches", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_txt = cfg.VAL_TXT if args.split == "val" else cfg.TRAIN_TXT
    if not split_txt.exists():
        raise SystemExit(f"Missing split file: {split_txt}. Run: python -m src.split_data")

    ds = OCRDataset(split_txt, cfg.WORD_IMG_DIR, default_transform())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    # Load checkpoint state_dict
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    # strip possible "module." prefix
    new_state = {k.replace("module.", ""): v for k, v in state.items()}

    if "fc.weight" not in new_state:
        raise SystemExit("Checkpoint missing fc.weight; cannot infer num_classes.")

    ckpt_classes = int(new_state["fc.weight"].shape[0])

    # Build model with checkpoint classes (so it loads cleanly)
    model = CRNN(num_channels=1, num_classes=ckpt_classes).to(device)
    model.load_state_dict(new_state, strict=True)
    print(f"Loaded CRNN ckpt successfully | ckpt_classes={ckpt_classes}")

    # Choose charset for decoding
    # If classes == current VOCAB (94), decode with current charset.
    # Otherwise, we cannot decode to correct chars without the original charset.
    if ckpt_classes == VOCAB_94:
        id2char = id2char_94
        print("Decoding with current TextVision charset (94 classes).")
    else:
        id2char = None
        print("WARNING: ckpt_classes != current VOCAB_SIZE. Charset is unknown for this checkpoint.")
        print("         Exact-match vs GT will be meaningless. Showing ID-based decode instead.")
        print("         To evaluate fairly, you must provide the original 96-class charset mapping used in training.")

    max_batches = None if args.max_batches == 0 else args.max_batches
    acc, correct, total = eval_split(model, loader, device, id2char=id2char, max_batches=max_batches)

    print(f"CRNN Custom | split={args.split} | acc={acc:.4f} ({correct}/{total})")


if __name__ == "__main__":
    main()
