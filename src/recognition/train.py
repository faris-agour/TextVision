# train.py
# Train CRNN + CTC on word_dataset (crops). Headless-safe.

from __future__ import annotations
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config as cfg
from src.data.dataset import OCRDataset, default_transform
from .model import ResNetCRNN
from src.data.charset import char2id, id2char, VOCAB_SIZE

def encode_texts(texts, T):
    all_targets = []
    target_lengths = []
    keep = []

    for i, t in enumerate(texts):
        seq = [char2id[c] for c in t if c in char2id]
        if len(seq) == 0 or len(seq) > T:
            continue
        keep.append(i)
        all_targets.extend(seq)
        target_lengths.append(len(seq))

    return keep, all_targets, target_lengths

def train_one_epoch(model, loader, optimizer, ctc_loss, device):
    model.train()
    total_loss = 0.0
    num_batches = 0
    skipped = 0

    for imgs, texts in loader:
        imgs = imgs.to(device)

        preds = model(imgs)                 # [B,W,C]
        preds = preds.log_softmax(dim=-1)   # required
        preds = preds.permute(1,0,2)        # [T,B,C]
        T = preds.size(0)

        keep, all_targets, target_lengths = encode_texts(texts, T)
        if len(keep) == 0:
            skipped += 1
            continue

        preds = preds[:, keep, :]
        labels = torch.tensor(all_targets, dtype=torch.long, device=device)
        label_lengths = torch.tensor(target_lengths, dtype=torch.long, device="cpu")
        input_lengths = torch.full((len(keep),), preds.size(0), dtype=torch.long, device="cpu")

        loss = ctc_loss(preds, labels, input_lengths, label_lengths)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches), skipped

@torch.no_grad()
def validate(model, loader, ctc_loss, device):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    skipped = 0

    for imgs, texts in loader:
        imgs = imgs.to(device)

        preds = model(imgs)
        preds = preds.log_softmax(dim=-1)
        preds = preds.permute(1,0,2)
        T = preds.size(0)

        keep, all_targets, target_lengths = encode_texts(texts, T)
        if len(keep) == 0:
            skipped += 1
            continue

        preds = preds[:, keep, :]
        labels = torch.tensor(all_targets, dtype=torch.long, device=device)
        label_lengths = torch.tensor(target_lengths, dtype=torch.long, device="cpu")
        input_lengths = torch.full((len(keep),), preds.size(0), dtype=torch.long, device="cpu")

        loss = ctc_loss(preds, labels, input_lengths, label_lengths)
        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(1, num_batches), skipped

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not cfg.TRAIN_TXT.exists() or not cfg.VAL_TXT.exists():
        raise SystemExit("Missing train/val splits. Run: python -m src.split_data")

    tfm = default_transform()
    train_ds = OCRDataset(cfg.TRAIN_TXT, cfg.WORD_IMG_DIR, tfm)
    val_ds   = OCRDataset(cfg.VAL_TXT, cfg.WORD_IMG_DIR, tfm)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    model = ResNetCRNN(num_classes=VOCAB_SIZE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    cfg.CKPT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        tr_loss, tr_skip = train_one_epoch(model, train_loader, optimizer, ctc_loss, device)
        va_loss, va_skip = validate(model, val_loader, ctc_loss, device)

        print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={tr_loss:.4f} (skipped_batches={tr_skip}) | val_loss={va_loss:.4f} (skipped_batches={va_skip})")

        ckpt = cfg.CKPT_DIR / f"crnn_epoch{epoch:03d}.pth"
        torch.save(model.state_dict(), ckpt)

if __name__ == "__main__":
    main()
