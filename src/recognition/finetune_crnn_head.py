from __future__ import annotations
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config as cfg
from src.data.dataset import OCRDataset, default_transform
from src.data.charset import char2id, id2char, VOCAB_SIZE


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
        conv = self.cnn(x)  # [B,512,1,W]
        b, c, h, w = conv.size()
        conv = conv.permute(0, 3, 1, 2).reshape(b, w, c * h)  # [B,W,512]
        out, _ = self.rnn(conv)  # [B,W,2H]
        out = self.dropout(out)
        out = self.fc(out)       # [B,W,num_classes]
        return out


def encode_texts(texts, T):
    all_targets, target_lengths, keep = [], [], []
    for i, t in enumerate(texts):
        seq = [char2id[c] for c in t if c in char2id]
        if len(seq) == 0 or len(seq) > T:
            continue
        keep.append(i)
        all_targets.extend(seq)
        target_lengths.append(len(seq))
    return keep, all_targets, target_lengths


def to_grayscale(x):
    if x.dim() == 4 and x.size(1) == 3:
        x = x.mean(dim=1, keepdim=True)
    return x


def train_one_epoch(model, loader, optim, ctc, device):
    model.train()
    total, nb, skipped = 0.0, 0, 0
    for imgs, texts in loader:
        imgs = to_grayscale(imgs.to(device))

        logits = model(imgs)                 # [B,W,C]
        logp = logits.log_softmax(-1).permute(1,0,2)  # [T,B,C]
        T = logp.size(0)

        keep, targets, tlens = encode_texts(texts, T)
        if not keep:
            skipped += 1
            continue

        logp = logp[:, keep, :]
        targets = torch.tensor(targets, dtype=torch.long, device=device)
        tlens = torch.tensor(tlens, dtype=torch.long, device="cpu")
        ilens = torch.full((len(keep),), T, dtype=torch.long, device="cpu")

        loss = ctc(logp, targets, ilens, tlens)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()

        total += float(loss.item())
        nb += 1
    return total / max(1, nb), skipped


@torch.no_grad()
def eval_exact_match(model, loader, device, max_batches=0):
    model.eval()
    total = 0
    correct = 0

    for b_idx, (imgs, texts) in enumerate(loader):
        if max_batches and b_idx >= max_batches:
            break
        imgs = to_grayscale(imgs.to(device))
        logits = model(imgs)                 # [B,W,C]
        best = logits.log_softmax(-1).argmax(-1)  # [B,W]

        for seq, gt in zip(best, texts):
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
            pr = "".join(chars)
            total += 1
            if pr == gt:
                correct += 1

    return correct / total if total else 0.0, correct, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze", choices=["cnn", "cnn+rnn", "none"], default="cnn+rnn")
    ap.add_argument("--out", default="data/checkpoints/crnn_finetuned94.pth")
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

    model = CRNN(num_channels=1, num_classes=VOCAB_SIZE).to(device)

    # load checkpoint (state_dict only)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # remove old head (96) so we can reuse backbone
    state.pop("fc.weight", None)
    state.pop("fc.bias", None)
    model.load_state_dict(state, strict=False)

    # freeze as requested
    if args.freeze in ["cnn", "cnn+rnn"]:
        for p in model.cnn.parameters():
            p.requires_grad = False
    if args.freeze == "cnn+rnn":
        for p in model.rnn.parameters():
            p.requires_grad = False

    optim = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    print("Starting finetune... trainable params:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))

    for ep in range(1, args.epochs + 1):
        tr_loss, tr_skip = train_one_epoch(model, train_loader, optim, ctc, device)
        acc, cor, tot = eval_exact_match(model, val_loader, device, max_batches=0)
        print(f"Epoch {ep}/{args.epochs} | train_loss={tr_loss:.4f} (skipped={tr_skip}) | val_acc={acc:.4f} ({cor}/{tot})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print("Saved:", out)


if __name__ == "__main__":
    main()
