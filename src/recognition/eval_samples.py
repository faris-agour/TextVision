# eval_samples.py
# Print GT vs Pred for a few batches from the validation loader.

from __future__ import annotations
import argparse
import torch
from torch.utils.data import DataLoader

from src import config as cfg
from src.data.dataset import OCRDataset, default_transform
from .model import ResNetCRNN
from src.data.charset import id2char, char2id, VOCAB_SIZE

def ctc_decode(preds):
    preds_idx = preds.argmax(dim=-1).tolist()
    decoded = []
    prev = -1
    blank_id = char2id["<BLANK>"]
    for idx in preds_idx:
        if idx != prev and idx != blank_id:
            decoded.append(id2char.get(idx, ""))
        prev = idx
    return "".join(decoded)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint (.pth). If omitted, uses latest in data/checkpoints.")
    ap.add_argument("--max_batches", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = args.ckpt
    if ckpt is None:
        ckpts = sorted(cfg.CKPT_DIR.glob("crnn_epoch*.pth"))
        if not ckpts:
            raise SystemExit("No checkpoints found. Train first.")
        ckpt = str(ckpts[-1])

    model = ResNetCRNN(num_classes=VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    tfm = default_transform()
    val_ds = OCRDataset(cfg.VAL_TXT, cfg.WORD_IMG_DIR, tfm)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)

    for bi, (imgs, texts) in enumerate(val_loader):
        if bi >= args.max_batches:
            break
        imgs = imgs.to(device)
        preds = model(imgs).log_softmax(dim=-1).permute(1,0,2)  # [T,B,C]
        # after preds computed: preds shape [T,B,C]

        B = imgs.size(0)
        for b in range(B):
            pred_seq = preds[:, b, :]
            decoded = ctc_decode(pred_seq)
            print(f"GT: {texts[b]}  |  Pred: {decoded}")

if __name__ == "__main__":
    main()
