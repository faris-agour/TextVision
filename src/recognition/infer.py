# infer.py
# Run inference on a single cropped word image.

from __future__ import annotations
import argparse
from pathlib import Path
import torch

from PIL import Image

from .model import CRNN
from src.data.dataset import default_transform
from src.data.charset import id2char, char2id, VOCAB_SIZE
from src import config as cfg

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
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--image", type=str, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN(num_classes=VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    tfm = default_transform()
    img = Image.open(args.image).convert("L")
    x = tfm(img).unsqueeze(0).to(device)

    preds = model(x)                 # [1,W,C]
    preds = preds.log_softmax(dim=-1)
    preds = preds.permute(1,0,2)[:,0,:]   # [T,C]

    text = ctc_decode(preds)
    print(text)

if __name__ == "__main__":
    main()
