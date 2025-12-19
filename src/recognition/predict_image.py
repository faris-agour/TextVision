# src/predict_image.py
from __future__ import annotations
import sys
from pathlib import Path
import argparse

# ================= PARSEQ SETUP =================
PARSEQ_ROOT = Path.home() / "far" / "parseq"   # change to your parseq root
if str(PARSEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(PARSEQ_ROOT))
# ===============================================

import torch
import torch.nn as nn
from PIL import Image

from strhub.data.module import SceneTextDataModule
from strhub.models.utils import create_model

from src.data.dataset import default_transform
from src.data.charset import id2char as id2char_94, VOCAB_SIZE as VOCAB_94


# ================= CRNN MODEL =================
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
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.permute(0, 3, 1, 2)
        conv = conv.reshape(b, w, c * h)
        out, _ = self.rnn(conv)
        out = self.dropout(out)
        return self.fc(out)


def to_gray(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4 and x.size(1) == 3:
        x = x.mean(dim=1, keepdim=True)
    return x


def decode_crnn(best_ids: torch.Tensor) -> tuple[str, float | None]:
    prev = None
    chars = []
    for idx in best_ids.tolist():
        if idx == 0:
            prev = None
            continue
        if prev == idx:
            continue
        prev = idx
        chars.append(id2char_94.get(idx, ""))
    text = "".join(chars)
    conf = float(best_ids.numel())  # dummy, replaced below
    return text, None


# ================= AUTO DETECT =================
def is_crnn_ckpt(state: dict) -> bool:
    keys = state.keys()
    return any(k.startswith("cnn.") for k in keys) and any(k.startswith("rnn.") for k in keys)


# ================= MAIN =================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument(
    "--ckpt",
    default="data/checkpoints/parseq_best.ckpt",
    help="Checkpoint path (PARSeq or CRNN). If omitted, default PARSeq is used."
)

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------- load checkpoint (generic) --------
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}

    # ================= CRNN =================
    if is_crnn_ckpt(state):
        if "fc.weight" not in state:
            raise SystemExit("Invalid CRNN checkpoint")

        num_classes = int(state["fc.weight"].shape[0])
        model = CRNN(num_channels=1, num_classes=num_classes).to(device)
        model.load_state_dict(state, strict=True)
        model.eval()

        img = Image.open(args.image).convert("RGB")
        x = default_transform()(img).unsqueeze(0)
        x = to_gray(x).to(device)

        with torch.no_grad():
            logits = model(x)[0]              # [W,C]
            probs = logits.softmax(-1)
            best_ids = probs.argmax(-1)

        prev = None
        chars = []
        confs = []
        for t, p in zip(best_ids.tolist(), probs.max(-1).values.tolist()):
            if t == 0:
                prev = None
                continue
            if prev == t:
                continue
            prev = t
            chars.append(id2char_94.get(t, ""))
            confs.append(p)

        text = "".join(chars)
        conf = float(sum(confs) / len(confs)) if confs else 0.0

        print("IMAGE :", args.image)
        print("PRED  :", text)
        print("CONF  :", round(conf, 4))
        return

    # ================= PARSEQ =================
    model = create_model("parseq", pretrained=False).to(device).eval()
    model.load_state_dict(state, strict=False)

    tfm = SceneTextDataModule.get_transform(model.hparams.img_size)
    img = Image.open(args.image).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = model(x).softmax(-1)
        text, conf = model.tokenizer.decode(probs)

    c = conf[0]
    c = float(c.detach().cpu().mean()) if torch.is_tensor(c) else float(c)

    print("IMAGE :", args.image)
    print("PRED  :", text[0])
    print("CONF  :", round(c, 4))


if __name__ == "__main__":
    main()
