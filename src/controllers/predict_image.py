# src/predict_image.py

import sys
from pathlib import Path

# ---- EDIT THIS IF NEEDED ----
PARSEQ_ROOT = Path.home() / "far" / "parseq"   # <-- change this path as you like
# -----------------------------

# Make strhub importable (strhub lives inside PARSEQ_ROOT)
if str(PARSEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(PARSEQ_ROOT))

import torch
from PIL import Image
from strhub.data.module import SceneTextDataModule
from strhub.models.utils import create_model


def main():
    if len(sys.argv) != 2:
        print("Usage: python predict_image.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]
    ckpt_path = "data/checkpoints/parseq_best.ckpt"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    model = create_model("parseq", pretrained=False).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=False)

    # Transform
    tfm = SceneTextDataModule.get_transform(model.hparams.img_size)

    # Load image
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        probs = model(x).softmax(-1)
        text, conf = model.tokenizer.decode(probs)

    c = conf[0]
    if torch.is_tensor(c):
        c = float(c.detach().cpu().mean())
    else:
        c = float(c)

    print("IMAGE :", img_path)
    print("PRED  :", text[0])
    print("CONF  :", round(c, 4))


if __name__ == "__main__":
    main()
