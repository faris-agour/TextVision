#recognize_parseq.py
from __future__ import annotations
import os, glob, json, argparse
import torch
from PIL import Image

# PARSeq imports (repo must be accessible in PYTHONPATH or installed)
from strhub.data.module import SceneTextDataModule
from strhub.models.utils import create_model

def load_parseq_lit(ckpt_path: str, arch: str = "parseq", device: str = "cuda"):
    lit = create_model(arch, pretrained=False).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    lit.load_state_dict(ckpt["state_dict"], strict=False)
    return lit

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--out", required=True, help="Output file: .tsv or .json")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--arch", default="parseq")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lit = load_parseq_lit(args.ckpt, arch=args.arch, device=device)
    tfm = SceneTextDataModule.get_transform(lit.hparams.img_size)

    paths = sorted(glob.glob(os.path.join(args.img_dir, "*.jpg")))
    if not paths:
        raise SystemExit(f"No .jpg found in {args.img_dir}")
    print("Num images:", len(paths), "| batch:", args.batch, "| device:", device)

    results = []
    for i in range(0, len(paths), args.batch):
        batch_paths = paths[i:i+args.batch]
        imgs = [tfm(Image.open(p).convert("RGB")) for p in batch_paths]
        x = torch.stack(imgs, 0).to(device)

        with torch.no_grad():
            probs = lit(x).softmax(-1)
            texts, confs = lit.tokenizer.decode(probs)

        for p, t, c in zip(batch_paths, texts, confs):
            if torch.is_tensor(c):
                c = c.detach().float().cpu()
                conf_mean = float(c.mean())
                conf_min = float(c.min())
            else:
                conf_mean = float(c)
                conf_min = float(c)

            results.append({
                "filename": os.path.basename(p),
                "pred": t,
                "conf_mean": conf_mean,
                "conf_min": conf_min
            })

        if (i // args.batch) % 10 == 0:
            print(f"Done {min(i+args.batch, len(paths))}/{len(paths)}")

    # write
    if args.out.endswith(".json"):
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("filename\tpred\tconf_mean\tconf_min\n")
            for r in results:
                f.write(f"{r['filename']}\t{r['pred']}\t{r['conf_mean']:.6f}\t{r['conf_min']:.6f}\n")

    print("Wrote:", args.out)

if __name__ == "__main__":
    main()
