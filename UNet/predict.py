"""Inference: python predict.py --ckpt runs/exp1/best.pt --input some_dir_or_image --out preds"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import ImageDraw

import geometry as G
from data import normalize_image
from model import Image2Mesh


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="preds")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu")
    model = Image2Mesh(ck["model"]["template"], ck["edges"], ck["labels"],
                       n_euler_steps=ck["euler_steps"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    faces, edges = ck["faces"].numpy(), ck["edges"].numpy()

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(
        f for f in src.iterdir() if f.suffix.lower() in G.IMAGE_EXT)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        raw = G.load_image(f)
        img, tf = G.letterbox(raw, ck["size"])
        x = normalize_image(np.asarray(img, np.float32) / 255.0)[None].to(device)
        with torch.no_grad():
            verts = model(x)[0][-1][0].cpu().numpy()
        verts = G.to_original(verts, tf, ck["size"])
        np.save(out / f"{f.stem}.npy", verts)
        G.write_obj(out / f"{f.stem}.obj", verts, faces, edges)
        overlay = raw.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for a, b in edges:
            draw.line([tuple(verts[a].tolist()), tuple(verts[b].tolist())], fill=(0, 255, 0))
        overlay.save(out / f"{f.stem}_overlay.png")
    print(f"{len(files)} images -> {out}")


if __name__ == "__main__":
    main()
