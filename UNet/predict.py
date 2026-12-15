"""Inference: python UNet\\predict.py [--ckpt Result\\exp1\\best.pt] [--input some_dir_or_image] [--out folder]

Defaults (all relative to the BrainNet folder, the parent of the folder this file is in): --ckpt Result/exp1/best.pt,
--input Test, output folder <result-dir>/<experiment>/predictions, e.g. Result/exp1/predictions
(<experiment> = name of the folder that holds the checkpoint).

Mirrored images are detected automatically (--orient auto), flipped back for the mesh network, and the mesh is
mirrored again, so the output vertices always lie on the ORIGINAL image you passed in. Vertex i keeps the same
anatomical meaning in both orientations (the same convention as in the annotated data).

Outputs per image: <name>.npy (V,2 pixel coords x=column,y=row), <name>.obj, <name>_overlay.png;
plus predictions.csv with the orientation decision of every image.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import ImageDraw

import geometry as G
from data import normalize_image
from evaluate import DEFAULT_CKPT, DEFAULT_RESULT_DIR, ROOT, result_folder
from model import load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--input", default=str(ROOT / "Test"), help="an image or a folder of images")
    p.add_argument("--result-dir", default=DEFAULT_RESULT_DIR,
                   help="root folder of all test results (default: %(default)s)")
    p.add_argument("--out", help="output folder (default: <result-dir>/<experiment>/predictions)")
    p.add_argument("--orient", default="auto", choices=["auto", "normal", "mirrored"],
                   help="auto: detect with the orientation head; normal / mirrored: force the decision")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(args.ckpt, device)
    faces, edges = ck["faces"].numpy(), ck["edges"].numpy()

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(
        f for f in src.iterdir() if f.suffix.lower() in G.IMAGE_EXT)
    out = Path(args.out) if args.out else result_folder(args.result_dir, Path(args.ckpt).parent, "predictions")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        raw = G.load_image(f)
        img, tf = G.letterbox(raw, ck["size"])
        x = normalize_image(np.asarray(img, np.float32) / 255.0)[None].to(device)
        with torch.no_grad():
            if args.orient == "auto":
                verts_n, p_mirrored = model.predict_oriented(x)
                p_mirrored = float(p_mirrored[0])
            else:
                p_mirrored = float(args.orient == "mirrored")
                verts_n = model(x.flip(-1) if p_mirrored else x)[0][-1]
                if p_mirrored:
                    verts_n = verts_n * verts_n.new_tensor([-1.0, 1.0])
        verts = G.to_original(verts_n[0].cpu().numpy(), tf, ck["size"])
        np.save(out / f"{f.stem}.npy", verts)
        G.write_obj(out / f"{f.stem}.obj", verts, faces, edges)

        mirrored = p_mirrored > 0.5
        overlay = raw.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for a, b in edges:
            draw.line([tuple(verts[a].tolist()), tuple(verts[b].tolist())], fill=(0, 255, 0), width=2)
        draw.text((8, 8), f"{'mirrored' if mirrored else 'normal'} (p={p_mirrored:.2f})", fill=(255, 255, 0))
        overlay.save(out / f"{f.stem}_overlay.png")
        rows.append({"image": f.name, "p_mirrored": round(p_mirrored, 4),
                     "orientation": "mirrored" if mirrored else "normal"})

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "p_mirrored", "orientation"])
        w.writeheader()
        w.writerows(rows)
    n_mirrored = sum(r["orientation"] == "mirrored" for r in rows)
    print(f"{len(files)} images -> {out}  ({n_mirrored} treated as mirrored)")


if __name__ == "__main__":
    main()
