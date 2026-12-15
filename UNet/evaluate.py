"""Evaluate a trained checkpoint on labelled data (images + meshes in the annotator's export format).

Typical uses (run from the BrainNet folder; all default paths are relative to it, see DEFAULT_* below)
    # 1. held-out test split of the orientation-fixed training data (the same test that train.py runs at the end;
    #    train.py writes it to <result-dir>/<experiment>/train_test, this command to <result-dir>/<experiment>/eval_test)
    python UNet\\evaluate.py --ckpt Result\\exp1\\best.pt --data Data\\FETAL_PLANES_ZENODO\\unet_data_fixed

    # 2. end-to-end test on the ORIGINAL, un-fixed export: the model must find out by itself which images are
    #    mirrored (same test samples, original orientation)
    python UNet\\evaluate.py --ckpt Result\\exp1\\best.pt --data Data\\FETAL_PLANES_ZENODO\\unet_data --auto-orient

    # 3. any other labelled folder (e.g. images you annotated later): use all of its samples
    python UNet\\evaluate.py --ckpt Result\\exp1\\best.pt --data Test\\unet_data --split all --auto-orient

Outputs (in --out, default <result-dir>/<experiment>/eval_<split>[_auto], e.g. Result\\exp1\\eval_test):
metrics.json, per_sample.csv, overlays/*.png (green = ground truth, red = prediction).
<experiment> is the name of the folder that holds the checkpoint (Result/exp1/best.pt -> exp1).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

import geometry as G
from data import UltrasoundMeshDataset, find_pairs
from losses import metrics
from model import load_checkpoint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent          # the BrainNet folder (this file lives in BrainNet\UNet): all default paths are relative to it
DEFAULT_DATA = str(ROOT / "Data" / "FETAL_PLANES_ZENODO" / "unet_data_fixed")   # orientation-fixed training data
DEFAULT_RESULT_DIR = str(ROOT / "Result")        # all results are collected here, one sub-folder per experiment
DEFAULT_CKPT = str(ROOT / "Result" / "exp1" / "best.pt")
ORIENT_GROUP = "Left short line"   # landmarks #1 and #2 are the first two vertices of this group


def result_folder(result_dir, run_dir, kind):
    """<result_dir>/<experiment>/<kind>, where <experiment> is the name of the run folder (runs/exp1 -> exp1)."""
    return Path(result_dir) / Path(run_dir).resolve().name / kind


def landmark_pair(topology_path, group=ORIENT_GROUP):
    """Vertex indices of landmark #1 and #2, or None if topology.json does not describe the group."""
    try:
        topo = json.loads(Path(topology_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for g in topo.get("groups", []):
        if g.get("name") == group:
            a, b = g["vertex_range"]
            if b - a >= 2:
                return a, a + 1
    return None


def mirrored_flags(verts, pair):
    """verts (..., V, 2) -> True where landmark #1 lies to the right of landmark #2 (= mirrored sample)."""
    return verts[..., pair[0], 0] > verts[..., pair[1], 0]


def draw_overlay(image_path, out_path, gt_px, pred_px, edges, title):
    im = G.load_image(image_path).convert("RGB")
    d = ImageDraw.Draw(im)
    for a, b in edges:
        d.line([tuple(gt_px[a].tolist()), tuple(gt_px[b].tolist())], fill=(0, 255, 0), width=2)
        d.line([tuple(pred_px[a].tolist()), tuple(pred_px[b].tolist())], fill=(255, 60, 60), width=2)
    d.text((8, 8), title, fill=(255, 255, 0))
    im.save(out_path)


@torch.no_grad()
def run_test(model, pairs, topo, size, device, out_dir, auto_orient=False, pair=None,
             batch_size=8, max_overlays=40):
    """Evaluate on (name, image_path, mesh_path) pairs. Returns the summary dict (also saved to metrics.json).

    auto_orient=False: samples are assumed to be in the training orientation (orientation-fixed data).
    auto_orient=True : samples keep their own orientation; the model's orientation head decides which images
                       to flip, and errors are measured against the ground truth in the original orientation.
    pair: vertex indices of landmarks #1/#2, used to derive the true orientation of each sample (optional).
    """
    out_dir = Path(out_dir)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    model.eval()
    path_of = {p[0]: p for p in pairs}
    loader = DataLoader(UltrasoundMeshDataset(pairs, topo, size, train=False),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    faces = torch.from_numpy(topo["faces"]).to(device)
    mirror_sign = model.template.new_tensor([-1.0, 1.0])
    rows, n_overlay = [], 0

    for b in loader:
        x, gt, px = b["image"].to(device), b["verts"].to(device), b["px_per_unit"].to(device)
        truth = mirrored_flags(gt, pair) if pair is not None else None  # (B,) True = mirrored

        template = model.template.expand_as(gt)
        if auto_orient:
            pred, p_mirrored = model.predict_oriented(x)
            if truth is not None:  # mean-shape baseline gets the true orientation for free
                template = torch.where(truth[:, None, None], template * mirror_sign, template)
                orient_acc = ((p_mirrored > 0.5) == truth).float()
            else:
                orient_acc = torch.full_like(p_mirrored, float("nan"))
        else:
            pred = model(x)[0][-1]
            logit = model.orientation_logit(x)
            p_mirrored = torch.sigmoid(logit.float())
            # data is in the training orientation: the image must be called "normal" and its mirror "mirrored"
            orient_acc = 0.5 * ((logit < 0).float() + (model.orientation_logit(x.flip(-1)) > 0).float())

        m = metrics(pred, gt, px, faces)
        base = metrics(template, gt, px, faces)["mve_px"]
        for i, name in enumerate(b["name"]):
            row = {"sample": name, "mve_px": float(m["mve_px"][i]), "p95_px": float(m["p95_px"][i]),
                   "mean_shape_mve_px": float(base[i]), "p_mirrored": float(p_mirrored[i]),
                   "orient_acc": float(orient_acc[i])}
            if "flip_ratio" in m:
                row["flip_ratio"] = float(m["flip_ratio"][i])
            rows.append(row)

            if n_overlay < max_overlays:
                _, img_path, _ = path_of[name]
                with Image.open(img_path) as im:
                    tf = G.letterbox(Image.new("L", im.size), size)[1]
                title = f"{name}  mve {row['mve_px']:.1f}px"
                if auto_orient:
                    title += f"  p(mirrored)={row['p_mirrored']:.2f}"
                draw_overlay(img_path, out_dir / "overlays" / f"{name}.png",
                             G.to_original(gt[i].cpu().numpy(), tf, size),
                             G.to_original(pred[i].float().cpu().numpy(), tf, size), topo["edges"], title)
                n_overlay += 1

    keys = [k for k in rows[0] if k != "sample"]
    summary = {"n_samples": len(rows), "auto_orient": auto_orient}
    for k in keys:
        vals = np.array([r[k] for r in rows], np.float64)
        if k == "p_mirrored":
            continue
        summary[k if k != "mean_shape_mve_px" else "mean_shape_baseline_mve_px"] = float(np.nanmean(vals))
    summary["median_mve_px"] = float(np.median([r["mve_px"] for r in rows]))
    summary["worst_samples"] = [r["sample"] for r in sorted(rows, key=lambda r: -r["mve_px"])[:5]]

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "per_sample.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--data", default=DEFAULT_DATA, help="folder with images/, meshes/, topology.json")
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    ap.add_argument("--split-file", help="split.json written by train.py (default: next to the checkpoint)")
    ap.add_argument("--auto-orient", action="store_true",
                    help="let the model detect mirrored images itself (use this for un-fixed data)")
    ap.add_argument("--result-dir", default=DEFAULT_RESULT_DIR,
                    help="root folder of all test results (default: %(default)s)")
    ap.add_argument("--out", help="output folder (default: <result-dir>/<experiment>/eval_<split>[_auto])")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-overlays", type=int, default=40)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(args.ckpt, device)
    data = Path(args.data)
    pairs = find_pairs(data)
    if args.split != "all":
        split_file = Path(args.split_file) if args.split_file else Path(args.ckpt).with_name("split.json")
        names = set(json.loads(split_file.read_text())[args.split])
        pairs = [p for p in pairs if p[0] in names]
        if not pairs:
            raise SystemExit(f"None of the '{args.split}' samples of {split_file} were found in {data}")
    n_verts = len(G.load_vertices(pairs[0][2]))
    topo = G.load_topology(data / "topology.json", n_verts)
    out = Path(args.out) if args.out else result_folder(
        args.result_dir, Path(args.ckpt).parent, f"eval_{args.split}" + ("_auto" if args.auto_orient else ""))

    summary = run_test(model, pairs, topo, ck["size"], device, out, args.auto_orient,
                       landmark_pair(data / "topology.json"), args.batch_size, args.max_overlays)
    print(json.dumps(summary, indent=2))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
