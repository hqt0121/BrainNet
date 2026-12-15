"""Test a trained model on every image in a folder (default: the Test folder). Run it from PyCharm: edit the
SETTINGS block, then right-click -> Run. No command-line arguments are needed.

Put this file in the UNet folder of the project (next to model.py, geometry.py, data.py). All default paths are
relative to the BrainNet folder (the parent of the UNet folder), so the project can live anywhere.

The images in the test folder have NO ground-truth annotation, so a pixel error cannot be computed for them.
The program therefore reports
  1. the predicted mesh on every image (overlays + contact sheets, worst images first),
  2. the orientation decision of the model (is the image mirrored?) and how confident it is,
  3. a ground-truth-free self-consistency score: how far the predicted mesh vertices are from the pixels of the
     same structure in the model's own segmentation output (seg_dist_px; small = both outputs agree),
  4. a calibration of these scores on held-out images that DO have ground truth (the val/test split of the
     training data), including how well the score tracks the real error there, so you can judge how far to trust it,
  5. the real error (mve_px, p95_px) for every test-folder image that has an annotation: annotate some of the
     images with unet_annotator.py (export folder <TEST_DIR>\\unet_data, or set GT_DIR) and run again.

All results go to <RESULT_DIR>\\<experiment>\\test_folder, e.g. Result\\exp1\\test_folder, where <experiment> is the name
of the checkpoint's folder (Result\\exp1\\best.pt -> exp1). Result\\result_viewer.py reads from there.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import geometry as G
from data import find_pairs, normalize_image
from model import load_checkpoint

ROOT = Path(__file__).resolve().parent.parent   # the BrainNet folder (this file lives in BrainNet\UNet)

# =================================== SETTINGS (edit only this block) ===================================
# Paths are relative to ROOT by default; you can also write any other path, e.g. r"E:\data\Test".
TEST_DIR = ROOT / "Test"                                              # images to test (jpg/png/...)
CKPT = ROOT / "Result" / "exp1" / "best.pt"                           # trained model
TRAIN_DATA_DIR = ROOT / "Data" / "FETAL_PLANES_ZENODO" / "unet_data_fixed"  # orientation-fixed training data
                                                                      # (topology + held-out images for calibration)
RESULT_DIR = ROOT / "Result"                                          # root folder of all test results
OUT_DIR = None           # None = <RESULT_DIR>\<experiment>\test_folder (experiment = checkpoint folder name)
GT_DIR = None            # annotator export of the test images (images\, meshes\); None = <TEST_DIR>\unet_data
ORIENT = "auto"          # "auto" = detect mirrored images, "normal" / "mirrored" = force for every image
REVIEW_PERCENTILE = 90   # an image needs review if its seg_dist_px exceeds this percentile of the held-out images
MIN_ORIENT_MARGIN = 0.5  # ... or if the orientation margin (see below) is smaller than this
MAKE_SHEETS = True       # contact sheets with 30 images each, worst first
SHEET_THUMB_WIDTH = 320
# ========================================================================================================


# ------------------------------------------------------------------------------------------- helpers
def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def pct(values, q):
    return float(np.percentile(values, q))


class Analyzer:
    """Runs the model on one image and computes the orientation decision and the self-consistency scores."""

    def __init__(self, model, size, topo, device):
        self.model, self.size, self.topo, self.device = model, size, topo, device
        self.labels = topo["labels"]
        self.mirror_sign = model.template.new_tensor([-1.0, 1.0])

    @torch.no_grad()
    def __call__(self, raw, orient="auto"):
        S, model = self.size, self.model
        img, tf = G.letterbox(raw, S)
        x = normalize_image(np.asarray(img, np.float32) / 255.0)[None].to(self.device)

        outputs, segs, logit = model(x, with_orient=True)
        p_mirrored = float(torch.sigmoid(logit.float())[0])
        # margin: an image and its mirror image must get opposite answers (1 = fully consistent, 0 = the model
        # gives the same answer for both, i.e. it cannot tell the orientation of this image)
        p_flipped = float(torch.sigmoid(model.orientation_logit(x.flip(-1)).float())[0])
        margin = abs(p_flipped - p_mirrored)
        if orient == "auto":
            mirrored = p_mirrored > 0.5
        else:
            mirrored = orient == "mirrored"
        if mirrored:  # flip back, predict in the training orientation
            outputs, segs = model(x.flip(-1))
        v_n, seg = outputs[-1][0], segs[-1][0]            # in the (possibly flipped) training-orientation frame

        seg_dist = self._seg_dist(v_n, seg, tf)
        dice = self._dice(v_n, seg)
        v_orig = (v_n * self.mirror_sign if mirrored else v_n).cpu().numpy()   # back to the input image's frame
        return {"verts": G.to_original(v_orig, tf, S), "mirrored": mirrored, "p_mirrored": p_mirrored,
                "margin": margin, "seg_dist_px": seg_dist, "seg_dice": dice, "tf": tf}

    def _seg_dist(self, v_n, seg, tf):
        """Mean distance (original pixels) from each vertex to the nearest pixel of the same predicted class."""
        S = self.size
        pred = seg.argmax(0)
        p = (v_n.float() + 1) * (S - 1) / 2
        dists = []
        for k in range(int(self.labels.max()) + 1):
            ids = np.flatnonzero(self.labels == k)
            pix = (pred == k + 1).nonzero().flip(1).float()          # (N, 2) as (x, y)
            if len(pix) == 0:                                        # structure missing in the segmentation
                dists += [float(S)] * len(ids)
            else:
                dists += torch.cdist(p[ids], pix).min(1).values.tolist()
        return float(np.mean(dists)) / tf[0]

    def _dice(self, v_n, seg):
        """Mean Dice between the rasterised mesh and the predicted segmentation (all non-background classes)."""
        pred = seg.argmax(0).cpu().numpy()
        ras = G.rasterize(v_n.float().cpu().numpy(), self.topo, self.size)
        ds = []
        for k in range(1, int(self.labels.max()) + 2):
            a, b = pred == k, ras == k
            if a.sum() + b.sum():
                ds.append(2.0 * (a & b).sum() / (a.sum() + b.sum()))
        return float(np.mean(ds)) if ds else 0.0


def mesh_errors(pred, gt):
    err = np.linalg.norm(pred - gt, axis=1)
    return float(err.mean()), float(np.percentile(err, 95))


def draw_overlay(raw, verts, edges, title, gt=None):
    im = raw.convert("RGB")
    d = ImageDraw.Draw(im)
    lw = max(2, round(im.width / 300))   # thicker lines for large images so they stay visible in thumbnails
    for a, b in edges:
        if gt is not None:
            d.line([tuple(gt[a].tolist()), tuple(gt[b].tolist())], fill=(0, 255, 0), width=lw)
        d.line([tuple(verts[a].tolist()), tuple(verts[b].tolist())], fill=(255, 60, 60), width=lw)
    d.rectangle([0, 0, im.width, 30], fill=(0, 0, 0))
    d.text((8, 5), title, fill=(255, 255, 0), font=font(18))
    return im


def contact_sheets(rows, out_dir, thumb_w, per_sheet=30, cols=6):
    sheets = out_dir / "sheets"
    sheets.mkdir(exist_ok=True)
    f = font(14)
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s:s + per_sheet]
        thumbs = []
        for r in chunk:
            im = Image.open(out_dir / "overlays" / f"{r['stem']}.png").convert("RGB")
            im = im.resize((thumb_w, max(1, round(im.height * thumb_w / im.width))))
            thumbs.append(im)
        cell_h = max(t.height for t in thumbs) + 40
        n_rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (thumb_w + 6), n_rows * cell_h), (25, 25, 25))
        d = ImageDraw.Draw(sheet)
        for i, (r, t) in enumerate(zip(chunk, thumbs)):
            x, y = (i % cols) * (thumb_w + 6), (i // cols) * cell_h
            sheet.paste(t, (x, y))
            col = (255, 90, 90) if r["review"] else (200, 200, 200)
            d.text((x + 2, y + t.height + 2), r["file"][:34], fill=col, font=f)
            extra = f"segd {r['seg_dist_px']:.1f}" + (f"  mve {r['mve_px']:.1f}" if "mve_px" in r else "")
            d.text((x + 2, y + t.height + 20), f"{r['orientation']}  {extra}", fill=col, font=f)
        sheet.save(sheets / f"sheet_{s // per_sheet + 1:02d}.jpg", quality=90)


# ------------------------------------------------------------------------------------------------ main
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(CKPT, device)
    size = ck["size"]
    train_dir = Path(TRAIN_DATA_DIR)
    topo = G.load_topology(train_dir / "topology.json", len(model.template))
    analyze = Analyzer(model, size, topo, device)

    out = Path(OUT_DIR) if OUT_DIR else Path(RESULT_DIR) / Path(CKPT).resolve().parent.name / "test_folder"
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    (out / "pred_meshes").mkdir(exist_ok=True)

    # ---- 1. calibration on held-out images that have ground truth (val + test split of the training data)
    ref = []
    split_file = Path(CKPT).with_name("split.json")
    if split_file.exists():
        split = json.loads(split_file.read_text())
        held_out = set(split.get("val", []) + split.get("test", []))
        for name, img_path, mesh_path in find_pairs(train_dir):
            if name in held_out:
                r = analyze(G.load_image(img_path), "normal")      # the training data is already orientation-fixed
                mve, _ = mesh_errors(r["verts"], G.load_vertices(mesh_path))
                ref.append({"seg_dist_px": r["seg_dist_px"], "margin": r["margin"], "mve_px": mve})
    ref_dist = [r["seg_dist_px"] for r in ref]
    threshold = pct(ref_dist, REVIEW_PERCENTILE) if ref else float("inf")
    print(f"Calibration on {len(ref)} held-out images with ground truth: "
          f"mean real error {np.mean([r['mve_px'] for r in ref]):.1f} px, "
          f"seg_dist_px median {np.median(ref_dist):.1f}, {REVIEW_PERCENTILE}th percentile {threshold:.1f}"
          if ref else "No split.json next to the checkpoint: calibration skipped, only orientation is checked.")

    # ---- 2. the test folder
    src = Path(TEST_DIR)
    files = sorted(f for f in src.iterdir() if f.is_file() and f.suffix.lower() in G.IMAGE_EXT)
    if not files:
        raise SystemExit(f"No images found in {src}")
    gt_dir = Path(GT_DIR) if GT_DIR else src / "unet_data"
    rows = []
    for i, f in enumerate(files, 1):
        raw = G.load_image(f)
        r = analyze(raw, ORIENT)
        gt_path = gt_dir / "meshes" / f"{f.stem}.npy"
        gt = G.load_vertices(gt_path) if gt_path.exists() else None
        row = {"file": f.name, "stem": f.stem, "orientation": "mirrored" if r["mirrored"] else "normal",
               "p_mirrored": round(r["p_mirrored"], 4), "orient_margin": round(r["margin"], 3),
               "seg_dist_px": round(r["seg_dist_px"], 2), "seg_dice": round(r["seg_dice"], 3)}
        row["review"] = bool(r["seg_dist_px"] > threshold or r["margin"] < MIN_ORIENT_MARGIN)
        if gt is not None:
            mve, p95 = mesh_errors(r["verts"], gt)
            row.update(mve_px=round(mve, 2), p95_px=round(p95, 2))
        rows.append(row)
        np.save(out / "pred_meshes" / f"{f.stem}.npy", r["verts"].astype(np.float32))
        title = (f"{f.name}  {row['orientation']} (p={r['p_mirrored']:.2f})  segd {row['seg_dist_px']:.1f}px"
                 + (f"  mve {row['mve_px']:.1f}px" if gt is not None else "") + ("  REVIEW" if row["review"] else ""))
        draw_overlay(raw, r["verts"], topo["edges"], title, gt).save(out / "overlays" / f"{f.stem}.png")
        if i % 10 == 0 or i == len(files):
            print(f"  {i}/{len(files)} images done", flush=True)

    # worst first: images that need review, then by decreasing seg_dist_px
    rows.sort(key=lambda r: (not r["review"], -r["seg_dist_px"]))
    cols = ["file", "orientation", "p_mirrored", "orient_margin", "seg_dist_px", "seg_dice", "review"]
    if any("mve_px" in r for r in rows):
        cols += ["mve_px", "p95_px"]
    with open(out / "test_folder_results.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if MAKE_SHEETS:
        contact_sheets(rows, out, SHEET_THUMB_WIDTH)

    # ---- 3. summary
    dist = [r["seg_dist_px"] for r in rows]
    n_mirrored = sum(r["orientation"] == "mirrored" for r in rows)
    n_unsure = sum(r["orient_margin"] < MIN_ORIENT_MARGIN for r in rows)
    n_review = sum(r["review"] for r in rows)
    lines = [f"Test folder: {src}  ({len(rows)} images)", f"Model: {CKPT}  (input size {size})", "",
             f"Orientation (ORIENT = {ORIENT}): {n_mirrored} images treated as mirrored, {len(rows) - n_mirrored} normal;"
             f" {n_unsure} with low confidence (margin < {MIN_ORIENT_MARGIN})",
             f"Self-consistency seg_dist_px (smaller is better): median {np.median(dist):.1f}, "
             f"{REVIEW_PERCENTILE}th percentile {pct(dist, REVIEW_PERCENTILE):.1f}, max {max(dist):.1f}"]
    if ref:
        lines += [f"   held-out reference with ground truth ({len(ref)} images): median {np.median(ref_dist):.1f}, "
                  f"{REVIEW_PERCENTILE}th percentile {threshold:.1f}",
                  f"   -> median score of the test folder is {np.median(dist) / max(np.median(ref_dist), 1e-6):.1f}x "
                  f"the held-out reference (much larger than 1 = images differ from the training data)"]
        if len(ref) >= 5:
            lines.append(f"   on the reference images seg_dist_px vs real error: Spearman rho = "
                         f"{spearman([r['seg_dist_px'] for r in ref], [r['mve_px'] for r in ref]):+.2f} "
                         f"(real mean error there: {np.mean([r['mve_px'] for r in ref]):.1f} px)")
    if ref:
        lines.append("   NOTE: the score was calibrated on images like the training data. If the test images look different "
                     "(other device / plane), the mesh and the segmentation can be wrong together, so also look at the sheets.")
    lines.append(f"Flagged for review: {n_review} of {len(rows)} images "
                 f"(seg_dist_px > {threshold:.1f} or orientation margin < {MIN_ORIENT_MARGIN})")
    with_gt = [r for r in rows if "mve_px" in r]
    if with_gt:
        mv = [r["mve_px"] for r in with_gt]
        lines += ["", f"Real error on the {len(with_gt)} annotated test-folder images: mean {np.mean(mv):.1f} px, "
                      f"median {np.median(mv):.1f} px, worst {max(mv):.1f} px, mean p95 "
                      f"{np.mean([r['p95_px'] for r in with_gt]):.1f} px"]
        if len(with_gt) >= 5:
            lines.append(f"   seg_dist_px vs real error on these images: Spearman rho = "
                         f"{spearman([r['seg_dist_px'] for r in with_gt], mv):+.2f}")
    else:
        lines += ["", "No annotation found for the test-folder images, so no real pixel error was computed "
                      f"(looked for {gt_dir / 'meshes'})."]
    lines += ["", f"Results: {out}", "  test_folder_results.csv  one row per image, worst first",
              "  overlays\\                red = prediction" + (", green = annotation" if with_gt else ""),
              "  sheets\\                  contact sheets, worst first", "  pred_meshes\\             predicted vertices (V,2) in the original image pixels"]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    worst = [r["file"] for r in rows[:5]]
    print("\nFirst images to look at:", worst)


if __name__ == "__main__":
    main()
