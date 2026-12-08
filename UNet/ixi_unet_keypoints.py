#!/usr/bin/env python
"""Train a U-Net on IXI polygon annotations and export boundary-point coordinates.

JSON format expected: ixi-manual-annotations-v1, geometry_type=polygon_voxel_xy.
Each input is the axial slice displayed by ixi_annotator.py (np.rot90(volume[:,:,z])).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.measure import find_contours
from torch.utils.data import DataLoader, Dataset
import segmentation_models_pytorch as smp

LABELS = {1: "Cavum septum pellucidum", 2: "Cerebellum", 3: "Thalami"}
CHANNELS = (1, 2, 3)

# PyCharm quick-run settings. Edit these values, then click Run.
PYCHARM_MODE = "predict"  # "train" or "predict"
PYCHARM_IMAGE_DIR = Path(r"D:\BrainNet\Label\IXI-T2")
PYCHARM_ANNOTATIONS = Path(r"D:\BrainNet\Label\IXI-T2\ixi_annotations.json")
PYCHARM_CHECKPOINT = Path(r"D:\BrainNet\UNet\ixi_unet_best.pth")
PYCHARM_PREDICTION_IMAGE = Path(r"D:\BrainNet\Label\IXI-T2\IXI002-Guys-0828-T2.nii.gz")
PYCHARM_SLICE_INDEX = 65
PYCHARM_PREDICTIONS = Path(r"D:\BrainNet\UNet\ixi_predictions.json")
PYCHARM_OVERLAY_DIR = Path(r"D:\BrainNet\UNet\ixi_overlays")
PYCHARM_RANDOM_PREDICTIONS = 5  # Set to 0 to predict the single image configured below.
PYCHARM_RANDOM_SEED = None  # Set an integer to repeat the same random sample.

DISPLAY_COLORS = {1: (255, 70, 70), 2: (50, 230, 110), 3: (70, 160, 255)}


def read_annotations(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if data.get("format") != "ixi-manual-annotations-v1":
        raise ValueError(f"Unexpected annotation format: {data.get('format')!r}")
    grouped = defaultdict(list)
    for ann in data["annotations"]:
        if ann.get("geometry_type") != "polygon_voxel_xy":
            continue
        if ann.get("label") in LABELS and len(ann.get("points", [])) >= 3:
            grouped[(ann["file_id"], int(ann["slice_index"]))].append(ann)
    return grouped


def prepare_sample(image_path: Path, slice_index: int, anns, size: int):
    vol = nib.load(str(image_path))
    if len(vol.shape) < 3 or slice_index >= vol.shape[2]:
        raise ValueError(f"Invalid slice {slice_index} for {image_path} with shape {vol.shape}")
    # Match the annotator display orientation exactly.
    raw = np.asarray(vol.dataobj[:, :, slice_index], dtype=np.float32)
    shown = np.rot90(raw)
    finite = shown[np.isfinite(shown)]
    if finite.size == 0:
        shown = np.zeros_like(shown, dtype=np.uint8)
    else:
        lo, hi = np.percentile(finite, (1, 99))
        if hi <= lo:
            hi = lo + 1.0
        shown = (np.clip((shown - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    h, w = shown.shape  # rows correspond to original y, columns to original x
    image = Image.fromarray(shown, mode="L").resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(image, dtype=np.float32)[None] / 255.0

    masks = np.zeros((3, size, size), dtype=np.float32)
    for ann in anns:
        ch = int(ann["label"]) - 1
        poly = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(poly)
        mapped = []
        for vx, vy in ann["points"]:
            # Annotator stores original voxel (x,y); displayed np.rot90 coordinates are (row=ymax-y, col=x).
            col = float(vx) * (size - 1) / max(1, vol.shape[0] - 1)
            row = (vol.shape[1] - 1 - float(vy)) * (size - 1) / max(1, vol.shape[1] - 1)
            mapped.append((col, row))
        draw.polygon(mapped, fill=1)
        masks[ch] = np.maximum(masks[ch], np.asarray(poly, dtype=np.float32))
    return torch.from_numpy(x), torch.from_numpy(masks)


class IXIPolygons(Dataset):
    def __init__(self, samples, image_dir: Path, size: int, augment=False):
        self.items = []
        self.augment = augment
        for (file_id, slice_index), anns in samples:
            p = image_dir / file_id
            if not p.is_file():
                raise FileNotFoundError(f"NIfTI image referenced by JSON was not found: {p}")
            x, y = prepare_sample(p, slice_index, anns, size)
            self.items.append((x, y, file_id, slice_index))
        if not self.items:
            raise ValueError("No usable annotations found")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y, _, _ = self.items[i]
        if self.augment:
            if random.random() < 0.5:  # left-right flip; all three labels are side-agnostic masks
                x, y = x.flip(-1), y.flip(-1)
            if random.random() < 0.5:
                x = (x * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05)).clamp(0, 1)
        return x, y


def dice_bce_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    dims = (0, 2, 3)
    dice = (2 * (prob * target).sum(dims) + 1) / (prob.sum(dims) + target.sum(dims) + 1)
    return bce + (1 - dice).mean()


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    groups = read_annotations(args.annotations)
    keys = sorted(groups)
    rng = random.Random(args.seed)
    rng.shuffle(keys)
    n_val = max(1, round(len(keys) * args.val_fraction))
    val_keys, train_keys = keys[:n_val], keys[n_val:]
    print(f"Samples: {len(keys)} | train: {len(train_keys)} | validation: {len(val_keys)}")

    train_ds = IXIPolygons([(k, groups[k]) for k in train_keys], args.image_dir, args.size, augment=True)
    val_ds = IXIPolygons([(k, groups[k]) for k in val_keys], args.image_dir, args.size)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet",
                     in_channels=1, classes=3, activation=None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = dice_bce_loss(model(x), y)
            loss.backward()
            optimizer.step()
            tr.append(loss.item())
        model.eval()
        va = []
        with torch.no_grad():
            for x, y in val_loader:
                va.append(dice_bce_loss(model(x.to(device)), y.to(device)).item())
        train_loss, val_loss = float(np.mean(tr)), float(np.mean(va))
        print(f"epoch {epoch:03d}/{args.epochs}: train={train_loss:.4f} val={val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "size": args.size,
                        "encoder": "resnet34", "classes": LABELS,
                        "threshold": args.threshold}, args.output)
    print(f"Best checkpoint: {args.output} (validation loss {best:.4f})")


def evenly_sample_contour(mask: np.ndarray, count: int):
    contours = find_contours(mask.astype(np.uint8), 0.5)
    if not contours:
        return []
    contour = max(contours, key=len)  # (row, column), closed by find_contours
    if len(contour) < 2:
        return []
    # Stable starting point: topmost, then leftmost boundary pixel.
    start = min(range(len(contour)), key=lambda i: (contour[i, 0], contour[i, 1]))
    contour = np.concatenate((contour[start:], contour[:start]), axis=0)
    if not np.allclose(contour[0], contour[-1]):
        contour = np.vstack((contour, contour[0]))
    seg = np.diff(contour, axis=0)
    lengths = np.sqrt((seg * seg).sum(axis=1))
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] == 0:
        return []
    pts = []
    for d in np.linspace(0, cumulative[-1], count, endpoint=False):
        j = min(np.searchsorted(cumulative, d, side="right") - 1, len(lengths) - 1)
        t = (d - cumulative[j]) / max(lengths[j], 1e-8)
        pts.append(contour[j] * (1 - t) + contour[j + 1] * t)
    return pts


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    size = int(checkpoint["size"])
    model = smp.Unet(encoder_name=checkpoint.get("encoder", "resnet34"),
                     encoder_weights=None, in_channels=1, classes=3, activation=None).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if args.input_image is not None:
        if args.slice_index is None:
            raise ValueError("--slice-index is required together with --input-image")
        entries = [(args.input_image.name, int(args.slice_index), [], args.input_image)]
    else:
        if args.annotations is None:
            raise ValueError("Provide either --input-image with --slice-index, or --annotations")
        groups = read_annotations(args.annotations)
        entries = [(file_id, slice_index, anns, args.image_dir / file_id)
                   for (file_id, slice_index), anns in sorted(groups.items())]
    if args.random_count > 0:
        if not entries:
            raise ValueError("No prediction entries are available to sample")
        sample_count = min(args.random_count, len(entries))
        entries = random.Random(args.seed).sample(entries, sample_count)
        print(f"Randomly selected {sample_count} of {len(groups) if args.input_image is None else 1} available samples")
    records = []
    args.overlay_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for file_id, slice_index, anns, path in entries:
            vol = nib.load(str(path))
            raw = np.asarray(vol.dataobj[:, :, slice_index], dtype=np.float32)
            shown = np.rot90(raw)
            finite = shown[np.isfinite(shown)]
            lo, hi = np.percentile(finite, (1, 99)) if finite.size else (0, 1)
            if hi <= lo:
                hi = lo + 1
            gray = (np.clip((shown - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            overlay = Image.fromarray(gray, mode="L").convert("RGB")
            draw = ImageDraw.Draw(overlay)
            resized = Image.fromarray(gray, mode="L").resize((size, size), Image.Resampling.BILINEAR)
            x = torch.from_numpy(np.asarray(resized, dtype=np.float32)[None, None] / 255.0).to(device)
            probs = torch.sigmoid(model(x))[0].cpu().numpy()
            pred = probs >= args.threshold
            # Connected components let us return separate left/right thalamus polygons.
            masks = []
            for ch in range(3):
                component_map, n = ndimage.label(pred[ch])
                components = [(component_map == i) for i in range(1, n + 1)]
                components.sort(key=lambda m: int(m.sum()), reverse=True)
                masks.append(components)
            requests = [(0, 1, 4), (1, 2, 9), (2, 3, 7)]
            for ch, label, count in requests:
                need = 2 if label == 3 else 1
                for side_i in range(need):
                    if side_i >= len(masks[ch]) or masks[ch][side_i].sum() < args.min_component:
                        continue
                    pts = evenly_sample_contour(masks[ch][side_i], count)
                    # Convert resized display (row,col) back to original voxel (x,y).
                    xy = [[round(float(col) * (vol.shape[0] - 1) / (size - 1), 2),
                           round((vol.shape[1] - 1) - float(row) * (vol.shape[1] - 1) / (size - 1), 2)]
                          for row, col in pts]
                    # Map predicted points to the original displayed slice for the PNG overlay.
                    display_xy = [(float(col) * (vol.shape[0] - 1) / (size - 1),
                                   float(row) * (vol.shape[1] - 1) / (size - 1))
                                  for row, col in pts]
                    color = DISPLAY_COLORS[label]
                    if len(display_xy) >= 2:
                        draw.line(display_xy + [display_xy[0]], fill=color, width=max(2, min(gray.shape) // 160))
                    radius = max(2, min(gray.shape) // 100)
                    for px, py in display_xy:
                        draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=color, outline=(255, 255, 255), width=1)
                    records.append({"file_id": file_id, "slice_index": int(slice_index),
                                    "label": label, "label_name": LABELS[label],
                                    "side": ("component_1" if side_i == 0 else "component_2") if label == 3 else None,
                                    "geometry_type": "predicted_boundary_samples_voxel_xy",
                                    "points": xy})
            stem = Path(file_id).name
            if stem.lower().endswith(".nii.gz"):
                stem = stem[:-7]
            else:
                stem = Path(stem).stem
            overlay_path = args.overlay_dir / f"{stem}_slice{slice_index:03d}_overlay.png"
            overlay.save(overlay_path)
            print(f"Saved overlay: {overlay_path}")
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.write_text(json.dumps({"format": "ixi-unet-boundary-predictions-v1",
                                            "annotations": records}, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
    print(f"Wrote {len(records)} predicted polygons to {args.predictions}")


def run_pycharm():
    """Run with the editable settings above when launched without CLI arguments."""
    if PYCHARM_MODE == "train":
        args = argparse.Namespace(
            image_dir=PYCHARM_IMAGE_DIR,
            annotations=PYCHARM_ANNOTATIONS,
            output=PYCHARM_CHECKPOINT,
            size=256,
            epochs=60,
            batch_size=8,
            lr=1e-4,
            val_fraction=0.15,
            threshold=0.5,
            workers=0,
            seed=42,
            cpu=False,
        )
        train(args)
    elif PYCHARM_MODE == "predict":
        args = argparse.Namespace(
            image_dir=PYCHARM_IMAGE_DIR,
            annotations=PYCHARM_ANNOTATIONS if PYCHARM_RANDOM_PREDICTIONS > 0 else None,
            input_image=None if PYCHARM_RANDOM_PREDICTIONS > 0 else PYCHARM_PREDICTION_IMAGE,
            slice_index=None if PYCHARM_RANDOM_PREDICTIONS > 0 else PYCHARM_SLICE_INDEX,
            checkpoint=PYCHARM_CHECKPOINT,
            predictions=PYCHARM_PREDICTIONS,
            overlay_dir=PYCHARM_OVERLAY_DIR,
            random_count=PYCHARM_RANDOM_PREDICTIONS,
            seed=PYCHARM_RANDOM_SEED,
            threshold=0.5,
            min_component=8,
            cpu=False,
        )
        predict(args)
    else:
        raise ValueError('PYCHARM_MODE must be either "train" or "predict"')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Train the pretrained-encoder U-Net")
    t.add_argument("--image-dir", type=Path, required=True, help="Folder containing NIfTI files listed in JSON")
    t.add_argument("--annotations", type=Path, required=True, help="ixi_annotations.json")
    t.add_argument("--output", type=Path, default=Path("ixi_unet_best.pth"))
    t.add_argument("--size", type=int, default=256)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--val-fraction", type=float, default=0.15)
    t.add_argument("--threshold", type=float, default=0.5)
    t.add_argument("--workers", type=int, default=0, help="Use 0 for simplest Windows compatibility")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--cpu", action="store_true")
    t.set_defaults(func=train)
    q = sub.add_parser("predict", help="Predict polygons on annotated slices and export point coordinates")
    q.add_argument("--image-dir", type=Path, default=Path("."), help="Folder for NIfTI files referenced by --annotations")
    q.add_argument("--annotations", type=Path, help="Predict the file/slice entries listed in this JSON")
    q.add_argument("--input-image", type=Path, help="Predict one NIfTI volume; use with --slice-index")
    q.add_argument("--slice-index", type=int, help="Axial slice index for --input-image")
    q.add_argument("--checkpoint", type=Path, required=True)
    q.add_argument("--predictions", type=Path, default=Path("ixi_predictions.json"))
    q.add_argument("--overlay-dir", type=Path, default=Path("ixi_overlays"), help="Directory for PNG overlays")
    q.add_argument("--random-count", type=int, default=0, help="Randomly predict this many entries from --annotations")
    q.add_argument("--seed", type=int, default=None, help="Optional seed for repeatable random selection")
    q.add_argument("--threshold", type=float, default=0.5)
    q.add_argument("--min-component", type=int, default=8)
    q.add_argument("--cpu", action="store_true")
    q.set_defaults(func=predict)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_pycharm()
    else:
        main()
