"""Flip horizontally mirrored samples of an exported training set back (image + mesh together).
PyCharm version: edit the SETTINGS block below, then right-click -> Run. No command-line arguments needed.

Requirements: numpy, Pillow (pip install numpy Pillow, or use the interpreter that already has the
UNet requirements installed).

How a mirrored sample is detected
    In the template, landmark #1 lies to the LEFT of landmark #2 (the two ends of the grey short line,
    mesh vertices 56 and 57). If a sample has #1 to the RIGHT of #2, the image is mirrored. It is fixed by:
      - flipping the image left-right,
      - mirroring the mesh x coordinates:  x' = (W - 1) - x   (y unchanged),
      - keeping the vertex order, so every vertex still means the same anatomical point.
    After the fix, #1 is to the left of #2 again, matching the template.

The input folder is never modified. Results are written to a new folder (OUT_DIR); point
`train.py --data` at that folder.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent   # the BrainNet folder (this file lives in BrainNet\Label)

# ================================ SETTINGS (edit only this block) ================================
# Paths are relative to ROOT by default; you can also write any other path, e.g. r"E:\data\unet_data".
DATA_DIR = ROOT / "Data" / "FETAL_PLANES_ZENODO" / "unet_data"  # folder exported by the annotator (images\, meshes\, topology.json)
OUT_DIR = None          # output folder; None = DATA_DIR + "_fixed", i.e. ...\unet_data_fixed
DRY_RUN = False         # True = only count and report, write no data files
SAVE_PREVIEW = True     # True = save "before | after" images of flipped samples to OUT_DIR\flip_preview
OVERWRITE = True        # allow overwriting files in an existing OUT_DIR (needed to re-run)

GROUP_NAME = "Left short line"   # group that holds landmarks #1 and #2 (the grey short line)
VERTEX_1 = None         # set both to mesh vertex indices (0-based, e.g. 56 and 57) to bypass the lookup;
VERTEX_2 = None         # None = look them up from topology.json using GROUP_NAME
MIN_DX_FRAC = 0.01      # if |x1 - x2| < image width * this value, the sample is "uncertain":
                        # it is copied unchanged and flagged in the report
# =================================================================================================

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_image(images_dir, stem):
    for ext in IMAGE_EXT:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def landmark_vertices(data):
    """Mesh vertex indices (0-based) of landmark #1 and landmark #2."""
    if VERTEX_1 is not None and VERTEX_2 is not None:
        return VERTEX_1, VERTEX_2
    topo_path = data / "topology.json"
    if topo_path.exists():
        topo = json.loads(topo_path.read_text(encoding="utf-8"))
        for g in topo.get("groups", []):
            if g.get("name") == GROUP_NAME:
                a, b = g["vertex_range"]
                if b - a >= 2:
                    return a, a + 1
    sys.exit(f"Group '{GROUP_NAME}' not found in topology.json. Set VERTEX_1 / VERTEX_2 in the settings instead.")


def decide(mesh, width, v1, v2):
    """dx = x(#1) - x(#2): negative = normal, positive = mirrored; very small |dx| = uncertain."""
    dx = float(mesh[v1, 0] - mesh[v2, 0])
    if abs(dx) < MIN_DX_FRAC * width:
        return dx, "uncertain"
    return dx, ("flipped" if dx > 0 else "ok")


def mirror_mesh(mesh, width):
    out = np.array(mesh, np.float32, copy=True)
    out[:, 0] = (width - 1) - out[:, 0]  # pixel-centre convention: the centre of column i is at x = i
    return out


def mirror_image(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow versions
        return ImageFont.load_default()


def save_preview(path, img_before, mesh_before, img_after, mesh_after, v1, v2, panel_w=480):
    """Side-by-side image: original (left) and fixed (right); landmark #1 in red, #2 in blue."""
    panels = []
    for im, m in ((img_before, mesh_before), (img_after, mesh_after)):
        im = im.convert("RGB")
        s = panel_w / im.width
        im = im.resize((panel_w, max(1, round(im.height * s))))
        d = ImageDraw.Draw(im)
        f = _font(18)
        for v, col, tag in ((v1, (255, 60, 60), "1"), (v2, (60, 170, 255), "2")):
            x, y = float(m[v, 0]) * s, float(m[v, 1]) * s
            d.ellipse([x - 6, y - 6, x + 6, y + 6], outline=col, width=3)
            d.text((x + 9, y - 22), tag, fill=col, font=f)
        panels.append(im)
    canvas = Image.new("RGB", (panel_w * 2 + 10, max(p.height for p in panels)), (30, 30, 30))
    canvas.paste(panels[0], (0, 0))
    canvas.paste(panels[1], (panel_w + 10, 0))
    canvas.save(path)


def main():
    data = Path(DATA_DIR)
    out = Path(OUT_DIR) if OUT_DIR else data.with_name(data.name + "_fixed")
    meshes_dir, images_dir = data / "meshes", data / "images"
    if not meshes_dir.is_dir() or not images_dir.is_dir():
        sys.exit(f"Cannot find {images_dir} or {meshes_dir}. "
                 f"Check that DATA_DIR points to the folder exported by the annotator.")
    if out.resolve() == data.resolve():
        sys.exit("OUT_DIR must differ from DATA_DIR (the original data is never modified in place).")
    v1, v2 = landmark_vertices(data)
    print(f"Data folder:   {data}\nOutput folder: {out}")
    print(f"Orientation is checked with vertex {v1} (landmark #1) and vertex {v2} (landmark #2); "
          f"#1 to the left of #2 = normal")

    preview_dir = out / "flip_preview"
    if not DRY_RUN:
        if out.exists() and any(out.iterdir()) and not OVERWRITE:
            sys.exit(f"Output folder {out} already exists and is not empty. "
                     f"Choose another OUT_DIR or set OVERWRITE = True.")
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "meshes").mkdir(parents=True, exist_ok=True)
    if SAVE_PREVIEW:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], []
    for mp in sorted(meshes_dir.glob("*.npy")):
        ip = find_image(images_dir, mp.stem)
        if ip is None:
            skipped.append(mp.stem)
            continue
        mesh = np.load(mp)
        if mesh.ndim != 2 or mesh.shape[1] != 2 or max(v1, v2) >= len(mesh):
            sys.exit(f"{mp.name}: mesh shape {mesh.shape} does not match vertex indices {v1}/{v2}")
        with Image.open(ip) as im:
            width = im.width
        dx, verdict = decide(mesh, width, v1, v2)
        rows.append({"sample": mp.stem, "width": width, "x1": round(float(mesh[v1, 0]), 2),
                     "x2": round(float(mesh[v2, 0]), 2), "dx": round(dx, 2), "result": verdict})

        if verdict == "flipped":
            with Image.open(ip) as im:
                im.load()
                fixed_img = mirror_image(im)
                fixed_mesh = mirror_mesh(mesh, width)
                if SAVE_PREVIEW:
                    save_preview(preview_dir / f"{mp.stem}.jpg", im, mesh, fixed_img, fixed_mesh, v1, v2)
            if not DRY_RUN:
                fixed_img.save(out / "images" / f"{mp.stem}.png")
                np.save(out / "meshes" / f"{mp.stem}.npy", fixed_mesh)
        elif not DRY_RUN:
            shutil.copy2(ip, out / "images" / ip.name)
            shutil.copy2(mp, out / "meshes" / mp.name)

    if not DRY_RUN:
        for f in data.iterdir():  # topology.json, triangulation.json etc. do not depend on flipping: copy as is
            if f.is_file():
                shutil.copy2(f, out / f.name)
        with open(out / "flip_report.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["sample", "width", "x1", "x2", "dx", "result"])
            w.writeheader()
            w.writerows(rows)

    n = {k: sum(r["result"] == k for r in rows) for k in ("ok", "flipped", "uncertain")}
    print(f"{len(rows)} samples: {n['ok']} normal, {n['flipped']} flipped, {n['uncertain']} uncertain")
    if skipped:
        print(f"WARNING: {len(skipped)} meshes have no image with the same name and were skipped: "
              f"{skipped[:5]}{' ...' if len(skipped) > 5 else ''}")
    if n["uncertain"]:
        print("Uncertain samples (copied unchanged, please check them manually):",
              [r["sample"] for r in rows if r["result"] == "uncertain"])
    if DRY_RUN:
        print("(DRY_RUN: no data files were written)")
        return
    print(f"Done. Report: {out / 'flip_report.csv'}" + (f"; previews: {preview_dir}" if SAVE_PREVIEW else ""))
    # Self-check: in the output, landmark #1 must be left of landmark #2 for every decided sample
    bad = []
    for r in rows:
        if r["result"] != "uncertain":
            m = np.load(out / "meshes" / f"{r['sample']}.npy")
            if m[v1, 0] >= m[v2, 0]:
                bad.append(r["sample"])
    print("Self-check:", "passed, all decided samples have the same orientation" if not bad else f"FAILED: {bad[:5]}")
    if bad:
        sys.exit(1)
    print(f"Next step: train with --data {out}")


if __name__ == "__main__":
    main()
