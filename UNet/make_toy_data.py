"""Generate synthetic ultrasound-like data, only to check that the code runs:
python make_toy_data.py --out toy"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

N = 32  # vertices per ring


def disk_topology():
    """Center point + 2 rings; triangle mesh with consistent orientation."""
    faces = [[0, 1 + k, 1 + (k + 1) % N] for k in range(N)]
    for k in range(N):
        a, b = 1 + k, 1 + (k + 1) % N
        faces += [[a, a + N, b + N], [a, b + N, b]]
    return np.array(faces)


def disk_verts(cx, cy, rx, ry, rot):
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)
    ring = np.stack([rx * np.cos(t), ry * np.sin(t)], 1)
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    return np.concatenate([[[0, 0]], ring * 0.5, ring]) @ R.T + [cx, cy]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="toy")
    p.add_argument("--subjects", type=int, default=60)
    args = p.parse_args()
    root = Path(args.out)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "meshes").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    W, H = 320, 240

    for s in range(args.subjects):
        base = rng.uniform([145, 115], [175, 135])
        size = rng.uniform(0.85, 1.15)
        for frame in range(3):
            c = base + rng.normal(0, 2, 2)
            rot = rng.normal(0, 0.1)
            parts = [disk_verts(c[0] + dx * size, c[1], 14 * size * rng.uniform(0.8, 1.2),
                                34 * size * rng.uniform(0.85, 1.15), rot + tilt)
                     for dx, tilt in ((-28, 0.3), (28, -0.3))]  # left / right ventricle
            im = Image.new("L", (W, H), 0)
            d = ImageDraw.Draw(im)
            d.pieslice([W / 2 - 230, -220, W / 2 + 230, 240], 50, 130, fill=90)  # fan-shaped field of view
            for v in parts:
                d.polygon([tuple(q) for q in v[1 + N:].tolist()], fill=25, outline=170)
            a = np.asarray(im.filter(ImageFilter.GaussianBlur(1.5)), np.float32)
            a = np.clip(a * rng.gamma(12, 1 / 12, a.shape), 0, 255).astype(np.uint8)
            name = f"s{s:03d}_{frame}"
            Image.fromarray(a).save(root / "images" / f"{name}.png")
            np.save(root / "meshes" / f"{name}.npy", np.concatenate(parts).astype(np.float32))

    f = disk_topology()
    n = 2 * N + 1
    topo = {"faces": np.concatenate([f, f + n]).tolist(), "vertex_labels": [0] * n + [1] * n}
    (root / "topology.json").write_text(json.dumps(topo))
    print(f"{args.subjects * 3} samples -> {root}")


if __name__ == "__main__":
    main()
