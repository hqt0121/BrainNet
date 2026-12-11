"""Dataset: ultrasound images + fixed-topology 2D meshes.

data/
  images/<id>.png
  meshes/<id>.npy | .obj | .csv | .txt     vertices (V,2), original image pixel coords (x, y)
  topology.json                            faces/edges (+ vertex_labels)
"""
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

import geometry as G


def find_pairs(root):
    root = Path(root)
    meshes = {p.stem: p for p in sorted((root / "meshes").iterdir()) if p.suffix in G.MESH_EXT}
    pairs = [(p.stem, p, meshes[p.stem]) for p in sorted((root / "images").iterdir())
             if p.suffix.lower() in G.IMAGE_EXT and p.stem in meshes]
    if not pairs:
        raise FileNotFoundError(f"No image / mesh pairs with matching names found under {root}")
    return pairs


def split_by_subject(pairs, regex=r"^([^_]+)", ratios=(0.8, 0.1, 0.1), seed=42):
    """Split by subject so neighbouring frames of one person never span train and val/test."""
    def subject(name):
        m = re.match(regex, name)
        return m.group(1) if m else name

    subjects = sorted({subject(p[0]) for p in pairs})
    if len(subjects) < 3:
        raise ValueError("At least 3 subjects are required for a train/val/test split")
    random.Random(seed).shuffle(subjects)
    n_val = max(1, round(len(subjects) * ratios[1]))
    n_test = max(1, round(len(subjects) * ratios[2]))
    groups = {"val": set(subjects[:n_val]),
              "test": set(subjects[n_val:n_val + n_test]),
              "train": set(subjects[n_val + n_test:])}
    return {k: [p for p in pairs if subject(p[0]) in s] for k, s in groups.items()}


def check_topology(pairs, topo, n_verts):
    """Check every sample's vertex count; connectivity stored in .obj files must match too."""
    reference = {tuple(e) for e in topo["edges"].tolist()}
    for name, _, mesh_path in pairs:
        if len(G.load_vertices(mesh_path)) != n_verts:
            raise ValueError(f"{name}: vertex count differs from {n_verts}")
        if mesh_path.suffix == ".obj":
            _, f, e = G.read_obj(mesh_path)
            if len(f) or len(e):
                if {tuple(x) for x in G.edges_from(f, e).tolist()} != reference:
                    raise ValueError(f"{name}: connectivity does not match the topology")


def augment(img, verts, size):
    """Geometric augmentation on image and vertices; intensity augmentation mimics
    ultrasound gain / attenuation / speckle noise.

    No left-right flips: flipping would break the vertex numbering of left/right structures.
    """
    ang = np.deg2rad(random.uniform(-15, 15))
    s = random.uniform(0.9, 1.1)
    t = np.array([random.uniform(-0.05, 0.05), random.uniform(-0.05, 0.05)]) * size
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    half = (size - 1) / 2.0

    new_verts = (s * (verts * half) @ R.T + t) / half
    # PIL needs the output -> input mapping (continuous coords, image center at size/2)
    inv = R.T / s
    offset = size / 2.0 - inv @ (size / 2.0 + t)
    img = img.transform((size, size), Image.AFFINE,
                        (inv[0, 0], inv[0, 1], offset[0], inv[1, 0], inv[1, 1], offset[1]),
                        resample=Image.BILINEAR)

    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.25))
    a = np.asarray(img, np.float32) / 255.0
    a = np.clip(a, 0, 1) ** random.uniform(0.7, 1.4)                  # gamma / dynamic range
    a *= np.linspace(1.0, random.uniform(0.7, 1.2), size)[:, None]    # depth gain
    a *= 1.0 + np.random.randn(size, size) * random.uniform(0, 0.1)   # multiplicative speckle
    return np.clip(a, 0, 1).astype(np.float32), new_verts.astype(np.float32)


def normalize_image(a):
    return torch.from_numpy(((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32))[None]


class UltrasoundMeshDataset(Dataset):
    def __init__(self, pairs, topo, size=256, train=False):
        self.pairs, self.topo, self.size, self.train = pairs, topo, size, train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        name, img_path, mesh_path = self.pairs[i]
        img, tf = G.letterbox(G.load_image(img_path), self.size)
        verts = G.to_normalized(G.load_vertices(mesh_path), tf, self.size)
        if self.train:
            arr, verts = augment(img, verts, self.size)
        else:
            arr = np.asarray(img, np.float32) / 255.0
        return {
            "image": normalize_image(arr),
            "verts": torch.from_numpy(verts),
            "seg": torch.from_numpy(G.rasterize(verts, self.topo, self.size).copy()),
            # original-image pixels per normalized unit (for error reporting)
            "px_per_unit": torch.tensor((self.size - 1) / 2.0 / tf[0], dtype=torch.float32),
            "name": name,
        }


def mean_template(pairs, size):
    """Mean training shape used as the template (training set only, to avoid leakage)."""
    acc = 0
    for _, img_path, mesh_path in pairs:
        with Image.open(img_path) as im:
            img = Image.new("L", im.size)
        _, tf = G.letterbox(img, size)
        acc = acc + G.to_normalized(G.load_vertices(mesh_path), tf, size)
    return torch.from_numpy((acc / len(pairs)).astype(np.float32))
