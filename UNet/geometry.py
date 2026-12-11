"""Image / mesh I/O and geometry utilities (NumPy and Pillow only).

Coordinate conventions:
  pixel coords (x=column, y=row), origin at the center of the top-left pixel;
  normalized coords [-1, 1], matching grid_sample(align_corners=True).
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MESH_EXT = (".npy", ".obj", ".csv", ".txt")


# ---------------------------------------------------------------- I/O
def read_obj(path):
    verts, faces, edges = [], [], []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(p[1]), float(p[2])])  # z is ignored
        elif p[0] in ("f", "l"):
            raw = [int(t.split("/")[0]) for t in p[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in raw]
            if p[0] == "f":  # fan-triangulate polygons
                faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
            else:
                edges += [[a, b] for a, b in zip(idx[:-1], idx[1:])]
    return (np.asarray(verts, np.float32),
            np.asarray(faces, np.int64).reshape(-1, 3),
            np.asarray(edges, np.int64).reshape(-1, 2))


def load_vertices(path):
    path = Path(path)
    if path.suffix == ".obj":
        v = read_obj(path)[0]
    elif path.suffix == ".npy":
        v = np.load(path)
    else:
        delim = "," if path.suffix == ".csv" else None
        v = np.loadtxt(path, delimiter=delim)
    v = np.asarray(v, np.float32)
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError(f"{path}: vertices must have shape (V, 2), got {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError(f"{path}: vertices contain NaN/Inf")
    return v


def edges_from(faces, edges):
    """Merge triangle edges and explicit line segments; deduplicate (undirected)."""
    parts = [edges.reshape(-1, 2)]
    if len(faces):
        parts += [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    e = np.sort(np.concatenate(parts), axis=1)
    return np.unique(e[e[:, 0] != e[:, 1]], axis=0)


def connected_components(n, edges):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        parent[find(int(a))] = find(int(b))
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.asarray([ids[r] for r in roots], np.int64)


def load_topology(path, n_verts):
    """topology.json / .npz / .obj.

    json/npz fields: faces (F,3) and/or edges (E,2); optional vertex_labels (V,) with structure IDs.
    Without vertex_labels, structures are the connected components.
    """
    path = Path(path)
    faces, edges, labels = [], [], None
    if path.suffix == ".obj":
        _, faces, edges = read_obj(path)
    else:
        d = json.loads(path.read_text()) if path.suffix == ".json" else dict(np.load(path))
        faces = d.get("faces", [])
        edges = d.get("edges", [])
        labels = d.get("vertex_labels")
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    edges = edges_from(faces, np.asarray(edges, np.int64).reshape(-1, 2))
    if not len(edges):
        raise ValueError("Topology has no edges; provide faces or edges (0-based indices)")
    if edges.min() < 0 or edges.max() >= n_verts:
        raise ValueError(f"Topology index out of range [0, {n_verts - 1}]")
    if labels is None:
        labels = connected_components(n_verts, edges)
    else:  # renumber to 0..K-1
        labels = np.unique(np.asarray(labels), return_inverse=True)[1].astype(np.int64)
    if len(labels) != n_verts:
        raise ValueError("vertex_labels length must equal the number of vertices")
    return {"faces": faces, "edges": edges, "labels": labels.reshape(-1)}


def write_obj(path, verts, faces, edges):
    lines = [f"v {x:.4f} {y:.4f} 0" for x, y in verts]
    if len(faces):
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    else:
        lines += [f"l {a + 1} {b + 1}" for a, b in edges]
    Path(path).write_text("\n".join(lines) + "\n")


def load_image(path):
    return Image.open(path).convert("L")


# ---------------------------------------------------------------- coordinate transforms
def letterbox(img, size):
    """Resize keeping aspect ratio and pad with black. Returns image and (sx, sy, padx, pady)."""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    px, py = (size - nw) // 2, (size - nh) // 2
    out = Image.new("L", (size, size), 0)
    out.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    return out, (nw / w, nh / h, px, py)


def to_normalized(v, tf, size):
    sx, sy, px, py = tf
    p = (v + 0.5) * np.array([sx, sy]) - 0.5 + np.array([px, py])
    return (2.0 * p / (size - 1) - 1.0).astype(np.float32)


def to_original(v, tf, size):
    sx, sy, px, py = tf
    p = (v + 1.0) * (size - 1) / 2.0
    return ((p - np.array([px, py]) + 0.5) / np.array([sx, sy]) - 0.5).astype(np.float32)


# ---------------------------------------------------------------- segmentation labels from meshes
def closed_loops(n, edges):
    """Ordered vertex indices of each simple closed contour; other components are skipped."""
    nbr = [[] for _ in range(n)]
    for a, b in edges:
        nbr[a].append(int(b))
        nbr[b].append(int(a))
    comp = connected_components(n, edges)
    loops = []
    for c in range(comp.max() + 1):
        ids = np.flatnonzero(comp == c)
        if len(ids) < 3 or any(len(nbr[i]) != 2 for i in ids):
            continue
        loop = [int(ids[0]), nbr[ids[0]][0]]
        while len(loop) < len(ids):
            a, b = nbr[loop[-1]]
            loop.append(b if a == loop[-2] else a)
        loops.append(loop)
    return loops


def rasterize(v_norm, topo, size):
    """Mesh -> label map (0=background, k+1=structure k). Large ones first, inner ones on top."""
    p = (v_norm + 1.0) * (size - 1) / 2.0
    labels = topo["labels"]
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    pts = lambda ids: [(float(p[i, 0]), float(p[i, 1])) for i in ids]
    if len(topo["faces"]):
        polys = {}
        for f in topo["faces"]:
            polys.setdefault(int(labels[f[0]]), []).append(f)
    else:
        polys = {}
        for loop in closed_loops(len(p), topo["edges"]):
            polys.setdefault(int(labels[loop[0]]), []).append(loop)
    extent = lambda k: np.prod(np.ptp(p[labels == k], axis=0))
    for k in sorted(polys, key=extent, reverse=True):
        for poly in polys[k]:
            draw.polygon(pts(poly), fill=k + 1)
    # open curves (no fillable area) are drawn as thick lines
    for k in range(labels.max() + 1):
        if k not in polys:
            for a, b in topo["edges"]:
                if labels[a] == k:
                    draw.line(pts([a, b]), fill=k + 1, width=3)
    return np.asarray(mask, np.int64)
