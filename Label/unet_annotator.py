#!/usr/bin/env python3
"""Landmark annotation tool that produces training data for the UNet (us2mesh) project.

Every slice is annotated with the SAME ordered set of landmark points (dots ● and stars ★),
laid out like the reference demo sketch shown in the side panel. Landmarks are grouped into
structures (closed contour like the brain outline, or open curves / lines / single points).

UNet needs, for every image, a mesh of V vertices (x, y) in which vertex i is the SAME
anatomical location in every sample, plus one topology.json shared by all samples. Because every
landmark has a fixed identity (not just a click order) and every group has a fixed number of
vertices, that is guaranteed:  mesh vertices = the landmarks themselves, optionally with
`verts_per_segment - 1` smooth interpolated vertices between consecutive landmarks.

Output (default <folder>/unet_data, directly usable by `python train.py --data ...`):
    images/<id>.png     grayscale image (exactly what was shown on screen)
    meshes/<id>.npy     (V, 2) float32 vertices, pixel coords (x=column, y=row)
    topology.json       edges + vertex_labels (+ structure names, vertex kinds, group ranges)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
VOLUME_EXT = (".nii.gz", ".nii")
FORMAT = "unet-landmark-annotations-v2"
KINDS = ("dot", "star")


# ------------------------------------------------------------------ default schema (from the demo sketch)
def _pts(spec):
    """'d654,87 s1230,502' -> dot at (654,87), star at (1230,502). Coordinates are demo-sketch pixels."""
    num = lambda v: int(float(v)) if float(v).is_integer() else float(v)
    return [{"kind": "star" if t[0] == "s" else "dot", "xy": [num(v) for v in t[1:].split(",")]}
            for t in spec.split()]


def _group(name, color, spec, closed=False, m=1, cls=None, outer=False, migrate_from=None, strokes=None):
    g = {"name": name, "color": color, "closed": closed, "verts_per_segment": m, "points": _pts(spec)}
    if strokes:       # explicit polylines (lists of point indices); a point may be on several strokes
        g["strokes"] = strokes
    if migrate_from:  # [{"name": old group, "index_map": [new index of old point 0 (or None), ...]}] for old files
        g["migrate_from"] = migrate_from
    if outer:
        g["outer"] = True
    if cls:
        g["class"] = cls
    return g


DEFAULT_SCHEMA = {
    "rule": "Place the landmarks in the order shown on the reference map (dots ● and stars ★ are all "
            "landmarks). Click a point on the map to choose which one to place next; drag a placed point to adjust.",
    "template_size": [1280, 1082],
    # the reference map is mirror-symmetric about this horizontal line (y in template pixels):
    # every point above it has a partner below it with the same x, and axis points lie on it
    "symmetry_axis_y": 541,
    # annotation sequence (inner before outer, left to right on the reference map):
    #   "group-left-to-right": finish one colour/group at a time; groups sorted left to right (groups flagged
    #                          "outer" last); inside a group follow the line, starting from its left end
    #                          (closed contour: start at its left-most point and keep the written direction)
    #   "left-to-right":       one global left-to-right sweep over all points (outer groups last)
    #   "group":               exactly the order written in this file
    "sequence": "group-left-to-right",
    "structures": [
        # 14 points, clockwise starting from the top-most point
        _group("Brain outline", "#c27bff",
               "d666,87 d874,122 d1049,187 d1212,407 s1230,541 d1212,675 d1049,895 d874,960 "
               "d666,995 d379,961 d142,843 d27,541 d142,239 d379,121", closed=True, m=4, outer=True),
        _group("Left short line", "#e0e0e0", "d140,541 d258,541"),
        _group("Left upper arc", "#ff8a3d", "d262,481 s319,501 d368,515"),
        _group("Left lower arc", "#ffc83d", "d262,601 s319,581 d368,567"),
        # former Midline + upper hook + lower hook + bracket in one group (one colour). Points are listed in
        # annotation order: first the chain  upper star -> ... -> centre -> ... -> lower star,  then the two
        # midline ends. The midline passes through the centre point (index 4).
        _group("Center structure", "#37d67a",
               "s658,365 d713,430 d834,438 s858,495 d857,541 s858,587 d834,644 d713,652 s658,717 d418,541 d888,541",
               strokes=[[0, 1, 2, 3, 4, 5, 6, 7, 8], [9, 4, 10]],
               migrate_from=[
                   # from the previous 13-point layout (midline ends first, then the chain with two hook dots)
                   {"name": "Center structure", "index_map": [9, 10, 0, None, 1, 2, 3, 4, 5, 6, 7, None, 8]},
                   # from the layout with separate groups
                   {"name": "Midline", "index_map": [9, 10]},
                   {"name": "Center upper hook", "index_map": [None, None, 0]},
                   {"name": "Center lower hook", "index_map": [None, None, 8]},
                   {"name": "Center bracket", "index_map": [1, 2, 3, 4, 5, 6, 7]}]),
        _group("Right bracket", "#48a7ff", "d875,279 s982,409 d1110,413 s1115,541 d1110,669 s982,673 d875,803"),
        _group("Right inner arc", "#b6e32e", "d1024,485 s1007,541 d1024,597"),
        # upper/lower point lie on the segment blue-point -- purple-point, and the two cyan segments are
        # parallel to the blue segments (1110,413)-(1115,541) and (1115,541)-(1110,669)
        _group("Right strip line", "#00d4ff", "d1166.9,409.7 s1172,541 d1166.9,672.3",
               migrate_from=[{"name": "Right strip star", "index_map": [1]}]),
    ],
}


# ------------------------------------------------------------------ schema
def load_schema(path=None):
    schema = copy.deepcopy(DEFAULT_SCHEMA)
    if path:
        schema = json.loads(Path(path).read_text(encoding="utf-8"))
    structs = schema.get("structures")
    if not structs:
        raise ValueError("schema needs a non-empty 'structures' list")
    names = [s["name"] for s in structs]
    if len(set(names)) != len(names):
        raise ValueError("structure names must be unique")
    palette = ["#ff5656", "#37d67a", "#48a7ff", "#ffc83d", "#c27bff", "#ff8a3d"]
    for i, s in enumerate(structs):
        s.setdefault("color", palette[i % len(palette)])
        s["closed"] = bool(s.get("closed", False))
        s["outer"] = bool(s.get("outer", False))
        s["verts_per_segment"] = int(s.get("verts_per_segment", 1))
        pts = s.get("points")
        if not pts:
            raise ValueError(f"{s['name']}: needs a 'points' list")
        for p in pts:
            if p.get("kind", "dot") not in KINDS:
                raise ValueError(f"{s['name']}: point kind must be 'dot' or 'star'")
            p.setdefault("kind", "dot")
        if s["verts_per_segment"] < 1:
            raise ValueError(f"{s['name']}: verts_per_segment must be >= 1")
        if s["closed"] and len(pts) < 3:
            raise ValueError(f"{s['name']}: a closed contour needs at least 3 points")
        if isinstance(s.get("migrate_from"), dict):
            s["migrate_from"] = [s["migrate_from"]]
        if s.get("strokes"):
            if s["closed"] or s["verts_per_segment"] != 1:
                raise ValueError(f"{s['name']}: 'strokes' needs closed=false and verts_per_segment=1")
            for ch in s["strokes"]:
                if len(ch) < 2 or any(not isinstance(i, int) or not 0 <= i < len(pts) for i in ch):
                    raise ValueError(f"{s['name']}: every stroke needs >= 2 valid point indices")
    schema.setdefault("rule", "")
    if schema.get("sequence", "group-left-to-right") not in ("group-left-to-right", "left-to-right", "group"):
        raise ValueError("sequence must be 'group-left-to-right', 'left-to-right' or 'group'")
    schema["has_template"] = bool(schema.get("template_size")) and all("xy" in p for s in structs for p in s["points"])
    return schema


def schema_to_text(schema):
    """Readable JSON: one line per point."""
    schema = {k: v for k, v in schema.items() if k != "has_template"}
    out = ["{", f'  "rule": {json.dumps(schema.get("rule", ""), ensure_ascii=False)},',
           f'  "template_size": {json.dumps(schema.get("template_size"))},',
           f'  "symmetry_axis_y": {json.dumps(schema.get("symmetry_axis_y"))},',
           f'  "sequence": {json.dumps(schema.get("sequence", "group-left-to-right"))},', '  "structures": [']
    for i, s in enumerate(schema["structures"]):
        head = {k: v for k, v in s.items() if k != "points"}
        out.append("    {" + ", ".join(f'"{k}": {json.dumps(v, ensure_ascii=False)}' for k, v in head.items()) + ',')
        out.append('     "points": [')
        pts = [f'       {json.dumps(p)}' for p in s["points"]]
        out.append(",\n".join(pts))
        out.append("     ]}" + ("," if i < len(schema["structures"]) - 1 else ""))
    out += ["  ]", "}"]
    return "\n".join(out) + "\n"


def n_points(s):
    return len(s["points"])


def n_verts(s):
    K, m = n_points(s), s["verts_per_segment"]
    return K * m if s["closed"] else ((K - 1) * m + 1 if K > 1 else 1)


def schema_signature(schema):
    return [[s["name"], s["closed"], s["verts_per_segment"], [p["kind"] for p in s["points"]]]
            + ([s["strokes"]] if s.get("strokes") else []) for s in schema["structures"]]


def group_chains(s):
    """Polylines (lists of point indices) that make up a group; a closed group's ring is not repeated here."""
    return s["strokes"] if s.get("strokes") else [list(range(len(s["points"])))]


def line_order(s):
    """Point indices of one group in drawing order along its line. Open line: from the end that lies
    further left (ties: further up). Closed contour: from its left-most point, same direction as written."""
    K = len(s["points"])
    idx = list(range(K))
    xy = lambda j: tuple(s["points"][j]["xy"])
    if s.get("strokes"):          # written order = annotation order
        return idx
    if s["closed"]:
        start = min(idx, key=xy)
        return idx[start:] + idx[:start]
    return idx[::-1] if K > 1 and xy(K - 1) < xy(0) else idx


def order(schema):
    """Annotation sequence: [(group index, point index), ...]. It only decides which landmark is
    offered next; landmark identity (and so the mesh vertex order) is fixed by the schema.
    Default: inner points first, 'outer' groups (the brain outline) last, each part left to right."""
    structs = schema["structures"]
    items = [(gi, j) for gi, s in enumerate(structs) for j in range(n_points(s))]
    mode = schema.get("sequence", "group-left-to-right")
    if mode == "group" or not schema.get("has_template"):
        return items
    xy = lambda gi, j: tuple(structs[gi]["points"][j]["xy"])
    if mode == "left-to-right":
        return sorted(items, key=lambda it: (structs[it[0]]["outer"], *xy(*it)))
    group_key = lambda gi: (structs[gi]["outer"], min(xy(gi, j) for j in range(n_points(structs[gi]))))
    return [(gi, j) for gi in sorted(range(len(structs)), key=group_key) for j in line_order(structs[gi])]


def build_topology(schema):
    """Edges follow each group's curve (ring for closed groups, chain for open ones, none for a
    single point). vertex_labels = structure class (groups sharing a 'class' share a label)."""
    edges, labels, kinds, groups, class_names = [], [], [], [], []
    off = 0
    for s in schema["structures"]:
        cls = s.get("class", s["name"])
        if cls not in class_names:
            class_names.append(cls)
        n, m, K = n_verts(s), s["verts_per_segment"], n_points(s)
        if s.get("strokes"):
            edges += [[off + a, off + b] for ch in s["strokes"] for a, b in zip(ch[:-1], ch[1:])]
        elif s["closed"]:
            edges += [[off + i, off + (i + 1) % n] for i in range(n)]
        else:
            edges += [[off + i, off + i + 1] for i in range(n - 1)]
        labels += [class_names.index(cls)] * n
        vk = ["interp"] * n
        for j, p in enumerate(s["points"]):
            vk[j * m if K > 1 else 0] = p["kind"]
        kinds += vk
        groups.append({"name": s["name"], "class": cls, "closed": s["closed"], "vertex_range": [off, off + n]})
        off += n
    return {"edges": edges, "vertex_labels": labels, "structure_names": class_names,
            "vertex_kinds": kinds, "groups": groups}


# ------------------------------------------------------------------ geometry
def _catmull_rom_segment(p0, p1, p2, p3, n=48):
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def _resample(poly, m):
    """m points equally spaced by arc length along an open polyline, starting at poly[0]."""
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    if d[-1] < 1e-9:
        return np.repeat(poly[:1], m, axis=0)
    t = np.linspace(0.0, d[-1], m, endpoint=False)
    return np.stack([np.interp(t, d, poly[:, 0]), np.interp(t, d, poly[:, 1])], axis=1)


def build_mesh(points, m, closed, size=None):
    """K landmarks -> contour vertices; landmark j is vertex j*m. m == 1 returns the landmarks."""
    P = np.asarray(points, np.float64)
    K = len(P)
    if m == 1 or K == 1:
        v = P.copy()
    else:
        out = []
        for i in range(K if closed else K - 1):
            p0 = P[i - 1] if (closed or i > 0) else P[0]
            p3 = P[(i + 2) % K] if (closed or i + 2 < K) else P[-1]
            seg = np.vstack([_catmull_rom_segment(p0, P[i], P[(i + 1) % K], p3), P[(i + 1) % K]])
            out.append(_resample(seg, m))
        v = np.concatenate(out)
        if not closed:
            v = np.vstack([v, P[-1]])
    if size is not None:
        w, h = size
        v[:, 0] = np.clip(v[:, 0], -0.5, w - 0.5)
        v[:, 1] = np.clip(v[:, 1], -0.5, h - 0.5)
    return v.astype(np.float32)


def build_sample_mesh(rec, schema):
    parts = [build_mesh(rec["landmarks"][s["name"]], s["verts_per_segment"], s["closed"], rec.get("size"))
             for s in schema["structures"]]
    return np.concatenate(parts).astype(np.float32)


def group_placed(rec, s):
    lms = (rec or {}).get("landmarks", {}).get(s["name"], [])
    return sum(p is not None for p in lms)


def is_complete(rec, schema):
    return bool(rec) and all(group_placed(rec, s) == n_points(s) for s in schema["structures"])


# ------------------------------------------------------------------ Delaunay triangulation of the template
def landmark_points(schema):
    """Template (reference map) coordinates of all landmarks, schema order -> (L, 2)."""
    return np.array([p["xy"] for s in schema["structures"] for p in s["points"]], np.float64)


def landmark_vertex_indices(schema):
    """Index of every landmark inside the exported mesh (schema order)."""
    idx, off = [], 0
    for s in schema["structures"]:
        m, K = s["verts_per_segment"], n_points(s)
        idx += [off + (j * m if K > 1 else 0) for j in range(K)]
        off += n_verts(s)
    return idx


def flat_landmarks(rec, schema):
    return np.array([rec["landmarks"][s["name"]][j] for s in schema["structures"] for j in range(n_points(s))], np.float64)


def _bowyer_watson(P):
    """Plain Delaunay (used only when scipy is not installed). Returns (T, 3) index triples."""
    n = len(P)
    c, d = (P.min(0) + P.max(0)) / 2, float(np.ptp(P, axis=0).max()) * 50 + 1
    pts = np.vstack([P, [[c[0] - d, c[1] - d], [c[0], c[1] + d], [c[0] + d, c[1] - d]]])

    def in_circle(t, q):
        a, b, cc = pts[list(t)] - q
        det = (a @ a) * (b[0] * cc[1] - b[1] * cc[0]) - (b @ b) * (a[0] * cc[1] - a[1] * cc[0]) + (cc @ cc) * (a[0] * b[1] - a[1] * b[0])
        orient = (pts[t[1]] - pts[t[0]])[0] * (pts[t[2]] - pts[t[0]])[1] - (pts[t[1]] - pts[t[0]])[1] * (pts[t[2]] - pts[t[0]])[0]
        return det * np.sign(orient) > 1e-9

    tris = [(n, n + 1, n + 2)]
    for i in range(n):
        bad = [t for t in tris if in_circle(t, pts[i])]
        edges = {}
        for t in bad:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edges[tuple(sorted(e))] = edges.get(tuple(sorted(e)), 0) + 1
        tris = [t for t in tris if t not in bad] + [(a, b, i) for (a, b), k in edges.items() if k == 1]
    return np.array([t for t in tris if max(t) < n], np.int64).reshape(-1, 3)


def _inside(poly, q):
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if (y1 > q[1]) != (y2 > q[1]) and q[0] < (x2 - x1) * (q[1] - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def signed_areas(P, faces):
    a, b, c = P[faces[:, 0]], P[faces[:, 1]], P[faces[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def build_triangulation(schema):
    """Delaunay triangulation of the TEMPLATE landmarks. Computed once, so every sample shares the same
    connectivity (faces index the landmarks in schema order). Triangles outside the 'outer' contour and
    zero-area triangles are dropped; all faces get the same orientation. None without a template."""
    if not schema.get("has_template"):
        return None
    P = landmark_points(schema)
    try:
        from scipy.spatial import Delaunay
        faces = np.asarray(Delaunay(P).simplices, np.int64)
    except ImportError:
        faces = _bowyer_watson(P)
    area = signed_areas(P, faces)
    faces = np.where((area < 0)[:, None], faces[:, [0, 2, 1]], faces)
    keep = np.abs(area) > 1.0
    outer = [i for i, s in enumerate(schema["structures"]) if s["outer"] and s["closed"]]
    if outer:
        off = [0]
        for s in schema["structures"]:
            off.append(off[-1] + n_points(s))
        poly = P[off[outer[0]]:off[outer[0] + 1]]
        keep &= np.array([_inside(poly, P[f].mean(0)) for f in faces])
    return faces[keep]


def triangulation_to_vertices(schema, faces):
    vi = np.array(landmark_vertex_indices(schema))
    return vi[faces].tolist()


def star_polygon(cx, cy, R):
    pts = []
    for k in range(10):
        r = R if k % 2 == 0 else R * 0.45
        a = -math.pi / 2 + k * math.pi / 5
        pts += [cx + r * math.cos(a), cy + r * math.sin(a)]
    return pts


# ------------------------------------------------------------------ files
def is_volume(path):
    return path.name.lower().endswith(VOLUME_EXT)


def list_sources(folder):
    return [p for p in sorted(folder.iterdir(), key=lambda p: p.name.lower())
            if p.is_file() and p.name.lower().endswith(IMAGE_EXT + VOLUME_EXT)]


def file_stem(path):
    n = path.name
    return n[:-7] if n.lower().endswith(".nii.gz") else Path(n).stem


def sample_key(path, slice_index):
    """2D images keep their own stem (so the subject-id convention before the first '_' is
    yours). Volumes become <subject>_s<slice>; '_' inside the subject name is replaced by '-'
    so that train.py's subject split puts all slices of one volume in the same split."""
    if not is_volume(path):
        return file_stem(path)
    subject = re.sub(r"[^A-Za-z0-9.\-]+", "-", file_stem(path))
    return f"{subject}_s{slice_index:03d}"


def load_gray(path, slice_index=None, vol=None):
    """uint8 (H, W) array in display orientation. Volumes use the same orientation and
    1-99 percentile windowing as ixi_annotator.py (axial slices, np.rot90)."""
    if is_volume(path):
        arr = np.asarray(vol.dataobj[:, :, slice_index], dtype=np.float32)
        while arr.ndim > 2:
            arr = arr[..., 0]
        img = np.rot90(arr)
        finite = img[np.isfinite(img)]
        if not finite.size:
            return np.zeros(img.shape, np.uint8)
        lo, hi = np.percentile(finite, (1, 99))
        if hi <= lo:
            hi = lo + 1
        return np.clip((np.nan_to_num(img) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), np.uint8)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ app
class UNetAnnotator:
    HIT_RADIUS = 10
    MAP_W, MAP_H = 280, 236

    def __init__(self, root, folder, save_path, out_dir, schema, faces_in_topology=False):
        self.root, self.folder, self.save_path, self.out_dir = root, folder, save_path, out_dir
        self.schema, self.structs = schema, schema["structures"]
        self.order = order(schema)
        self.group_seq = list(dict.fromkeys(gi for gi, _ in self.order))   # groups in annotation order
        self.tri = build_triangulation(schema)                              # (F, 3) landmark ids or None
        self.faces_in_topology = faces_in_topology
        self.files = list_sources(folder)
        self.file_pos = 0
        self.vol = None
        self.depth = 1
        self.slice_index = 0
        self.gray = None
        self.size = (1, 1)          # (w, h)
        self.key = ""
        self.photo = None
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self.drag = None            # [name, index, moved?, press x, press y, old value]
        self.panning = None
        self.active = (0, 0)        # (group index, point index) of the landmark to place next
        self.history = []           # (key, group name, index, previous value)
        self._migrated = False
        self.data = self._load_annotations()
        self._build_ui()
        if self._migrated:
            self._after_migration()
        if not self.files:
            messagebox.showwarning("No images", f"No image or NIfTI files found in:\n{folder}", parent=root)
            return
        self._load_file(0)
        if self._migrated:
            self._refresh_panel(self._migration_note)

    # ---------------------------------------------------------- persistence
    def _backup_old(self):
        """Copy the existing annotation file to <name>.backup-<timestamp>.json and return the path."""
        dst = self.save_path.with_name(f"{self.save_path.stem}.backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                                       f"{self.save_path.suffix}")
        shutil.copy2(self.save_path, dst)
        return dst

    def _migrate(self, data, old_sig, new_sig):
        """Keep the points of groups whose definition did not change (plus explicit 'migrate_from' maps)."""
        old = {e[0]: e for e in old_sig}
        # unchanged groups, plus groups where only some points changed kind (dot <-> star): same points, same order
        same = {e[0] for e in new_sig if old.get(e[0]) == e
                or (e[0] in old and old[e[0]][:3] == e[:3] and old[e[0]][4:] == e[4:] and len(old[e[0]][3]) == len(e[3]))}
        mig = {s["name"]: s["migrate_from"] for s in self.structs if s.get("migrate_from")}
        samples = {}
        for key, rec in data["samples"].items():
            lms = {n: v for n, v in rec["landmarks"].items() if n in same}
            for s in self.structs:
                if s["name"] in lms or not mig.get(s["name"]):
                    continue
                new = [None] * n_points(s)
                for m in mig[s["name"]]:
                    src = rec["landmarks"].get(m["name"]) or []
                    for i, j in enumerate(m["index_map"]):
                        if j is not None and i < len(src) and src[i] is not None:
                            new[j] = src[i]
                if any(p is not None for p in new):
                    lms[s["name"]] = new
            if any(p is not None for v in lms.values() for p in v):
                samples[key] = {**rec, "landmarks": lms}
        return {"format": FORMAT, "schema": new_sig, "samples": samples}

    def _load_annotations(self):
        new_sig = schema_signature(self.schema)
        fresh = {"format": FORMAT, "schema": new_sig, "samples": {}}
        if not self.save_path.exists():
            return fresh
        try:
            data = json.loads(self.save_path.read_text(encoding="utf-8"))
            if data.get("format") != FORMAT or not isinstance(data.get("samples"), dict):
                raise ValueError("not a v2 landmark annotation file")
        except (OSError, ValueError) as exc:
            try:
                backup = self._backup_old()
            except OSError:
                backup = None
            messagebox.showwarning("Annotation file", f"Could not use {self.save_path.name} ({exc}).\n"
                                   "Starting a new one." + (f"\nThe old file was copied to {backup.name}." if backup else ""),
                                   parent=self.root)
            return fresh
        if data.get("schema") == new_sig:
            return data
        old_sig = data.get("schema") or []
        old = {e[0]: e for e in old_sig}
        n_same = sum(old.get(e[0]) == e or (e[0] in old and old[e[0]][:3] == e[:3] and old[e[0]][4:] == e[4:]
                                           and len(old[e[0]][3]) == len(e[3])) for e in new_sig)
        ans = messagebox.askyesnocancel(
            "Landmark schema changed",
            f"{self.save_path.name} ({len(data['samples'])} sample(s)) was made with an older landmark layout.\n"
            f"{n_same} of {len(new_sig)} groups are unchanged.\n\n"
            "YES  – keep the points of unchanged groups (and carried-over points) and just mark the new / changed "
            "groups. Samples that become incomplete are removed from the exported dataset until finished.\n"
            "NO   – start a new, empty annotation file.\n"
            "CANCEL – quit without changing anything.\n\n"
            "In both cases the old file is first copied to a .backup file next to it.", parent=self.root)
        if ans is None:
            raise SystemExit(1)
        backup = self._backup_old()
        self._migrated = True
        self._migration_note = f"Old annotations backed up to {backup.name}."
        new = self._migrate(data, old_sig, new_sig) if ans else fresh
        self.data = new
        self._save()
        return new

    def _after_migration(self):
        """Exported files of samples that are no longer complete (or from the old layout) must go."""
        for key, rec in self.data["samples"].items():
            if not is_complete(rec, self.schema):
                self._unexport_sample(key)
        for sub in ("images", "meshes"):   # samples removed from the annotation file
            d = self.out_dir / sub
            if d.is_dir():
                for f in d.iterdir():
                    if f.stem not in self.data["samples"] or not is_complete(self.data["samples"][f.stem], self.schema):
                        try:
                            f.unlink()
                        except OSError:
                            pass
        if any(is_complete(r, self.schema) for r in self.data["samples"].values()):
            self.export_all(silent=True)
        elif self.out_dir.exists():
            self._write_topology()

    def _save(self):
        self.data["updated_at"] = now()
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.save_path.with_suffix(self.save_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.save_path)

    # ---------------------------------------------------------- export
    def _write_topology(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        topo = build_topology(self.schema)
        if self.tri is not None:
            faces_v = triangulation_to_vertices(self.schema, self.tri)
            (self.out_dir / "triangulation.json").write_text(json.dumps({
                "description": "Delaunay triangulation of the template landmarks; 'faces' index the exported mesh vertices.",
                "faces": faces_v, "landmark_vertex": landmark_vertex_indices(self.schema)}), encoding="utf-8")
            if self.faces_in_topology:  # NOTE: UNet then rasterizes the segmentation labels from these triangles
                topo["faces"] = faces_v
        (self.out_dir / "topology.json").write_text(json.dumps(topo), encoding="utf-8")

    def _export_sample(self, key, rec, gray):
        (self.out_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "meshes").mkdir(parents=True, exist_ok=True)
        Image.fromarray(gray, "L").save(self.out_dir / "images" / f"{key}.png")
        np.save(self.out_dir / "meshes" / f"{key}.npy", build_sample_mesh(rec, self.schema))
        self._write_topology()

    def _unexport_sample(self, key):
        for sub, ext in (("images", ".png"), ("meshes", ".npy")):
            try:
                (self.out_dir / sub / f"{key}{ext}").unlink()
            except OSError:
                pass

    def export_all(self, silent=False):
        by_name = {p.name: p for p in self.files}
        done, skipped = 0, []
        for key, rec in self.data["samples"].items():
            if not is_complete(rec, self.schema):
                continue
            path = by_name.get(rec["source"])
            if path is None:
                skipped.append(key)
                continue
            try:
                if key == self.key and self.gray is not None:
                    gray = self.gray
                elif is_volume(path):
                    import nibabel as nib
                    gray = load_gray(path, rec["slice"], nib.load(str(path)))
                else:
                    gray = load_gray(path)
                self._export_sample(key, rec, gray)
                done += 1
            except Exception as exc:  # keep going; report at the end
                skipped.append(f"{key} ({exc})")
        msg = f"Exported {done} complete sample(s) to:\n{self.out_dir}"
        if skipped:
            msg += "\n\nSkipped:\n" + "\n".join(skipped[:15])
        if not silent or skipped:
            messagebox.showinfo("Export", msg, parent=self.root)

    # ---------------------------------------------------------- UI
    def _build_ui(self):
        self.root.title("UNet Landmark Annotator")
        self.root.geometry("1320x880")
        self.root.minsize(860, 640)
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open folder…", command=self._choose_folder).pack(side="left")
        self.file_text = ttk.Label(bar, text="No image loaded", width=60)
        self.file_text.pack(side="left", padx=12)
        ttk.Button(bar, text="◀ Previous file", command=lambda: self._move_file(-1)).pack(side="right")
        ttk.Button(bar, text="Next file ▶", command=lambda: self._move_file(1)).pack(side="right", padx=6)

        self.controls = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        ttk.Button(self.controls, text="◀ Slice", command=lambda: self._move_slice(-1)).pack(side="left")
        ttk.Button(self.controls, text="Slice ▶", command=lambda: self._move_slice(1)).pack(side="left", padx=(5, 10))
        self.slice_slider = ttk.Scale(self.controls, from_=0, to=0, orient="horizontal", command=self._slider_changed)
        self.slice_slider.pack(side="left", fill="x", expand=True)
        self.slice_label = ttk.Label(self.controls, text="Slice 0 / 0", width=16, anchor="e")
        self.slice_label.pack(side="left", padx=8)

        self.body = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        self.body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(self.body, background="#101318", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._render())
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        for b in (2, 3):
            self.canvas.bind(f"<ButtonPress-{b}>", self._pan_start)
            self.canvas.bind(f"<B{b}-Motion>", self._pan_move)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda e: self._wheel(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self._wheel(e, -1))

        side = ttk.Frame(self.body, padding=(10, 0, 0, 0), width=300)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        ttk.Label(side, text="Reference map  (● dot   ★ star)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.minimap = tk.Canvas(side, width=self.MAP_W, height=self.MAP_H, background="#101318",
                                 highlightthickness=1, highlightbackground="#444")
        self.minimap.pack(pady=(3, 6))
        self.minimap.bind("<ButtonPress-1>", self._minimap_click)
        self.group_var = tk.StringVar()
        self.group_box = ttk.Combobox(side, textvariable=self.group_var, state="readonly")
        self.group_box.pack(fill="x")
        self.group_box.bind("<<ComboboxSelected>>", self._group_chosen)
        self.swatch = tk.Label(side, text="", anchor="w", padx=6, pady=2, font=("TkDefaultFont", 10, "bold"))
        self.swatch.pack(fill="x", pady=(4, 0))
        self.hint = ttk.Label(side, text="", wraplength=285, foreground="#1a5fb4")
        self.hint.pack(anchor="w", pady=(6, 4))
        row = ttk.Frame(side)
        row.pack(fill="x")
        ttk.Button(row, text="◀ Prev pt", command=lambda: self._step(-1)).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Next pt ▶", command=lambda: self._step(1)).pack(side="left", expand=True, fill="x", padx=(4, 0))
        ttk.Button(side, text="Undo  (Z)", command=self._undo).pack(fill="x", pady=(4, 0))
        row2 = ttk.Frame(side)
        row2.pack(fill="x", pady=4)
        ttk.Button(row2, text="Reset group", command=self._reset_group).pack(side="left", expand=True, fill="x")
        ttk.Button(row2, text="Clear sample", command=self._clear_sample).pack(side="left", expand=True, fill="x", padx=(4, 0))
        self.show_tri = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Show Delaunay triangulation when complete  (T)", variable=self.show_tri,
                        command=self._render).pack(anchor="w", pady=(0, 4))
        ttk.Button(side, text="Export dataset now", command=self.export_all).pack(fill="x")
        ttk.Separator(side).pack(fill="x", pady=6)
        ttk.Label(side, text="Annotated samples (click to open)").pack(anchor="w")
        lf = ttk.Frame(side)
        lf.pack(fill="both", expand=True, pady=3)
        sb = ttk.Scrollbar(lf, orient="vertical")
        self.sample_list = tk.Listbox(lf, exportselection=False, yscrollcommand=sb.set, height=4)
        sb.config(command=self.sample_list.yview)
        sb.pack(side="right", fill="y")
        self.sample_list.pack(side="left", fill="both", expand=True)
        self.sample_list.bind("<<ListboxSelect>>", self._jump)
        self.status = ttk.Label(side, text="", wraplength=285)
        self.status.pack(anchor="w", pady=4)
        ttk.Label(side, text="Click = place the highlighted (yellow) landmark · drag a point to adjust · "
                             "Ctrl+wheel zoom · right-drag pan · F fit · Up/Down prev/next point · "
                             "Del clear point · N/P next/prev file", wraplength=285, foreground="#666").pack(anchor="w")

        r = self.root
        r.bind("<Left>", lambda _e: self._move_slice(-1))
        r.bind("<Right>", lambda _e: self._move_slice(1))
        r.bind("<Up>", lambda _e: self._step(-1))
        r.bind("<Down>", lambda _e: self._step(1))
        r.bind("<z>", lambda _e: self._undo())
        r.bind("<BackSpace>", lambda _e: self._undo())
        r.bind("<Delete>", lambda _e: self._clear_active())
        r.bind("<n>", lambda _e: self._move_file(1))
        r.bind("<p>", lambda _e: self._move_file(-1))
        r.bind("<f>", lambda _e: self._fit())
        r.bind("<t>", lambda _e: (self.show_tri.set(not self.show_tri.get()), self._render()))
        self._refresh_panel()

    # ---------------------------------------------------------- file / slice handling
    def _choose_folder(self):
        chosen = filedialog.askdirectory(initialdir=str(self.folder), title="Choose image folder")
        if not chosen:
            return
        files = list_sources(Path(chosen))
        if not files:
            messagebox.showinfo("No images", "That folder has no image or NIfTI files.", parent=self.root)
            return
        self.folder, self.files = Path(chosen), files
        self._load_file(0)

    def _load_file(self, pos, slice_index=None):
        self.file_pos = max(0, min(pos, len(self.files) - 1))
        path = self.files[self.file_pos]
        try:
            self.vol = None
            if is_volume(path):
                import nibabel as nib
                self.vol = nib.load(str(path))
                if len(self.vol.shape) < 3:
                    raise ValueError(f"Expected a 3D image, got shape {self.vol.shape}")
                self.depth = int(self.vol.shape[2])
                self.slice_index = self.depth // 2 if slice_index is None else slice_index
                self.slice_slider.configure(to=max(0, self.depth - 1))
                self.controls.pack(fill="x", before=self.body)
            else:
                self.depth, self.slice_index = 1, 0
                self.controls.pack_forget()
            self._show_slice(fit=True)
        except Exception as exc:
            messagebox.showerror("Could not open image", f"{path.name}\n\n{exc}", parent=self.root)

    def _show_slice(self, fit=False):
        path = self.files[self.file_pos]
        self.slice_index = max(0, min(int(self.slice_index), self.depth - 1))
        self.gray = load_gray(path, self.slice_index, self.vol)
        self.size = (self.gray.shape[1], self.gray.shape[0])
        self.key = sample_key(path, self.slice_index)
        self._pil = Image.fromarray(self.gray, "L")
        self.history.clear()
        if self.vol is not None:
            self.slice_slider.set(self.slice_index)
            self.slice_label.configure(text=f"Slice {self.slice_index + 1} / {self.depth}")
        if fit:
            self.zoom, self.pan = 1.0, [0.0, 0.0]
        self.active = self._first_unplaced() or self.order[0]
        self._refresh_panel()
        self._render()

    def _move_file(self, step):
        if self.files:
            self._load_file(self.file_pos + step)

    def _move_slice(self, step):
        if self.vol is not None:
            self.slice_index += step
            self._show_slice()

    def _slider_changed(self, value):
        if self.vol is not None:
            idx = int(float(value))
            if idx != self.slice_index:
                self.slice_index = idx
                self._show_slice()

    def _jump(self, _e=None):
        sel = self.sample_list.curselection()
        if not sel:
            return
        rec = self.data["samples"].get(self._list_keys[sel[0]])
        for i, p in enumerate(self.files):
            if rec and p.name == rec["source"]:
                self._load_file(i, rec.get("slice"))
                return

    # ---------------------------------------------------------- sample / landmark state
    def _rec(self):
        return self.data["samples"].get(self.key)

    def _lms(self, gi, create=False):
        """Landmark list of group gi: one entry per point, [x, y] or None (not placed yet)."""
        s = self.structs[gi]
        rec = self._rec()
        if rec is None:
            if not create:
                return [None] * n_points(s)
            rec = self.data["samples"][self.key] = {
                "source": self.files[self.file_pos].name,
                "slice": int(self.slice_index) if self.vol is not None else None,
                "size": list(self.size), "landmarks": {}, "created_at": now()}
        if s["name"] not in rec["landmarks"]:
            if not create:
                return [None] * n_points(s)
            rec["landmarks"][s["name"]] = [None] * n_points(s)
        return rec["landmarks"][s["name"]]

    def _first_unplaced(self, start=0):
        n = len(self.order)
        for k in range(n):
            gi, j = self.order[(start + k) % n]
            if self._lms(gi)[j] is None:
                return (gi, j)
        return None

    def _next_unplaced_after(self, pos):
        k = self.order.index(pos)
        return self._first_unplaced(k + 1)

    def _set_active(self, pos):
        self.active = pos
        self._refresh_panel()
        self._render()

    def _step(self, d):
        k = (self.order.index(self.active) + d) % len(self.order)
        self._set_active(self.order[k])

    def _commit(self, note=""):
        rec = self._rec()
        if rec is not None and not any(p is not None for lm in rec["landmarks"].values() for p in lm):
            del self.data["samples"][self.key]
            rec = None
        elif rec is not None:
            rec["updated_at"] = now()
        self._save()
        msg = note
        try:
            if rec is not None and is_complete(rec, self.schema):
                self._export_sample(self.key, rec, self.gray)
                msg = (note + " " if note else "") + "Sample complete and exported."
            else:
                self._unexport_sample(self.key)
        except OSError as exc:
            msg = f"Export failed: {exc}"
        self._refresh_panel(msg)
        self._render()

    # ---------------------------------------------------------- editing actions
    def _place(self, gi, j, p, advance=True):
        lms = self._lms(gi, create=True)
        self.history.append((self.key, gi, j, lms[j]))
        lms[j] = [round(float(p[0]), 2), round(float(p[1]), 2)]
        if advance:
            self.active = self._next_unplaced_after((gi, j)) or (gi, j)
        self._commit()

    def _undo(self):
        while self.history and self.history[-1][0] != self.key:
            self.history.pop()
        if not self.history:
            return
        _, gi, j, old = self.history.pop()
        self._lms(gi, create=True)[j] = old
        self.active = (gi, j)
        self._commit()

    def _clear_active(self):
        gi, j = self.active
        lms = self._lms(gi)
        if lms[j] is not None:
            lms = self._lms(gi, create=True)
            self.history.append((self.key, gi, j, lms[j]))
            lms[j] = None
            self._commit()

    def _reset_group(self):
        gi = self.active[0]
        lms = self._lms(gi)
        if any(p is not None for p in lms):
            lms = self._lms(gi, create=True)
            for j, p in enumerate(lms):
                if p is not None:
                    self.history.append((self.key, gi, j, p))
            lms[:] = [None] * len(lms)
            self.active = next(pos for pos in self.order if pos[0] == gi)
            self._commit()

    def _clear_sample(self):
        if self._rec() and messagebox.askyesno("Clear sample", f"Delete all points of {self.key}?", parent=self.root):
            del self.data["samples"][self.key]
            self.history.clear()
            self.active = self.order[0]
            self._commit()

    def _group_chosen(self, _e=None):
        k = self.group_box.current()
        if k >= 0:
            gi = self.group_seq[k]
            lms = self._lms(gi)
            mine = [pos for pos in self.order if pos[0] == gi]
            self._set_active(next((pos for pos in mine if lms[pos[1]] is None), mine[0]))

    # ---------------------------------------------------------- geometry / view
    def _geom(self):
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        iw, ih = self.size
        s = min(cw / iw, ch / ih) * self.zoom
        return (cw - iw * s) / 2 + self.pan[0], (ch - ih * s) / 2 + self.pan[1], s

    def _to_screen(self, p, g):
        return g[0] + (p[0] + 0.5) * g[2], g[1] + (p[1] + 0.5) * g[2]

    def _to_image(self, sx, sy, g):
        return (sx - g[0]) / g[2] - 0.5, (sy - g[1]) / g[2] - 0.5

    def _fit(self):
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self._render()

    def _wheel(self, event, direction=None):
        d = direction if direction is not None else (1 if event.delta > 0 else -1)
        if self.vol is not None and not (event.state & 0x4):
            self._move_slice(d)
            return
        g = self._geom()
        ux, uy = (event.x - g[0]) / g[2], (event.y - g[1]) / g[2]
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        iw, ih = self.size
        self.zoom = max(0.5, min(40.0, self.zoom * (1.2 if d > 0 else 1 / 1.2)))
        s2 = min(cw / iw, ch / ih) * self.zoom
        self.pan = [event.x - ux * s2 - (cw - iw * s2) / 2, event.y - uy * s2 - (ch - ih * s2) / 2]
        self._render()

    def _pan_start(self, e):
        self.panning = (e.x, e.y, self.pan[0], self.pan[1])

    def _pan_move(self, e):
        if self.panning:
            x0, y0, px, py = self.panning
            self.pan = [px + e.x - x0, py + e.y - y0]
            self._render()

    # ---------------------------------------------------------- mouse editing
    def _hit(self, ex, ey):
        g = self._geom()
        best, best_d = None, self.HIT_RADIUS
        for gi in range(len(self.structs)):
            for j, p in enumerate(self._lms(gi)):
                if p is None:
                    continue
                sx, sy = self._to_screen(p, g)
                d = ((sx - ex) ** 2 + (sy - ey) ** 2) ** 0.5
                if d <= best_d:
                    best, best_d = (gi, j), d
        return best

    def _inside(self, x, y):
        w, h = self.size
        return -0.5 <= x < w - 0.5 and -0.5 <= y < h - 0.5

    def _press(self, e):
        if self.gray is None:
            return
        hit = self._hit(e.x, e.y)
        if hit:  # may become a drag (moved), a selection, or a placement next to an existing point
            gi, j = hit
            self.drag = [gi, j, False, e.x, e.y, self._lms(gi)[j]]
            return
        x, y = self._to_image(e.x, e.y, self._geom())
        if self._inside(x, y):
            self._place(*self.active, (x, y))

    def _motion(self, e):
        if not self.drag:
            return
        gi, j, moved, x0, y0, old = self.drag
        if not moved and (e.x - x0) ** 2 + (e.y - y0) ** 2 < 16:
            return
        if not moved:
            self.history.append((self.key, gi, j, old))
            self.drag[2] = True
        x, y = self._to_image(e.x, e.y, self._geom())
        w, h = self.size
        self._lms(gi)[j] = [round(float(min(max(x, -0.5), w - 0.5)), 2), round(float(min(max(y, -0.5), h - 0.5)), 2)]
        self.active = (gi, j)
        self._render()

    def _release(self, e):
        if not self.drag:
            return
        gi, j, moved, x0, y0, _ = self.drag
        self.drag = None
        if moved:
            self._commit()
        elif self._lms(*self.active)[self.active[1]] is None:  # click next to an existing point -> place active
            x, y = self._to_image(x0, y0, self._geom())
            if self._inside(x, y):
                self._place(*self.active, (x, y))
        else:                                                  # plain click on a point -> select it
            self._set_active((gi, j))

    # ---------------------------------------------------------- rendering
    def _marker(self, c, sx, sy, kind, col, label, active):
        if kind == "star":
            c.create_polygon(*star_polygon(sx, sy, 9), fill=col, outline="#000000")
        else:
            c.create_oval(sx - 5, sy - 5, sx + 5, sy + 5, fill=col, outline="#000000")
        if active:
            c.create_oval(sx - 13, sy - 13, sx + 13, sy + 13, outline="#ffe14d", width=3)
        c.create_text(sx + 11, sy - 11, text=str(label), fill="#ffffff", font=("TkDefaultFont", 8, "bold"))

    def _render(self):
        c = self.canvas
        c.delete("all")
        if self.gray is None:
            return
        cw, ch = max(1, c.winfo_width()), max(1, c.winfo_height())
        iw, ih = self.size
        g = self._geom()
        ox, oy, s = g
        x0, x1 = max(0, int(np.floor(-ox / s))), min(iw, int(np.ceil((cw - ox) / s)))
        y0, y1 = max(0, int(np.floor(-oy / s))), min(ih, int(np.ceil((ch - oy) / s)))
        if x1 > x0 and y1 > y0:
            crop = self._pil.crop((x0, y0, x1, y1))
            dw, dh = max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s))
            crop = crop.resize((dw, dh), Image.NEAREST if s >= 3 else Image.BILINEAR)
            self.photo = ImageTk.PhotoImage(crop)
            c.create_image(ox + x0 * s, oy + y0 * s, image=self.photo, anchor="nw")
        for gi, st in enumerate(self.structs):
            lms = self._lms(gi)
            if not any(p is not None for p in lms):
                continue
            col, m = st["color"], st["verts_per_segment"]
            if st.get("strokes"):
                for ch in st["strokes"]:
                    for a, b in zip(ch[:-1], ch[1:]):
                        if lms[a] is not None and lms[b] is not None:
                            done = all(p is not None for p in lms)
                            c.create_line(*self._to_screen(lms[a], g), *self._to_screen(lms[b], g), fill=col, width=2,
                                          dash=() if done else (4, 3))
            elif all(p is not None for p in lms):
                mesh = build_mesh(lms, m, st["closed"], self.size)
                flat = [v for p in mesh for v in self._to_screen(p, g)]
                if st["closed"]:
                    if st.get("fill"):
                        c.create_polygon(*flat, fill=col, stipple="gray25", outline=col, width=2)
                    else:
                        c.create_polygon(*flat, fill="", outline=col, width=2)
                elif len(flat) >= 4:
                    c.create_line(*flat, fill=col, width=2)
                if m > 1:
                    for k in range(0, len(mesh)):
                        if k % m:
                            c.create_oval(flat[2 * k] - 1.5, flat[2 * k + 1] - 1.5, flat[2 * k] + 1.5, flat[2 * k + 1] + 1.5,
                                          fill=col, outline="")
            else:
                for j in range(len(lms) - 1):
                    if lms[j] is not None and lms[j + 1] is not None:
                        c.create_line(*self._to_screen(lms[j], g), *self._to_screen(lms[j + 1], g),
                                      fill=col, width=2, dash=(4, 3))
        rec = self._rec()
        if self.tri is not None and self.show_tri.get() and is_complete(rec, self.schema):
            P = flat_landmarks(rec, self.schema)
            flipped = signed_areas(P, self.tri) < 0
            for f, bad in zip(self.tri, flipped):
                flat = [v for q in P[f] for v in self._to_screen(q, g)]
                if bad:
                    c.create_polygon(*flat, fill="#ff3b3b", stipple="gray50", outline="#ff3b3b", width=1)
                else:
                    c.create_polygon(*flat, fill="", outline="#8be9fd", width=1)
        for k, (gi, j) in enumerate(self.order):
            p = self._lms(gi)[j]
            if p is not None:
                sx, sy = self._to_screen(p, g)
                self._marker(c, sx, sy, self.structs[gi]["points"][j]["kind"], self.structs[gi]["color"],
                             k + 1, (gi, j) == self.active)

    # ---------------------------------------------------------- side panel
    def _minimap_xy(self, p):
        tw, th = self.schema["template_size"]
        sc = min((self.MAP_W - 16) / tw, (self.MAP_H - 16) / th)
        return (self.MAP_W - tw * sc) / 2 + p[0] * sc, (self.MAP_H - th * sc) / 2 + p[1] * sc

    def _draw_minimap(self):
        c = self.minimap
        c.delete("all")
        if not self.schema["has_template"]:
            c.create_text(self.MAP_W / 2, self.MAP_H / 2, text="(no 'xy' template in schema)", fill="#888")
            return
        axis = self.schema.get("symmetry_axis_y")
        if axis is not None:
            x0, y = self._minimap_xy((0, axis))
            c.create_line(6, y, self.MAP_W - 6, y, fill="#3a4a5c", dash=(2, 4))
        if self.tri is not None:
            Pt = landmark_points(self.schema)
            for f in self.tri:
                c.create_polygon(*[v for q in Pt[f] for v in self._minimap_xy(q)], fill="", outline="#26303c")
        for gi, st in enumerate(self.structs):
            xy = [self._minimap_xy(p["xy"]) for p in st["points"]]
            for ch in group_chains(st):
                pts = [xy[i] for i in ch] + ([xy[ch[0]]] if st["closed"] else [])
                if len(pts) >= 2:
                    c.create_line(*[v for q in pts for v in q], fill=st["color"], width=2 if gi == self.active[0] else 1)
        for gi, st in enumerate(self.structs):
            lms = self._lms(gi)
            for j, p in enumerate(st["points"]):
                x, y = self._minimap_xy(p["xy"])
                fill = st["color"] if lms[j] is not None else "#101318"
                if p["kind"] == "star":
                    c.create_polygon(*star_polygon(x, y, 6), fill=fill, outline=st["color"])
                else:
                    c.create_oval(x - 3.5, y - 3.5, x + 3.5, y + 3.5, fill=fill, outline=st["color"])
        gi, j = self.active
        x, y = self._minimap_xy(self.structs[gi]["points"][j]["xy"])
        c.create_oval(x - 10, y - 10, x + 10, y + 10, outline="#ffe14d", width=3)

    def _minimap_click(self, e):
        if not self.schema["has_template"]:
            return
        best, best_d = None, 14
        for gi, st in enumerate(self.structs):
            for j, p in enumerate(st["points"]):
                x, y = self._minimap_xy(p["xy"])
                d = ((x - e.x) ** 2 + (y - e.y) ** 2) ** 0.5
                if d <= best_d:
                    best, best_d = (gi, j), d
        if best:
            self._set_active(best)

    def _refresh_panel(self, message=""):
        samples = self.data["samples"]
        total = len(self.order)
        placed = sum(p is not None for gi in range(len(self.structs)) for p in self._lms(gi))
        self.group_box.configure(values=[
            f"{k + 1}. {self.structs[i]['name']}  [{sum(p is not None for p in self._lms(i))}/{n_points(self.structs[i])}]"
            for k, i in enumerate(self.group_seq)])
        gi, j = self.active
        self.group_box.current(self.group_seq.index(gi))
        s = self.structs[gi]
        col = s["color"]
        lum = 0.299 * int(col[1:3], 16) + 0.587 * int(col[3:5], 16) + 0.114 * int(col[5:7], 16)
        self.swatch.configure(text=f"■ group {self.group_seq.index(gi) + 1}/{len(self.group_seq)}: {s['name']}",
                              background=col, foreground="#000000" if lum > 140 else "#ffffff")
        kind = "★ star" if s["points"][j]["kind"] == "star" else "● dot"
        done = self._lms(gi)[j] is not None
        self.hint.configure(text=f"{'Selected' if done else 'Next'}: {kind} {j + 1}/{n_points(s)} of “{s['name']}” "
                                 f"(#{self.order.index(self.active) + 1} of {total})"
                                 + ("  — already placed, click the image to move it" if done else ""))
        self._draw_minimap()
        self._list_keys = sorted(samples)
        self.sample_list.delete(0, "end")
        for k in self._list_keys:
            self.sample_list.insert("end", ("✓ " if is_complete(samples[k], self.schema) else "… ") + k)
        if self.files:
            mark = "✓ " if is_complete(self._rec(), self.schema) else ""
            self.file_text.configure(text=f"{mark}{self.file_pos + 1}/{len(self.files)}  {self.key}   ({placed}/{total} points)")
        if self.tri is not None and is_complete(self._rec(), self.schema):
            nflip = int((signed_areas(flat_landmarks(self._rec(), self.schema), self.tri) < 0).sum())
            message = (message + " " if message else "") + (
                f"Triangulation: {len(self.tri)} triangles, {nflip} flipped" + (" (shown red)" if nflip else " ✓"))
        n_done = sum(is_complete(r, self.schema) for r in samples.values())
        V = sum(n_verts(s) for s in self.structs)
        self.status.configure(text=(message + "\n" if message else "") + f"{n_done} complete / {len(samples)} started · V = {V} vertices")


def launch(folder=None, annotations=None, out=None, schema=None, faces_in_topology=False):
    root = tk.Tk()
    if folder is None:
        folder = filedialog.askdirectory(title="Choose image folder", parent=root)
    if not folder:
        root.destroy()
        return None, None
    folder = Path(folder).expanduser().resolve()
    save_path = Path(annotations).expanduser().resolve() if annotations else folder / "unet_annotations.json"
    out_dir = Path(out).expanduser().resolve() if out else folder / "unet_data"
    app = UNetAnnotator(root, folder, save_path, out_dir, load_schema(schema), faces_in_topology)
    root.mainloop()
    return root, app


def main():
    ap = argparse.ArgumentParser(description="Annotate landmarks (dots and stars) to create UNet training data.")
    ap.add_argument("folder", nargs="?", type=Path, help="Folder with images (.png/.jpg/.tif/...) or .nii/.nii.gz")
    ap.add_argument("--schema", type=Path, help="Landmark schema JSON (default: built-in demo layout, see unet_schema.json)")
    ap.add_argument("--annotations", type=Path, help="Annotation JSON (default: <folder>/unet_annotations.json)")
    ap.add_argument("--out", type=Path, help="Output dataset folder for train.py (default: <folder>/unet_data)")
    ap.add_argument("--faces-in-topology", action="store_true",
                    help="also write the triangles into topology.json (enables UNet's flip loss and triangle edges, "
                         "but train.py then rasterizes the segmentation labels from the triangles; default: only "
                         "triangulation.json is written)")
    ap.add_argument("--dump-schema", type=Path, help="Write the built-in schema to this JSON file and exit")
    a = ap.parse_args()
    if a.dump_schema:
        a.dump_schema.write_text(schema_to_text(load_schema()), encoding="utf-8")
        print("wrote", a.dump_schema)
        return
    launch(a.folder, a.annotations, a.out, a.schema, a.faces_in_topology)


if __name__ == "__main__":
    main()
