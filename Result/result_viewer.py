r"""
result_viewer.py - browse the UNet mesh predictions on the test images.

Put this file in the Result folder of the project and run it from PyCharm (right click -> Run). No arguments.
All default paths are relative to the BrainNet folder (the parent of the Result folder), so the project can live anywhere.

For every image in TEST_DIR that has a predicted mesh, the window shows the image with the mesh on top.
  * Structures : tick the structures you want to see (Brain Outline = everything, Brain Boundary, Cavum Septum
                 Pellucidum, Cerebellum, Thalami - see STRUCTURES below), or type point numbers.
                 A structure shows its points and the triangles inside it. "only" shows a single structure
                 and zooms to it.
  * Numbers    : every point and every triangle (face) can be numbered. Purple outline points that belong
                 to no triangle are removed and the remaining points are renumbered (the info line of a
                 point also gives its row in the .npy file).
  * Faces      : the triangles of triangulation.json (Delaunay triangulation of the template landmarks).
                 Triangles that are folded over in the prediction are drawn in red.
  * Mouse      : wheel = zoom, left drag = pan, hover = info, left click = pin a point / face
                 (its neighbours and faces are listed and highlighted), right click = unpin.
  * Keys       : n / p = next / previous image, f = fit image, z = zoom to selection, Esc = unpin.

Needs only numpy and Pillow (the same as the annotator).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = HERE.parent         # the BrainNet folder (this file lives in BrainNet\Result)

# ======================================================================================================
# SETTINGS - edit these, then run the file
# Paths are relative to ROOT by default; you can also write any other path, e.g. r"E:\data\Test".
# ======================================================================================================
TEST_DIR = ROOT / "Test"                                   # the jpg images
RUN_DIR = ROOT / "Result" / "exp1" / "test_folder"         # output folder of evaluate_test_folder.py
PRED_DIR = None            # folder with <image name>.npy meshes; None -> RUN_DIR\pred_meshes
                           # (Result\exp1\predictions, written by predict.py, works too)
RESULTS_CSV = None         # None -> RUN_DIR\test_folder_results.csv (optional: only for the info line / sorting)
TOPOLOGY = ROOT / "Data" / "FETAL_PLANES_ZENODO" / "unet_data_fixed" / "topology.json"
TRIANGULATION = None       # None -> triangulation.json in the same folder as TOPOLOGY

HIDE_UNCONNECTED_OUTLINE_POINTS = True   # remove the purple (Brain outline) points that are a corner of no triangle;
                                         # the remaining points are renumbered 0, 1, 2, ... in their original order
OUTLINE_GROUP = "Brain outline"          # name of the purple group in topology.json
INDEX_BASE = 0             # first number shown: 0 or 1 (applies to points and faces)
WINDOW_SIZE = "1500x900"

# The "Structures" list. One entry per structure: (name, points)
#   points = None         all points
#   points = "outline"    the purple points (the group OUTLINE_GROUP)
#   points = [...]        point numbers and (first, last) ranges. They are written with the numbers of the picture
#                         for INDEX_BASE = 0 and HIDE_UNCONNECTED_OUTLINE_POINTS = True (points 0 ... 45).
# The triangles of a structure are the triangles whose three corners all belong to it.
STRUCTURES = [
    ("Brain Outline", None),
    ("Brain Boundary", "outline"),
    ("Cavum Septum Pellucidum", [(15, 21)]),
    ("Cerebellum", [24, 25, 26, 27, 28, 32, 34, 38, 40, 41, 42]),
    ("Thalami", [(23, 29)]),
]
START_STRUCTURES = ["Brain Outline"]      # ticked when the window opens (ticked structures are added together)

# start values of the display options (all can be changed in the window)
START_VERTEX_NUMBERS = True
START_FACE_NUMBERS = True
START_SHOW_FACES = True
START_FILL_FACES = True
START_SHOW_EDGES = True
START_SHOW_INTERP = True   # the small in-between vertices on the curves (only if they are not removed above)
# ======================================================================================================

import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageTk

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import tkinter.font as tkfont

RES = getattr(Image, "Resampling", Image)
TRANSFORM = getattr(Image, "Transform", Image)

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SS = 2                                    # supersampling factor of the overlay (smooth lines)
BG_COLOR = (16, 19, 24)
FONT_CANDIDATES = ("arialbd.ttf", "arial.ttf", "segoeuib.ttf", "segoeui.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf")

# same colours as the annotator (unet_schema.json); unknown names get a colour from the fallback list
GROUP_COLORS = {
    "Brain outline": "#c27bff", "Left short line": "#e0e0e0", "Left upper arc": "#ff8a3d",
    "Left lower arc": "#ffc83d", "Center structure": "#37d67a", "Right bracket": "#48a7ff",
    "Right inner arc": "#b6e32e", "Right strip line": "#00d4ff",
}
FALLBACK_COLORS = ["#ff5656", "#37d67a", "#48a7ff", "#ffc83d", "#c27bff", "#ff8a3d", "#00d4ff", "#b6e32e"]

FACE_FILL = (70, 150, 255)
FACE_LINE = (215, 232, 255)
FACE_FOLDED = (255, 60, 60)
FACE_PINNED = (255, 225, 60)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------------------------------------ topology
class Topology:
    """Vertex groups, edge list and triangles of the mesh (read from topology.json / triangulation.json)."""

    def __init__(self, topology_path, triangulation_path=None, hide_unconnected=False, outline_group="Brain outline"):
        topo = json.loads(Path(topology_path).read_text(encoding="utf-8"))
        groups = topo.get("groups") or []
        ends = [int(g["vertex_range"][1]) for g in groups]
        n = max(ends + [len(topo.get("vertex_kinds") or []), len(topo.get("vertex_labels") or [])])
        if n == 0:
            raise ValueError("topology.json has no vertices")
        self.n = n
        if not groups:
            groups = [{"name": "all vertices", "vertex_range": [0, n]}]
        self.group_names = [g["name"] for g in groups]
        self.group_ranges = [(int(g["vertex_range"][0]), int(g["vertex_range"][1])) for g in groups]
        self.group_colors = [hex_rgb(GROUP_COLORS.get(nm, FALLBACK_COLORS[i % len(FALLBACK_COLORS)]))
                             for i, nm in enumerate(self.group_names)]
        self.vertex_group = np.full(n, -1, int)
        for gi, (a, b) in enumerate(self.group_ranges):
            self.vertex_group[a:b] = gi
        kinds = list(topo.get("vertex_kinds") or [])
        self.kinds = (kinds + ["dot"] * n)[:n]
        self.is_interp = np.array([k == "interp" for k in self.kinds])
        self.edges = np.asarray(topo.get("edges") or [], int).reshape(-1, 2)

        faces = topo.get("faces")
        self.faces_source = "topology.json"
        if not faces and triangulation_path and Path(triangulation_path).is_file():
            faces = json.loads(Path(triangulation_path).read_text(encoding="utf-8")).get("faces")
            self.faces_source = Path(triangulation_path).name
        self.faces = np.asarray(faces or [], int).reshape(-1, 3)
        if len(self.faces) == 0:
            self.faces_source = None
        elif self.faces.min() < 0 or self.faces.max() >= n:
            raise ValueError("a face refers to a vertex that does not exist (wrong triangulation.json?)")

        # The outline points that are a corner of no triangle are the 'in-between' points. The others are numbered
        # 0, 1, 2, ... (point_number); optionally the in-between points are dropped from the display altogether.
        self.n_file = n                                     # number of rows of the predicted .npy files
        landmark = np.ones(n, bool)
        if len(self.faces):
            used = np.zeros(n, bool)
            used[self.faces.ravel()] = True
            outline = [gi for gi, nm in enumerate(self.group_names) if nm == outline_group]
            landmark = ~(np.isin(self.vertex_group, outline) & ~used)
        number = np.where(landmark, np.cumsum(landmark) - 1, -1)
        keep = landmark if hide_unconnected else np.ones(n, bool)
        self.orig_index = np.nonzero(keep)[0]               # new number -> row in the .npy file
        self.point_number = number[keep]                    # number among the numbered points, -1 for in-between points
        if not keep.all():
            self._reduce(keep)

        self.neighbors = [[] for _ in range(self.n)]
        for a, b in self.edges:
            self.neighbors[a].append(int(b))
            self.neighbors[b].append(int(a))
        self.vertex_faces = [[] for _ in range(self.n)]
        for fi, f in enumerate(self.faces):
            for v in f:
                self.vertex_faces[int(v)].append(fi)

    def _reduce(self, keep):
        """Remove the vertices where keep is False. An edge a - v - b through a removed vertex becomes a - b."""
        n_old = len(keep)
        new_of = np.full(n_old, -1, int)
        new_of[keep] = np.arange(int(keep.sum()))
        adj = [set() for _ in range(n_old)]
        for a, b in self.edges:
            adj[a].add(int(b))
            adj[b].add(int(a))
        for v in np.nonzero(~keep)[0]:
            nb = sorted(adj[v])
            for a in nb:
                adj[a].discard(v)
            for i, a in enumerate(nb):
                for b in nb[i + 1:]:
                    adj[a].add(b)
                    adj[b].add(a)
            adj[v] = set()
        edges = sorted({(int(new_of[a]), int(new_of[b])) for a in range(n_old) if keep[a] for b in adj[a] if keep[b] and a < b})
        self.edges = np.asarray(edges, int).reshape(-1, 2)
        self.faces = new_of[self.faces]
        self.vertex_group = self.vertex_group[keep]
        self.kinds = [k for k, flag in zip(self.kinds, keep) if flag]
        self.is_interp = self.is_interp[keep]
        ranges = []
        for gi in range(len(self.group_names)):
            idx = np.nonzero(self.vertex_group == gi)[0]
            ranges.append((int(idx.min()), int(idx.max()) + 1) if len(idx) else (0, 0))
        self.group_ranges = ranges
        self.n = int(keep.sum())


def signed_areas(P, faces):
    if len(faces) == 0:
        return np.zeros(0)
    a, b, c = P[faces[:, 0]], P[faces[:, 1]], P[faces[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def folded_faces(areas):
    """A face is folded when its orientation differs from the majority of the faces.
    (In the original template all faces have the same orientation; a mirrored image flips all of them.)"""
    if len(areas) == 0:
        return np.zeros(0, bool)
    majority = 1.0 if (areas > 0).sum() >= (areas < 0).sum() else -1.0
    return areas * majority < -0.5


# ------------------------------------------------------------------------------------------ files
def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


@dataclass
class Item:
    name: str
    image_path: Path
    mesh_path: Path
    info: dict = field(default_factory=dict)

    def number(self, key):
        try:
            return float(self.info.get(key, ""))
        except (TypeError, ValueError):
            return None

    @property
    def review(self):
        return str(self.info.get("review", "")).strip().lower() == "true"


def load_results(csv_path):
    rows = {}
    if csv_path and Path(csv_path).is_file():
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                key = (r.get("file") or r.get("image") or "").strip()
                if key:
                    rows[key.lower()] = r
                    rows[Path(key).stem.lower()] = r
    return rows


def find_items(test_dir, pred_dir, results):
    meshes = {p.stem.lower(): p for p in Path(pred_dir).glob("*.npy")}
    items, missing = [], []
    for p in sorted(Path(test_dir).iterdir(), key=lambda q: natural_key(q.name)):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXT):
            continue
        m = meshes.get(p.stem.lower())
        if m is None:
            missing.append(p.name)
            continue
        items.append(Item(p.name, p, m, results.get(p.name.lower()) or results.get(p.stem.lower()) or {}))
    return items, missing


# ------------------------------------------------------------------------------------------ drawing
class View:
    """Screen position = (image position + 0.5 - origin) * scale; image pixel (i, j) is the square [i, i+1) x [j, j+1)
    and the mesh coordinates refer to the pixel centres (as everywhere in this project)."""

    def __init__(self):
        self.scale, self.ox, self.oy = 1.0, 0.0, 0.0

    def to_screen(self, P):
        P = np.asarray(P, float)
        return np.stack([(P[..., 0] + 0.5 - self.ox) * self.scale, (P[..., 1] + 0.5 - self.oy) * self.scale], -1)

    def to_image(self, sx, sy):
        return sx / self.scale + self.ox - 0.5, sy / self.scale + self.oy - 0.5

    def fit_box(self, x0, y0, x1, y1, W, H, pad=0.10, max_scale=40.0, min_extent=24.0):
        """Fit a box given in image coordinates (pixel centres) into a W x H canvas."""
        x0, x1, y0, y1 = x0 + 0.5, x1 + 0.5, y0 + 0.5, y1 + 0.5
        bw, bh = max(x1 - x0, min_extent), max(y1 - y0, min_extent)
        s = min(W / (bw * (1 + 2 * pad)), H / (bh * (1 + 2 * pad)), max_scale)
        self.scale = s
        self.ox = (x0 + x1) / 2 - W / (2 * s)
        self.oy = (y0 + y1) / 2 - H / (2 * s)

    def zoom_at(self, sx, sy, factor, min_scale=0.05, max_scale=60.0):
        ux, uy = sx / self.scale + self.ox, sy / self.scale + self.oy
        self.scale = min(max(self.scale * factor, min_scale), max_scale)
        self.ox, self.oy = ux - sx / self.scale, uy - sy / self.scale


@dataclass
class Options:
    show_image: bool = True
    brightness: float = 1.0
    show_vertices: bool = True
    show_interp: bool = True
    show_edges: bool = True
    show_faces: bool = True
    fill_faces: bool = True
    face_alpha: float = 0.25
    vertex_numbers: bool = True
    face_numbers: bool = True
    label_size: int = 13
    point_size: float = 5.0
    face_rule: str = "all"          # a face is shown when 'all' or 'any' of its vertices are selected
    highlight_folded: bool = True
    declutter: bool = True          # do not draw a number on top of another number
    index_base: int = 0


class Fonts:
    _cache = {}

    @classmethod
    def get(cls, size):
        size = int(size)
        if size not in cls._cache:
            font = None
            for name in FONT_CANDIDATES:
                try:
                    font = ImageFont.truetype(name, size)
                    break
                except OSError:
                    continue
            if font is None:
                try:
                    font = ImageFont.load_default(size=size)
                except TypeError:
                    font = ImageFont.load_default()
            cls._cache[size] = font
        return cls._cache[size]


def star_points(cx, cy, R):
    pts = []
    for k in range(10):
        r = R if k % 2 == 0 else R * 0.45
        a = -math.pi / 2 + k * math.pi / 5
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def draw_ring(img, cx, cy, radius, color, width=1.8, scale=4):
    """Anti-aliased circle (dark halo + coloured line) around (cx, cy), given in ImageDraw coordinates."""
    pad = int(math.ceil(radius + width + 3))
    ox, oy = int(math.floor(cx)) - pad, int(math.floor(cy)) - pad
    size = 2 * pad
    patch = Image.new("RGBA", (size * scale, size * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    c = ((cx + 0.5 - ox) * scale - 0.5, (cy + 0.5 - oy) * scale - 0.5)

    def ring(r_out, w, col):
        d.ellipse([c[0] - r_out * scale, c[1] - r_out * scale, c[0] + r_out * scale, c[1] + r_out * scale],
                  outline=col + (255,), width=max(1, int(round(w * scale))))

    ring(radius + width / 2 + 1.2, width + 2.4, (0, 0, 0))      # dark edge, so the circle is visible on any background
    ring(radius + width / 2, width, color)
    patch = patch.resize((size, size), RES.BOX)
    img.paste(patch.convert("RGB"), (ox, oy), patch.getchannel("A"))


def visible_faces(topo, sel, rule):
    if len(topo.faces) == 0:
        return np.zeros(0, bool)
    s = sel[topo.faces]
    return s.all(1) if rule == "all" else s.any(1)


def glyph_mask(topo, sel, opt):
    if not opt.show_vertices:
        return np.zeros(topo.n, bool)
    return sel & (~topo.is_interp | opt.show_interp)


def render_scene(base, verts, topo, view, opt, sel, W, H, pinned=None, folded=None, ss=SS):
    """Draw background + overlay. Returns (RGB PIL image, stats dict). base may be None.
    ss = supersampling factor of the overlay (1 = fast, used while dragging)."""
    # ---- background
    if opt.show_image and base is not None:
        s = view.scale
        resample = RES.NEAREST if s >= 6 else (RES.BICUBIC if s < 1 else RES.BILINEAR)
        bg = base.transform((W, H), TRANSFORM.AFFINE, (1 / s, 0, view.ox, 0, 1 / s, view.oy), resample=resample)
        if abs(opt.brightness - 1.0) > 1e-3:
            bg = ImageEnhance.Brightness(bg).enhance(opt.brightness)
    else:
        bg = Image.new("RGB", (W, H), BG_COLOR)

    stats = {"hidden_labels": 0, "faces": 0, "vertices": 0}
    P = view.to_screen(verts)
    vertex_group = topo.vertex_group
    ov = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    Q = P * ss - 0.5          # ImageDraw puts pixel centres at integer coordinates, Image.transform at +0.5

    fvis = visible_faces(topo, sel, opt.face_rule)
    pinned_faces = set()
    if pinned is not None:
        pinned_faces = {pinned[1]} if pinned[0] == "f" else set(topo.vertex_faces[pinned[1]])
    folded = np.zeros(len(topo.faces), bool) if folded is None else folded

    # ---- faces
    alpha = int(round(255 * opt.face_alpha))
    for fi in np.nonzero(fvis)[0]:
        tri = [tuple(Q[v]) for v in topo.faces[fi]]
        is_pin = fi in pinned_faces
        is_fold = opt.highlight_folded and folded[fi]
        base_col = FACE_PINNED if is_pin else (FACE_FOLDED if is_fold else FACE_FILL)
        if opt.fill_faces:
            a = max(alpha, 110) if is_pin else (max(alpha, 90) if is_fold else alpha)
            d.polygon(tri, fill=base_col + (a,))
        if opt.show_faces:
            line_col = FACE_PINNED if is_pin else (FACE_FOLDED if is_fold else FACE_LINE)
            d.line(tri + [tri[0]], fill=line_col + (255,), width=max(1, int(round(ss * (1.8 if (is_pin or is_fold) else 1.1)))))
    stats["faces"] = int(fvis.sum())

    # ---- edges
    if opt.show_edges and len(topo.edges):
        ok = sel[topo.edges[:, 0]] & sel[topo.edges[:, 1]]
        for a, b in topo.edges[ok]:
            col = topo.group_colors[vertex_group[a]] if vertex_group[a] >= 0 else (200, 200, 200)
            d.line([tuple(Q[a]), tuple(Q[b])], fill=col + (255,), width=int(round(2.2 * ss)))

    # ---- vertices (interpolated ones first, stars on top)
    gm = glyph_mask(topo, sel, opt)
    stats["vertices"] = int(gm.sum())
    r = opt.point_size * ss
    order = sorted(np.nonzero(gm)[0], key=lambda v: {"interp": 0, "dot": 1}.get(topo.kinds[v], 2))
    for v in order:
        x, y = Q[v]
        col = topo.group_colors[vertex_group[v]] if vertex_group[v] >= 0 else (200, 200, 200)
        kind = topo.kinds[v]
        if kind == "star":
            pts = star_points(x, y, r * 1.9)
            d.polygon(pts, fill=col + (255,))
            d.line(pts + [pts[0]], fill=(0, 0, 0, 255), width=ss)
        elif kind == "interp":
            rr = r * 0.6
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col + (255,), outline=(0, 0, 0, 255), width=max(1, ss // 2))
        else:
            d.ellipse([x - r, y - r, x + r, y + r], fill=col + (255,), outline=(0, 0, 0, 255), width=ss)
    if pinned is not None and pinned[0] == "v" and sel[pinned[1]]:
        x, y = Q[pinned[1]]
        rr = r * 2.4 + 3 * ss
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=(255, 255, 255, 255), width=2 * ss)

    ov = ov.resize((W, H), RES.BOX)
    out = bg.convert("RGBA")
    out.alpha_composite(ov)
    out = out.convert("RGB")

    # ---- numbers (drawn at normal resolution, thin black outline for readability)
    if opt.vertex_numbers or opt.face_numbers:
        td = ImageDraw.Draw(out)
        font = Fonts.get(opt.label_size)
        placed = []

        def put(text, xy, anchor, fill, force=False, ring=False):
            box = td.textbbox(xy, text, font=font, anchor=anchor, stroke_width=2)
            if ring:                                     # circle around the number: it replaces the box
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                rad = math.hypot(box[2] - box[0], box[3] - box[1]) / 2 + 1.5
                box = (cx - rad - 1, cy - rad - 1, cx + rad + 1, cy + rad + 1)
            if box[2] < 0 or box[3] < 0 or box[0] > W or box[1] > H:
                return
            if opt.declutter and not force:
                for b in placed:
                    if box[0] < b[2] + 1 and box[2] > b[0] - 1 and box[1] < b[3] and box[3] > b[1]:
                        stats["hidden_labels"] += 1
                        return
            placed.append(box)
            if ring:
                draw_ring(out, cx, cy, rad, fill, width=2.4 if force else 1.8)
            td.text(xy, text, font=font, fill=fill, anchor=anchor, stroke_width=2, stroke_fill=(0, 0, 0))

        base = opt.index_base
        pv = pinned[1] if (pinned is not None and pinned[0] == "v") else None
        rs = opt.point_size
        if opt.vertex_numbers:
            vs = [v for v in np.nonzero(gm)[0]]
            vs.sort(key=lambda v: (v != pv, topo.kinds[v] == "interp", v))   # pinned, then landmarks, then in-between
            for v in vs:
                x, y = P[v] - 0.5
                put(str(v + base), (x + rs + 2, y - rs - 1), "lb", (120, 255, 255) if v == pv else (255, 255, 255), force=(v == pv))
        if opt.face_numbers:
            for fi in np.nonzero(fvis)[0]:
                x, y = P[topo.faces[fi]].mean(0) - 0.5
                is_pin = fi in pinned_faces
                put(str(fi + base), (x, y), "mm", FACE_PINNED if is_pin else (255, 205, 80), force=is_pin, ring=True)
    return out, stats


# ------------------------------------------------------------------------------------------ hit testing
def pick_vertex(P, mask, sx, sy, radius):
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return None
    dist = np.hypot(P[idx, 0] - sx, P[idx, 1] - sy)
    k = int(np.argmin(dist))
    return int(idx[k]) if dist[k] <= radius else None


def pick_face(P, faces, fvis, sx, sy):
    hit, best = None, None
    for fi in np.nonzero(fvis)[0]:
        a, b, c = P[faces[fi]]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9:
            continue
        l1 = ((b[1] - c[1]) * (sx - c[0]) + (c[0] - b[0]) * (sy - c[1])) / den
        l2 = ((c[1] - a[1]) * (sx - c[0]) + (a[0] - c[0]) * (sy - c[1])) / den
        if l1 >= 0 and l2 >= 0 and 1 - l1 - l2 >= 0:
            area = abs(den)
            if best is None or area < best:
                hit, best = int(fi), area
    return hit


def parse_vertex_list(text, base, n):
    """'3, 10-14 56' -> {3, 10, 11, ...} (numbers as displayed, i.e. including INDEX_BASE). Raises ValueError."""
    out = set()
    text = re.sub(r"\s*-\s*", "-", text)
    for tok in re.split(r"[,;\s]+", text.strip()):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", tok)
        if not m:
            raise ValueError(tok)
        a = int(m.group(1)) - base
        b = int(m.group(2)) - base if m.group(2) else a
        if a > b:
            a, b = b, a
        out.update(v for v in range(a, b + 1) if 0 <= v < n)
    return out


@dataclass
class Structure:
    name: str
    mask: np.ndarray                  # (number of points,) bool

    @property
    def is_all(self):
        return bool(self.mask.all())


def resolve_structures(topo, spec, outline_group):
    """Turn the STRUCTURES setting into boolean masks over the points of the topology. Raises ValueError."""
    valid = set(topo.point_number[topo.point_number >= 0].tolist())
    out = []
    for entry in spec:
        name, pts = entry
        if pts is None:
            mask = np.ones(topo.n, bool)
        elif isinstance(pts, str):
            if pts.lower() != "outline":
                raise ValueError(f"STRUCTURES: '{name}': unknown keyword {pts!r} (use None, \"outline\" or a list of numbers)")
            if outline_group not in topo.group_names:
                raise ValueError(f"STRUCTURES: there is no group called {outline_group!r} in topology.json")
            mask = topo.vertex_group == topo.group_names.index(outline_group)
        else:
            nums = set()
            for item in pts:
                if isinstance(item, (tuple, list)):
                    a, b = int(item[0]), int(item[1])
                    nums.update(range(min(a, b), max(a, b) + 1))
                else:
                    nums.add(int(item))
            bad = sorted(nums - valid)
            if bad:
                raise ValueError(f"STRUCTURES: '{name}' uses point number(s) {bad[:6]} that do not exist "
                                 f"(the points are numbered 0 ... {max(valid)})")
            mask = np.isin(topo.point_number, sorted(nums))
        out.append(Structure(name, mask))
    if not out:
        raise ValueError("STRUCTURES is empty")
    return out


def format_ranges(indices, base=0):
    """[24, 25, 26, 32] -> '24-26, 32'"""
    nums = sorted(int(i) + base for i in indices)
    parts, start, prev = [], None, None
    for v in nums + [None]:
        if start is not None and (v is None or v != prev + 1):
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = None
        if v is not None:
            if start is None:
                start = v
            prev = v
    return ", ".join(parts) if parts else "none"


# ------------------------------------------------------------------------------------------ application
class App:
    def __init__(self, root, topo, items, n_missing=0, structs=None):
        self.root, self.topo, self.items = root, topo, items
        self.structs = structs or resolve_structures(topo, STRUCTURES, OUTLINE_GROUP)
        self.n_missing = n_missing
        self.view = View()
        self.base = None
        self.verts = None
        self.areas = np.zeros(0)
        self.folded = np.zeros(0, bool)
        self.cur = None
        self.pinned = None
        self.custom = set()
        self.W = self.H = 1
        self.needs_fit = True
        self.photo = None
        self.last_render = None
        self.last_stats = {}
        self.redraw_job = None
        self.quick = False
        self.settle_job = None
        self.drag = None
        self.fit_target = None             # (x0, y0, x1, y1, pad) of the last 'fit' command; None after a manual zoom / pan
        self.ref_view = None               # (canvas W, H, scale, centre x, centre y) after the last manual zoom / pan
        self.shown = []                    # item indices in the order of the list box
        self.base_idx = INDEX_BASE

        root.title("UNet mesh viewer - test images")
        try:
            w, h = (int(v) for v in WINDOW_SIZE.lower().split("x"))
        except ValueError:
            w, h = 1500, 900
        root.geometry(f"{min(w, root.winfo_screenwidth() - 60)}x{min(h, root.winfo_screenheight() - 100)}+20+20")
        root.minsize(900, 560)
        self.build_ui()
        self.rebuild_list(select_first=True)
        root.bind("<Key>", self.on_key)

    # ---------------------------------------------------------------- UI
    def build_ui(self):
        topo = self.topo
        left = ttk.Frame(self.root, padding=6)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.root, padding=(0, 6, 6, 6))
        right.pack(side="left", fill="both", expand=True)

        # ---- images
        box = ttk.LabelFrame(left, text=f"Images ({len(self.items)})   [!] flagged, N/M = normal/mirrored", padding=4)
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Label(row, text="Sort:").pack(side="left")
        self.sort_var = tk.StringVar(value="Name")
        has_seg = any(i.number("seg_dist_px") is not None for i in self.items)
        cb = ttk.Combobox(row, textvariable=self.sort_var, state="readonly", width=24,
                          values=["Name", "Worst first (seg_dist_px)"] if has_seg else ["Name"])
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: (self.rebuild_list(), self.canvas.focus_set()))
        self.flag_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="only flagged", variable=self.flag_only, command=self.rebuild_list).pack(side="left")
        lf = ttk.Frame(box)
        lf.pack(fill="both", expand=True, pady=(4, 0))
        self.listbox = tk.Listbox(lf, width=34, height=12, exportselection=False, activestyle="none")
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)

        # ---- structures
        sbox = ttk.LabelFrame(left, text="Structures", padding=4)
        sbox.pack(side="bottom", fill="x", pady=(6, 0))
        box.pack(fill="both", expand=True)
        self.struct_vars = []
        start = [st.name in START_STRUCTURES for st in self.structs]
        if not any(start):
            start = [True] * len(self.structs)
        for si, st in enumerate(self.structs):
            r = ttk.Frame(sbox)
            r.pack(fill="x")
            var = tk.BooleanVar(value=start[si])
            self.struct_vars.append(var)
            ttk.Checkbutton(r, text=st.name, variable=var, command=self.on_selection_changed).pack(side="left")
            ttk.Button(r, text="only", width=5, command=lambda k=si: self.only_structure(k)).pack(side="right")
            n_tri = int(st.mask[topo.faces].all(1).sum()) if len(topo.faces) else 0
            ttk.Label(sbox, text=f"{format_ranges(np.nonzero(st.mask)[0], INDEX_BASE)}   ({int(st.mask.sum())} points, {n_tri} triangles)",
                      foreground="#666", wraplength=290).pack(anchor="w", padx=(24, 0), pady=(0, 3))
        r = ttk.Frame(sbox)
        r.pack(fill="x", pady=(4, 0))
        ttk.Button(r, text="All", width=6, command=lambda: self.set_all_structures(True)).pack(side="left")
        ttk.Button(r, text="None", width=6, command=lambda: self.set_all_structures(False)).pack(side="left", padx=4)
        ttk.Button(r, text="Invert", width=6, command=self.invert_structures).pack(side="left")
        r = ttk.Frame(sbox)
        r.pack(fill="x", pady=(6, 0))
        ttk.Label(r, text="Extra points:").pack(side="left")
        self.custom_var = tk.StringVar()
        self.custom_entry = tk.Entry(r, textvariable=self.custom_var, width=18)
        self.custom_entry.pack(side="left", padx=4, fill="x", expand=True)
        self.custom_var.trace_add("write", lambda *a: self.on_custom_changed())
        ttk.Label(sbox, text="e.g.  3, 10-14, 20   (numbers as shown in the picture)", foreground="#666").pack(anchor="w")
        r = ttk.Frame(sbox)
        r.pack(fill="x", pady=(6, 0))
        ttk.Label(r, text="Go to:").pack(side="left")
        self.goto_var = tk.StringVar()
        goto = tk.Entry(r, textvariable=self.goto_var, width=10)
        goto.pack(side="left", padx=4)
        goto.bind("<Return>", lambda e: self.go_to(self.goto_var.get()))
        ttk.Button(r, text="Go", width=4, command=lambda: self.go_to(self.goto_var.get())).pack(side="left")
        ttk.Label(sbox, text="v28 = point 28,  f39 = face 39  (pins it and zooms in)", foreground="#666").pack(anchor="w")

        # ---- header, canvas, options
        self.header = tk.StringVar()
        bold = tkfont.nametofont("TkDefaultFont").copy()
        bold.configure(weight="bold")
        self.header_label = ttk.Label(right, textvariable=self.header, font=bold, wraplength=900)
        self.header_label.pack(anchor="w")
        self.status = tk.StringVar()
        self.pin_text = tk.StringVar(value="Click a point or a face to pin it.")
        self.pin_label = ttk.Label(right, textvariable=self.pin_text, anchor="w", wraplength=900, foreground="#1a5fb4")
        self.pin_label.pack(side="bottom", fill="x")
        self.status_label = ttk.Label(right, textvariable=self.status, anchor="w", wraplength=900)
        self.status_label.pack(side="bottom", fill="x", pady=(4, 0))
        opts = ttk.Frame(right)
        opts.pack(side="bottom", fill="x")
        self.canvas = tk.Canvas(right, background="#101318", highlightthickness=1, highlightbackground="#444",
                                cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, pady=4)         # packed last: gets the remaining space
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        c = self.canvas
        c.bind("<Configure>", self.on_configure)
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", self.on_release)
        c.bind("<Motion>", self.on_motion)
        c.bind("<Leave>", lambda e: (c.delete("hover"), self.status.set("")))
        c.bind("<Button-3>", lambda e: self.set_pin(None))
        c.bind("<MouseWheel>", lambda e: self.on_wheel(e.x, e.y, 1 if e.delta > 0 else -1))
        c.bind("<Button-4>", lambda e: self.on_wheel(e.x, e.y, 1))
        c.bind("<Button-5>", lambda e: self.on_wheel(e.x, e.y, -1))

        self.vars = {}

        def check(parent, key, text, start, available=True):
            v = tk.BooleanVar(value=start and available)
            self.vars[key] = v
            if available:
                ttk.Checkbutton(parent, text=text, variable=v, command=self.request_redraw).pack(side="left", padx=(0, 8))

        r1 = ttk.Frame(opts)
        r1.pack(fill="x")
        check(r1, "show_image", "Image", True)
        check(r1, "show_vertices", "Points", True)
        check(r1, "show_interp", "In-between vertices", START_SHOW_INTERP, available=bool(topo.is_interp.any()))
        check(r1, "show_edges", "Edges", START_SHOW_EDGES)
        check(r1, "show_faces", "Faces", START_SHOW_FACES)
        check(r1, "fill_faces", "Face fill", START_FILL_FACES)
        r1b = ttk.Frame(opts)
        r1b.pack(fill="x")
        check(r1b, "vertex_numbers", "Point numbers (white)", START_VERTEX_NUMBERS)
        check(r1b, "face_numbers", "Face numbers (yellow circles)", START_FACE_NUMBERS)
        check(r1b, "highlight_folded", "Folded faces red", True)
        check(r1b, "declutter", "Hide overlapping numbers", True)

        r2 = ttk.Frame(opts)
        r2.pack(fill="x", pady=(2, 0))
        ttk.Label(r2, text="Show a face if").pack(side="left")
        self.rule_var = tk.StringVar(value="all of its vertices are selected")
        rule = ttk.Combobox(r2, textvariable=self.rule_var, state="readonly", width=32,
                            values=["all of its vertices are selected", "any of its vertices is selected"])
        rule.pack(side="left", padx=(4, 12))
        rule.bind("<<ComboboxSelected>>", lambda e: (self.request_redraw(), self.canvas.focus_set()))
        self.scales = {}

        def scale(key, text, lo, hi, start):
            ttk.Label(r2, text=text).pack(side="left")
            v = tk.DoubleVar(value=start)
            self.scales[key] = v
            ttk.Scale(r2, from_=lo, to=hi, variable=v, length=90, command=lambda x: self.request_redraw()).pack(side="left", padx=(2, 10))

        scale("label_size", "Number size", 8, 30, 13)
        scale("point_size", "Point size", 2, 14, 5)
        r2 = ttk.Frame(opts)
        r2.pack(fill="x", pady=(2, 0))
        scale("face_alpha", "Face fill", 0.0, 0.8, 0.25)
        scale("brightness", "Image brightness", 0.1, 1.5, 1.0)
        ttk.Label(r2, text="wheel = zoom   drag = pan   click = pin   right click = unpin", foreground="#666").pack(side="left", padx=8)

        r3 = ttk.Frame(opts)
        r3.pack(fill="x", pady=(4, 0))
        for text, cmd in (("< Prev (p)", lambda: self.step(-1)), ("Next (n) >", lambda: self.step(1)),
                          ("Fit image (f)", self.fit_image), ("Zoom to selection (z)", self.zoom_selection),
                          ("Save view as PNG...", self.save_png)):
            ttk.Button(r3, text=text, command=cmd).pack(side="left", padx=(0, 6))


    # ---------------------------------------------------------------- options / selection
    def options(self):
        v, s = self.vars, self.scales
        return Options(
            show_image=v["show_image"].get(), brightness=float(s["brightness"].get()),
            show_vertices=v["show_vertices"].get(), show_interp=v["show_interp"].get(),
            show_edges=v["show_edges"].get(), show_faces=v["show_faces"].get(), fill_faces=v["fill_faces"].get(),
            face_alpha=float(s["face_alpha"].get()), vertex_numbers=v["vertex_numbers"].get(),
            face_numbers=v["face_numbers"].get(), label_size=int(round(s["label_size"].get())),
            point_size=float(s["point_size"].get()),
            face_rule="all" if self.rule_var.get().startswith("all") else "any",
            highlight_folded=v["highlight_folded"].get(), declutter=v["declutter"].get(), index_base=self.base_idx)

    def selection(self):
        sel = np.zeros(self.topo.n, bool)
        for st, var in zip(self.structs, self.struct_vars):
            if var.get():
                sel |= st.mask
        for v in self.custom:
            if 0 <= v < self.topo.n:
                sel[v] = True
        return sel

    def on_selection_changed(self):
        self.request_redraw()

    def on_custom_changed(self):
        try:
            self.custom = parse_vertex_list(self.custom_var.get(), self.base_idx, self.topo.n)
            self.custom_entry.configure(background="white")
        except ValueError:
            self.custom_entry.configure(background="#ffc8c8")
            return
        self.request_redraw()

    def set_all_structures(self, value):
        for v in self.struct_vars:
            v.set(value)
        self.request_redraw()

    def invert_structures(self):
        for v in self.struct_vars:
            v.set(not v.get())
        self.request_redraw()

    def only_structure(self, si):
        for i, v in enumerate(self.struct_vars):
            v.set(i == si)
        self.custom_var.set("")
        self.custom = set()
        self.zoom_selection()

    def show_points(self, need):
        """Make sure the given points are visible: tick the smallest structure that contains all of them."""
        need = list(need)

        def size(k):
            return int(self.structs[k].mask.sum())

        cover = [k for k, st in enumerate(self.structs) if st.mask[need].all()]
        if cover:
            self.struct_vars[min(cover, key=size)].set(True)
            return
        for v in need:
            if not self.selection()[v]:
                cand = [k for k, st in enumerate(self.structs) if st.mask[v]]
                if cand:
                    self.struct_vars[min(cand, key=size)].set(True)

    def structures_of(self, points):
        """Names of the structures (except 'all points') that contain all the given points."""
        return [st.name for st in self.structs if not st.is_all and st.mask[list(points)].all()]

    def go_to(self, text):
        """Pin a point ('v28' or '28') or a face ('f39') by its number, tick its structures and zoom to it."""
        m = re.fullmatch(r"\s*([vVfF]?)\s*(\d+)\s*", text or "")
        if self.verts is None:
            return
        if not m:
            self.status.set("Go to: type v<number> for a point or f<number> for a face, e.g. v28 or f39")
            return
        kind = "f" if m.group(1).lower() == "f" else "v"
        i = int(m.group(2)) - self.base_idx
        if not 0 <= i < (len(self.topo.faces) if kind == "f" else self.topo.n):
            self.status.set(f"Go to: there is no {'face' if kind == 'f' else 'point'} {i + self.base_idx}")
            return
        need = [int(v) for v in self.topo.faces[i]] if kind == "f" else [i]
        if not self.selection()[need].all():             # make sure the target is visible
            self.show_points(need)
        P = self.verts[need]
        self.fit(P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max(), 0.6)
        self.set_pin((kind, i))

    # ---------------------------------------------------------------- image list
    def rebuild_list(self, select_first=False):
        keep = self.cur
        idx = [i for i, it in enumerate(self.items) if not (self.flag_only.get() and not it.review)]
        if self.sort_var.get().startswith("Worst"):
            idx.sort(key=lambda i: -(self.items[i].number("seg_dist_px") if self.items[i].number("seg_dist_px") is not None else -1))
        self.shown = idx
        self.listbox.delete(0, "end")
        for i in idx:
            it = self.items[i]
            o = {"normal": "N", "mirrored": "M"}.get(str(it.info.get("orientation", "")).lower(), "?")
            sd = it.number("seg_dist_px")
            self.listbox.insert("end", f"{'[!]' if it.review else '    '} {it.name}   {o}   {'' if sd is None else f'{sd:.1f}'}")
        if keep in idx:
            self.listbox.selection_set(idx.index(keep))
            self.listbox.see(idx.index(keep))
        elif select_first and idx:
            self.listbox.selection_set(0)
            self.load_item(idx[0])
        elif idx and self.cur is None:
            self.listbox.selection_set(0)
            self.load_item(idx[0])

    def on_list_select(self, event=None):
        sel = self.listbox.curselection()
        if sel:
            self.load_item(self.shown[sel[0]])

    def step(self, d):
        if not self.shown or self.cur not in self.shown:
            return
        k = (self.shown.index(self.cur) + d) % len(self.shown)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(k)
        self.listbox.see(k)
        self.load_item(self.shown[k])

    def load_item(self, i):
        item = self.items[i]
        try:
            img = Image.open(item.image_path)
            img.load()
            img = img.convert("RGB")
            verts = np.load(item.mesh_path).astype(np.float64)
            if verts.shape != (self.topo.n_file, 2):
                raise ValueError(f"mesh has shape {verts.shape}, expected ({self.topo.n_file}, 2): "
                                 "topology.json does not belong to this model")
            verts = verts[self.topo.orig_index]                 # drop the removed points
        except Exception as e:                                             # noqa: BLE001 - show any problem to the user
            messagebox.showerror("Cannot load", f"{item.name}\n\n{e}")
            return
        self.base, self.verts, self.cur = img, verts, i
        self.areas = signed_areas(verts, self.topo.faces)
        self.folded = folded_faces(self.areas)
        self.pinned = None
        self.pin_text.set("Click a point or a face to pin it.")
        self.update_header()
        self.needs_fit = True
        self.apply_default_view()
        self.request_redraw()

    def update_header(self):
        it, r = self.items[self.cur], self.items[self.cur].info
        parts = [it.name, f"{self.base.width} x {self.base.height} px"]
        if r.get("orientation"):
            p = it.number("p_mirrored")
            parts.append(f"orientation: {r['orientation']}" + (f" (p_mirrored {p:.3f})" if p is not None else ""))
        for key, label in (("seg_dist_px", "seg_dist"), ("mve_px", "error")):
            if it.number(key) is not None:
                parts.append(f"{label} {it.number(key):.1f} px")
        if it.review:
            parts.append("FLAGGED FOR REVIEW")
        if len(self.folded):
            n = int(self.folded.sum())
            ids = ", ".join(str(f + self.base_idx) for f in np.nonzero(self.folded)[0][:12])
            parts.append(f"folded faces: {n}" + (f" ({ids}{', ...' if n > 12 else ''})" if n else ""))
        self.header.set("   |   ".join(parts))

    # ---------------------------------------------------------------- view
    def on_configure(self, e):
        old_w, old_h = self.W, self.H
        self.W, self.H = max(e.width, 2), max(e.height, 2)
        self.header_label.configure(wraplength=max(e.width - 10, 200))
        self.pin_label.configure(wraplength=max(e.width - 10, 200))
        self.status_label.configure(wraplength=max(e.width - 10, 200))
        if self.needs_fit and self.W > 50:
            self.apply_default_view()
        elif self.base is not None and old_w > 50 and (old_w, old_h) != (self.W, self.H):
            self.follow_resize()
        self.request_redraw()

    def follow_resize(self):
        """The window (canvas) got bigger or smaller, e.g. maximized: the picture is scaled with it.
        Always computed from the state after the last user action, so intermediate sizes do not matter."""
        v = self.view
        if self.fit_target is not None:                     # last action was a 'fit': fit again to the new size
            x0, y0, x1, y1, pad = self.fit_target
            v.fit_box(x0, y0, x1, y1, self.W, self.H, pad=pad)
        elif self.ref_view is not None:                     # after zoom / pan: same centre, same part of the picture
            w0, h0, s0, cx, cy = self.ref_view
            v.scale = min(max(s0 * min(self.W / w0, self.H / h0), 0.05), 60.0)
            v.ox, v.oy = cx - self.W / (2 * v.scale), cy - self.H / (2 * v.scale)

    def remember_view(self):
        v = self.view
        self.ref_view = (self.W, self.H, v.scale, v.ox + self.W / (2 * v.scale), v.oy + self.H / (2 * v.scale))

    def fit(self, x0, y0, x1, y1, pad):
        self.fit_target = (x0, y0, x1, y1, pad)
        self.view.fit_box(x0, y0, x1, y1, self.W, self.H, pad=pad)
        self.request_redraw()

    def apply_default_view(self):
        if self.base is None or self.W <= 50:
            return
        self.needs_fit = False
        if self.selection().all():
            self.fit_image()
        else:
            self.zoom_selection()

    def fit_image(self):
        if self.base is not None:
            self.fit(-0.5, -0.5, self.base.width - 0.5, self.base.height - 0.5, 0.02)

    def zoom_selection(self):
        if self.verts is None:
            return
        sel = self.selection()
        if not sel.any():
            return self.fit_image()
        P = self.verts[sel]
        self.fit(P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max(), 0.12)

    def on_wheel(self, sx, sy, direction):
        self.view.zoom_at(sx, sy, 1.18 ** direction)
        self.fit_target = None
        self.remember_view()
        self.request_redraw(quick=True)

    def on_key(self, e):
        try:
            focus = self.root.focus_get()
        except KeyError:                       # Tk reports the drop-down list of a combobox as 'popdown'
            return
        if isinstance(focus, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        k = e.keysym.lower()
        if k == "n":
            self.step(1)
        elif k == "p":
            self.step(-1)
        elif k == "f":
            self.fit_image()
        elif k == "z":
            self.zoom_selection()
        elif k == "escape":
            self.set_pin(None)

    # ---------------------------------------------------------------- mouse
    def on_press(self, e):
        self.canvas.focus_set()
        self.drag = (e.x, e.y, self.view.ox, self.view.oy, False)

    def on_drag(self, e):
        if self.drag is None:
            return
        x0, y0, ox, oy, moved = self.drag
        if not moved and abs(e.x - x0) + abs(e.y - y0) < 4:
            return
        self.drag = (x0, y0, ox, oy, True)
        self.view.ox = ox - (e.x - x0) / self.view.scale
        self.view.oy = oy - (e.y - y0) / self.view.scale
        self.fit_target = None
        self.remember_view()
        self.request_redraw(quick=True)

    def on_release(self, e):
        if self.drag is not None and not self.drag[4]:
            hit = self.hit(e.x, e.y)
            self.set_pin(hit)
        self.drag = None

    def hit(self, sx, sy):
        """('v', vertex) or ('f', face) under the screen position, or None."""
        if self.verts is None:
            return None
        opt, sel = self.options(), self.selection()
        P = self.view.to_screen(self.verts)
        v = pick_vertex(P, glyph_mask(self.topo, sel, opt), sx, sy, max(10.0, opt.point_size * 2 + 4))
        if v is not None:
            return ("v", v)
        f = pick_face(P, self.topo.faces, visible_faces(self.topo, sel, opt.face_rule), sx, sy)
        return None if f is None else ("f", f)

    def on_motion(self, e):
        self.canvas.delete("hover")
        h = self.hit(e.x, e.y)
        if h is None:
            self.status.set(self.status_base())
            return
        if h[0] == "v":
            x, y = self.view.to_screen(self.verts[h[1]])
            self.canvas.create_oval(x - 11, y - 11, x + 11, y + 11, outline="#ffffff", width=2, tags="hover")
        self.status.set(self.describe(h, short=True))

    def status_base(self):
        s = self.last_stats
        if not s:
            return ""
        txt = f"showing {s['vertices']} points, {s['faces']} faces"
        if s.get("hidden_labels"):
            txt += f"   ({s['hidden_labels']} numbers hidden because they overlap - zoom in or untick 'Hide overlapping numbers')"
        if self.topo.n != self.topo.n_file:
            txt += f"   [{self.topo.n_file - self.topo.n} outline points without a triangle removed, the rest renumbered]"
        if self.n_missing:
            txt += f"   [{self.n_missing} test images have no predicted mesh]"
        return txt

    def describe(self, h, short=False):
        t, b, i = self.topo, self.base_idx, h[1]
        if h[0] == "v":
            g = t.group_names[t.vertex_group[i]] if t.vertex_group[i] >= 0 else "-"
            x, y = self.verts[i]
            text = f"Point {i + b}  |  {g}  |  {t.kinds[i]}  |  x={x:.1f}  y={y:.1f}"
            inn = self.structures_of([i])
            if inn:
                text += f"  |  in: {', '.join(inn)}"
            if t.n != t.n_file:
                text += f"  |  row {int(t.orig_index[i])} in the .npy file"
            if not short:
                nb = ", ".join(str(n + b) for n in sorted(t.neighbors[i])) or "-"
                fs = ", ".join(str(f + b) for f in t.vertex_faces[i]) or "none (not a corner of any face)"
                text += f"  |  edge neighbours: {nb}  |  faces: {fs}"
            return text
        f = t.faces[i]
        a = self.areas[i] if len(self.areas) else 0.0
        text = (f"Face {i + b}  |  vertices {', '.join(str(int(v) + b) for v in f)}"
                f"  |  in: {', '.join(self.structures_of(f)) or 'no single structure (spans several)'}"
                f"  |  area {abs(a):.0f} sq px" + ("  |  FOLDED (orientation reversed)" if self.folded[i] else ""))
        return text

    def set_pin(self, h):
        self.pinned = h
        self.pin_text.set("Click a point or a face to pin it." if h is None else "Pinned:  " + self.describe(h))
        self.request_redraw()

    # ---------------------------------------------------------------- drawing
    def request_redraw(self, *args, quick=False):
        if quick:                              # dragging / zooming: draw fast, then once more in full quality
            self.quick = True
            if self.settle_job is not None:
                self.root.after_cancel(self.settle_job)
            self.settle_job = self.root.after(160, self.settle)
        if self.redraw_job is None:
            self.redraw_job = self.root.after_idle(self.do_redraw)

    def settle(self):
        self.settle_job = None
        self.quick = False
        self.request_redraw()

    def do_redraw(self):
        self.redraw_job = None
        if self.verts is None or self.W < 4 or self.H < 4:
            return
        img, self.last_stats = render_scene(self.base, self.verts, self.topo, self.view, self.options(), self.selection(),
                                            self.W, self.H, self.pinned, self.folded, ss=1 if self.quick else SS)
        self.last_render = img
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.itemconfigure(self.img_item, image=self.photo)
        self.canvas.delete("hover")
        self.status.set(self.status_base())

    def save_png(self):
        if self.last_render is None:
            return
        stem = Path(self.items[self.cur].name).stem
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG image", "*.png")],
                                            initialfile=f"{stem}_view.png", initialdir=str(HERE))
        if path:
            self.last_render.save(path)
            self.status.set(f"saved {path}")


# ------------------------------------------------------------------------------------------ start-up
def fail(message):
    print("\nERROR: " + message, file=sys.stderr)
    r = tk.Tk()
    r.withdraw()
    messagebox.showerror("UNet mesh viewer", message)
    r.destroy()
    sys.exit(1)


def main():
    if sys.platform.startswith("win"):
        try:                                   # sharp text and lines on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:                      # noqa: BLE001
            pass

    topology = Path(TOPOLOGY)
    if not topology.is_file():
        fail(f"topology.json not found:\n{topology}\n\nSet TOPOLOGY at the top of result_viewer.py.")
    tri = Path(TRIANGULATION) if TRIANGULATION else topology.with_name("triangulation.json")
    try:
        topo = Topology(topology, tri, HIDE_UNCONNECTED_OUTLINE_POINTS, OUTLINE_GROUP)
    except Exception as e:                     # noqa: BLE001
        fail(f"Cannot read the mesh definition:\n{e}")

    try:
        structs = resolve_structures(topo, STRUCTURES, OUTLINE_GROUP)
    except ValueError as e:
        fail(str(e))

    test_dir = Path(TEST_DIR)
    run_dir = Path(RUN_DIR)
    pred_dir = Path(PRED_DIR) if PRED_DIR else run_dir / "pred_meshes"
    csv_path = Path(RESULTS_CSV) if RESULTS_CSV else run_dir / "test_folder_results.csv"
    if not test_dir.is_dir():
        fail(f"Test image folder not found:\n{test_dir}\n\nSet TEST_DIR at the top of result_viewer.py.")
    if not pred_dir.is_dir():
        fail(f"Folder with the predicted meshes not found:\n{pred_dir}\n\nRun evaluate_test_folder.py first, or set "
             "RUN_DIR / PRED_DIR at the top of result_viewer.py.")
    items, missing = find_items(test_dir, pred_dir, load_results(csv_path))
    if not items:
        fail(f"No test image in\n{test_dir}\nhas a predicted mesh (<image name>.npy) in\n{pred_dir}")
    print(f"{len(items)} images with a predicted mesh; {len(missing)} images without" + (f": {', '.join(missing[:5])} ..." if missing else ""))
    print(f"mesh: {topo.n} points (the predictions have {topo.n_file}), {len(topo.edges)} edges, {len(topo.faces)} faces"
          + (f" (faces from {topo.faces_source})" if topo.faces_source else " - NO faces found: triangulation.json missing"))

    root = tk.Tk()
    App(root, topo, items, len(missing), structs)
    root.mainloop()


if __name__ == "__main__":
    main()
