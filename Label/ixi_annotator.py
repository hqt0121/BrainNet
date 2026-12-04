#!/usr/bin/env python3
"""A small desktop tool for polygon annotation of NIfTI brain MRI slices."""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import tkinter as tk
import zlib
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import nibabel as nib
import numpy as np

LABELS = {
    1: ("Cavum septum pellucidum", "#ff5656"),
    2: ("Cerebellum", "#37d67a"),
    3: ("Thalami", "#48a7ff"),
}


class IXIAnnotator:
    def __init__(self, root: tk.Tk, folder: Path, save_path: Path):
        self.root, self.folder, self.save_path = root, folder, save_path
        self.files = sorted([*folder.glob("*.nii.gz"), *folder.glob("*.nii")], key=lambda p: p.name.lower())
        self.file_pos = 0
        self.volume = None
        self.shape = None
        self.slice_index = 0
        self.slice_cache = None
        self.photo = None
        self.scale = 1.0
        self.pending = []
        self.data = self._load_annotations()
        self._build_ui()
        if not self.files:
            messagebox.showwarning("No NIfTI files", f"No .nii or .nii.gz files found in:\n{folder}", parent=root)
            return
        self._load_file(0)

    def _load_annotations(self):
        if self.save_path.exists():
            try:
                data = json.loads(self.save_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("annotations"), list):
                    return data
            except (OSError, json.JSONDecodeError):
                messagebox.showwarning("Annotation file", "Could not read existing annotation file; starting a new one.", parent=self.root)
        return {"format": "ixi-manual-annotations-v1", "annotations": []}

    def _build_ui(self):
        self.root.title("IXI MRI Slice Annotator")
        self.root.geometry("1100x800")
        self.root.minsize(720, 520)
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open folder…", command=self._choose_folder).pack(side="left")
        self.file_text = ttk.Label(bar, text="No image loaded", width=50)
        self.file_text.pack(side="left", padx=12)
        ttk.Button(bar, text="◀ Previous file", command=lambda: self._move_file(-1)).pack(side="right")
        ttk.Button(bar, text="Next file ▶", command=lambda: self._move_file(1)).pack(side="right", padx=6)

        controls = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        controls.pack(fill="x")
        ttk.Button(controls, text="◀ Slice", command=lambda: self._move_slice(-1)).pack(side="left")
        ttk.Button(controls, text="Slice ▶", command=lambda: self._move_slice(1)).pack(side="left", padx=(5, 10))
        self.slice_var = tk.IntVar(value=0)
        self.slice_slider = ttk.Scale(controls, from_=0, to=0, orient="horizontal", command=self._slider_changed)
        self.slice_slider.pack(side="left", fill="x", expand=True)
        self.slice_label = ttk.Label(controls, text="Slice 0 / 0", width=16, anchor="e")
        self.slice_label.pack(side="left", padx=8)

        body = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, background="#101318", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._render())
        self.canvas.bind("<Button-1>", self._add_vertex)
        self.canvas.bind("<Double-Button-1>", self._finish_polygon)
        self.canvas.bind("<Button-3>", self._finish_polygon)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda _e: self._move_slice(1))
        self.canvas.bind("<Button-5>", lambda _e: self._move_slice(-1))

        side = ttk.Frame(body, padding=(10, 0, 0, 0), width=225)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        ttk.Label(side, text="Annotate structure", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self.label_var = tk.IntVar(value=1)
        for key, (name, color) in LABELS.items():
            ttk.Radiobutton(side, text=f"{key}. {name}", value=key, variable=self.label_var).pack(anchor="w", pady=3)
        ttk.Label(side, text="Click points to outline a region.\nDouble click or right click to save.", wraplength=210).pack(anchor="w", pady=(12, 8))
        ttk.Button(side, text="Finish polygon", command=self._finish_polygon).pack(fill="x")
        ttk.Button(side, text="Undo last point", command=self._undo_point).pack(fill="x", pady=5)
        ttk.Button(side, text="Cancel outline", command=self._cancel_polygon).pack(fill="x")
        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, text="Saved annotations on this slice", wraplength=210).pack(anchor="w")
        self.annotation_list = tk.Listbox(side, height=10, exportselection=False)
        self.annotation_list.pack(fill="x", pady=5)
        ttk.Button(side, text="Delete selected", command=self._delete_annotation).pack(fill="x")
        self.status = ttk.Label(side, text="", wraplength=210)
        self.status.pack(anchor="w", pady=10)
        self.root.bind("<Left>", lambda _e: self._move_slice(-1))
        self.root.bind("<Right>", lambda _e: self._move_slice(1))

    def _choose_folder(self):
        chosen = filedialog.askdirectory(initialdir=str(self.folder), title="Choose IXI-T1 folder")
        if chosen:
            self.folder = Path(chosen)
            self.files = sorted([*self.folder.glob("*.nii.gz"), *self.folder.glob("*.nii")], key=lambda p: p.name.lower())
            self.file_pos = 0
            self.pending.clear()
            if self.files:
                self._load_file(0)
            else:
                messagebox.showinfo("No NIfTI files", "The selected folder contains no .nii or .nii.gz files.", parent=self.root)

    def _load_file(self, pos):
        self.file_pos = max(0, min(pos, len(self.files) - 1))
        path = self.files[self.file_pos]
        try:
            self.volume = nib.load(str(path))
            self.shape = self.volume.shape
            if len(self.shape) < 3:
                raise ValueError(f"Expected a 3D image, got shape {self.shape}")
            if len(self.shape) > 3:
                self.shape = self.shape[:3]
            self.slice_index = self.shape[2] // 2
            self.slice_cache = None
            self.pending.clear()
            self.file_text.configure(text=f"{self.file_pos + 1}/{len(self.files)}  {path.name}")
            self.slice_slider.configure(to=max(0, self.shape[2] - 1))
            self._show_slice()
        except Exception as exc:
            self.volume = None
            messagebox.showerror("Could not open image", f"{path.name}\n\n{exc}", parent=self.root)

    def _current_key(self):
        return self.files[self.file_pos].name if self.files else ""

    def _on_slice(self):
        return [a for a in self.data["annotations"] if a.get("file_id") == self._current_key() and a.get("slice_index") == self.slice_index]

    def _show_slice(self):
        if self.volume is None:
            return
        self.slice_index = max(0, min(int(self.slice_index), self.shape[2] - 1))
        self.slice_slider.set(self.slice_index)
        self.slice_label.configure(text=f"Slice {self.slice_index + 1} / {self.shape[2]}")
        self.slice_cache = np.asarray(self.volume.dataobj[:, :, self.slice_index], dtype=np.float32)
        self._refresh_list()
        self._render()

    def _render(self):
        self.canvas.delete("all")
        if self.slice_cache is None:
            return
        img = np.rot90(self.slice_cache)
        finite = img[np.isfinite(img)]
        if finite.size:
            lo, hi = np.percentile(finite, (1, 99))
            if hi <= lo:
                hi = lo + 1
            gray = np.clip((img - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            gray = np.zeros(img.shape, dtype=np.uint8)
        ih, iw = gray.shape
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.scale = min(cw / iw, ch / ih)
        dw, dh = max(1, int(iw * self.scale)), max(1, int(ih * self.scale))
        # Nearest-neighbor resampling keeps this dependency-light and preserves visible voxel boundaries.
        # Use the exact, rounded output dimensions for both rasterization and
        # pointer transforms; the nominal fit scale can differ by a pixel.
        self.scale_x = dw / iw
        self.scale_y = dh / ih
        ys = np.minimum((np.arange(dh) / self.scale_y).astype(int), ih - 1)
        xs = np.minimum((np.arange(dw) / self.scale_x).astype(int), iw - 1)
        view = gray[ys[:, None], xs[None, :]]
        # Tk's `data=` option does not reliably detect base64-encoded PGM
        # across platform builds. PNG is supported by Tk 8.6 and later.
        png = self._grayscale_png(view)
        self.photo = tk.PhotoImage(data=base64.b64encode(png), format="png")
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self.origin = (ox, oy)
        self.display_size = (dw, dh)
        self.canvas.create_image(ox, oy, image=self.photo, anchor="nw")
        for ann in self._on_slice():
            self._draw_poly(ann.get("points", []), LABELS.get(ann.get("label"), ("", "#fff"))[1], ox, oy)
        if self.pending:
            coords = []
            for x, y in self.pending:
                # Show each voxel coordinate at the center of its displayed pixel.
                vx, vy = x + 0.5, (iw - 1 - y) + 0.5
                coords.extend((ox + vx * self.scale_x, oy + vy * self.scale_y))
            if len(coords) >= 4:
                self.canvas.create_line(*coords, fill="#fff", width=2, dash=(4, 3))
            for j in range(0, len(coords), 2):
                self.canvas.create_oval(coords[j]-3, coords[j+1]-3, coords[j]+3, coords[j+1]+3, fill="#fff")

    @staticmethod
    def _grayscale_png(pixels):
        """Encode a uint8 grayscale array as PNG using only the standard library."""
        height, width = pixels.shape

        def chunk(kind, payload):
            return (struct.pack(">I", len(payload)) + kind + payload
                    + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff))

        scanlines = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))
        return (b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(scanlines))
                + chunk(b"IEND", b""))

    def _canvas_to_voxel(self, event):
        ox, oy = self.origin
        vx = event.x - ox
        vy = event.y - oy
        dw, dh = self.display_size
        if not (0 <= vx < dw and 0 <= vy < dh):
            return None
        # Display coordinates map to the rotated array; invert np.rot90 to store voxel x,y.
        h, w = self.slice_cache.shape
        x = int(vx / self.scale_x)
        y = (w - 1) - int(vy / self.scale_y)
        return [max(0, min(x, h - 1)), max(0, min(y, w - 1))]

    def _add_vertex(self, event):
        point = self._canvas_to_voxel(event)
        if point is not None:
            self.pending.append(point)
            self._render()

    def _finish_polygon(self, _event=None):
        if len(self.pending) < 3:
            self.status.configure(text="A polygon needs at least 3 points.")
            return
        label = self.label_var.get()
        self.data["annotations"].append({
            "file_id": self._current_key(), "slice_index": int(self.slice_index),
            "label": int(label), "label_name": LABELS[label][0],
            "geometry_type": "polygon_voxel_xy", "points": self.pending.copy(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        self.pending.clear()
        self._save()
        self._refresh_list()
        self._render()

    def _draw_poly(self, points, color, ox, oy):
        if not points:
            return
        h, w = self.slice_cache.shape
        coords = []
        for x, y in points:
            vx, vy = x + 0.5, (w - 1 - y) + 0.5
            coords.extend((ox + vx * self.scale_x, oy + vy * self.scale_y))
        if len(coords) >= 6:
            self.canvas.create_polygon(*coords, fill=color, stipple="gray25", outline=color, width=2)

    def _refresh_list(self):
        self.annotation_list.delete(0, "end")
        for ann in self._on_slice():
            self.annotation_list.insert("end", f"{ann['label']}. {ann['label_name']} ({len(ann['points'])} pts)")
        self.status.configure(text=f"{len(self._on_slice())} saved here · {len(self.data['annotations'])} total")

    def _delete_annotation(self):
        selected = self.annotation_list.curselection()
        current = self._on_slice()
        if not selected or selected[0] >= len(current):
            return
        target = current[selected[0]]
        self.data["annotations"].remove(target)
        self._save()
        self._refresh_list()
        self._render()

    def _save(self):
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.save_path.with_suffix(self.save_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.save_path)

    def _undo_point(self):
        if self.pending:
            self.pending.pop()
            self._render()

    def _cancel_polygon(self):
        self.pending.clear()
        self._render()

    def _move_slice(self, step):
        if self.volume is not None:
            self.slice_index += step
            self._show_slice()

    def _slider_changed(self, value):
        if self.volume is not None:
            idx = int(float(value))
            if idx != self.slice_index:
                self.slice_index = idx
                self._show_slice()

    def _move_file(self, step):
        if self.files:
            self._load_file(self.file_pos + step)

    def _wheel(self, event):
        self._move_slice(1 if event.delta > 0 else -1)


def launch(folder=None, annotations=None, *, use_notebook_loop=None):
    """Launch the annotator from a script, PyCharm, or a Jupyter cell.

    In Jupyter, first run ``%gui tk`` in a cell, then call
    ``launch('/path/to/IXI-T1')``. In a regular Python script, Tkinter's
    main loop starts automatically. The returned (root, app) pair can be
    retained in a notebook variable while the window is open.
    """
    in_ipython = False
    try:
        from IPython import get_ipython
        in_ipython = get_ipython() is not None
    except ImportError:
        pass

    if use_notebook_loop is None:
        use_notebook_loop = in_ipython
    if use_notebook_loop and in_ipython:
        # Integrate Tk's event loop with IPython so the Jupyter cell returns
        # immediately and the window remains responsive.
        get_ipython().enable_gui("tk")

    root = tk.Tk()
    if folder is None:
        folder = filedialog.askdirectory(title="Choose IXI-T1 folder", parent=root)
    if not folder:
        root.destroy()
        return None, None
    folder = Path(folder).expanduser().resolve()
    save_path = Path(annotations).expanduser().resolve() if annotations else folder / "ixi_annotations.json"
    app = IXIAnnotator(root, folder, save_path)
    if not use_notebook_loop:
        root.mainloop()
    return root, app


def main():
    parser = argparse.ArgumentParser(description="Manually annotate IXI T1 MRI slices.")
    parser.add_argument("folder", nargs="?", type=Path, help="Folder containing .nii or .nii.gz files")
    parser.add_argument("--annotations", type=Path, help="Output JSON file (default: <folder>/ixi_annotations.json)")
    args = parser.parse_args()
    launch(args.folder, args.annotations, use_notebook_loop=False)


if __name__ == "__main__":
    main()
