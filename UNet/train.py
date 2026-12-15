"""Training: python UNet\\train.py [--data <orientation-fixed dataset>] [--out Result\\exp1]

Run Label/fix_flipped.py first, so that every training sample has the same left-right orientation, then point
--data at the fixed folder (the default is Data/FETAL_PLANES_ZENODO/unet_data_fixed). All default paths are
relative to the BrainNet folder (the parent of the folder this file is in), see DEFAULT_* in evaluate.py.

Besides the mesh itself, the network learns to tell whether an image is mirrored: each training image is
randomly mirrored (probability --mirror-prob); the orientation head must recognise it, the mesh losses are
computed on the un-mirrored images only. predict.py / evaluate.py use this head to flip mirrored images back.

Where things go
    --out         (default Result/exp1)                    checkpoints (best.pt, last.pt) and split.json
    --result-dir  (default Result)                         test results: <result-dir>/<experiment>/train_test
                                                           (metrics.json, per_sample.csv, overlays/), where
                                                           <experiment> is the name of the --out folder (exp1)
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import geometry as G
from data import (UltrasoundMeshDataset, check_topology, find_pairs, mean_template,
                  split_by_subject)
from evaluate import DEFAULT_DATA, DEFAULT_RESULT_DIR, landmark_pair, mirrored_flags, result_folder, run_test
from losses import metrics, total_loss
from model import Image2Mesh


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def validate(model, loader, faces, device):
    """Mesh metrics on the (orientation-fixed) images + orientation accuracy on every image and its mirror."""
    model.eval()
    acc = {}
    for b in loader:
        x = b["image"].to(device)
        outputs, _, logit = model(x, with_orient=True)
        m = metrics(outputs[-1], b["verts"].to(device), b["px_per_unit"].to(device), faces)
        m["orient_acc"] = 0.5 * ((logit < 0).float() + (model.orientation_logit(x.flip(-1)) > 0).float())
        for k, v in m.items():
            acc.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(v).mean().item() for k, v in acc.items()}


@torch.no_grad()
def wrong_orientation_error(model, loader, faces, device):
    """Mean error (px) when the mean shape is used with the wrong orientation = cost of one orientation mistake."""
    errs = []
    for b in loader:
        gt = b["verts"].to(device)
        wrong = model.template.expand_as(gt) * model.template.new_tensor([-1.0, 1.0])
        errs.append(metrics(wrong, gt, b["px_per_unit"].to(device), faces)["mve_px"].cpu())
    return torch.cat(errs).mean().item()


def check_orientation(pairs, topology_path, skip):
    """Refuse to train on data that still contains mirrored samples."""
    pair = landmark_pair(topology_path)
    if pair is None:
        print("orientation check skipped: topology.json has no 'Left short line' group")
        return pair
    n_mirrored = sum(bool(mirrored_flags(G.load_vertices(p[2]), pair)) for p in pairs)
    print(f"orientation check: {n_mirrored}/{len(pairs)} samples are mirrored")
    if n_mirrored and not skip:
        sys.exit("The data still contains mirrored samples. Run fix_flipped_pycharm.py first and use its output "
                 "folder, or pass --skip-orientation-check to train on it anyway.")
    return pair


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DEFAULT_DATA, help="folder with images/, meshes/, topology.json")
    p.add_argument("--topology", help="default: <data>/topology.json")
    p.add_argument("--out", default=str(Path(DEFAULT_RESULT_DIR) / "exp1"), help="checkpoints and split.json")
    p.add_argument("--result-dir", default=DEFAULT_RESULT_DIR,
                   help="root folder of the test results; they go to <result-dir>/<experiment>/train_test "
                        "(default: %(default)s)")
    p.add_argument("--size", type=int, default=384, help="must be a multiple of 16")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4, help="CNN (and orientation head) learning rate")
    p.add_argument("--graph-lr", type=float, default=5e-5, help="graph network learning rate")
    p.add_argument("--euler-steps", type=int, default=1, help="use 5 for V2C-Flow style")
    p.add_argument("--mirror-prob", type=float, default=0.5,
                   help="probability that a training image is mirrored for the orientation head")
    p.add_argument("--orient-weight", type=float, default=1.0, help="weight of the orientation loss")
    p.add_argument("--skip-orientation-check", action="store_true")
    p.add_argument("--subject-regex", default=r"^([^_]+)")
    p.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
                   help="DataLoader workers (0 is the safe choice on Windows)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.size % 16:
        p.error("--size must be a multiple of 16")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(args.data)
    n_verts = len(G.load_vertices(pairs[0][2]))
    topo_path = args.topology or Path(args.data) / "topology.json"
    topo = G.load_topology(topo_path, n_verts)
    check_topology(pairs, topo, n_verts)
    pair = check_orientation(pairs, topo_path, args.skip_orientation_check)
    split = split_by_subject(pairs, args.subject_regex, seed=args.seed)
    (out / "split.json").write_text(
        json.dumps({k: [x[0] for x in v] for k, v in split.items()}, indent=2))
    print({k: len(v) for k, v in split.items()}, f"V={n_verts}")

    def loader(name, train=False):
        ds = UltrasoundMeshDataset(split[name], topo, args.size, train)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=train,
                          num_workers=args.workers, worker_init_fn=seed_worker,
                          pin_memory=device == "cuda")

    train_loader, val_loader = loader("train", True), loader("val")

    template = mean_template(split["train"], args.size)
    edges = torch.from_numpy(topo["edges"])
    labels = torch.from_numpy(topo["labels"])
    faces = torch.from_numpy(topo["faces"]).to(device)
    model = Image2Mesh(template, edges, labels, n_euler_steps=args.euler_steps).to(device)
    edges = edges.to(device)

    cnn_params = list(model.cnn.parameters()) + list(model.orient_head.parameters())
    graph_params = [x for n, x in model.named_parameters()
                    if not n.startswith(("cnn.", "orient_head."))]
    optim = torch.optim.AdamW([{"params": cnn_params, "lr": args.lr},
                               {"params": graph_params, "lr": args.graph_lr}],
                              weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs * len(train_loader))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # Checkpoint selection: expected error when deployed on images of unknown orientation
    #   = acc * mve_px + (1 - acc) * (error of a wrongly oriented prediction)
    wrong_px = wrong_orientation_error(model, val_loader, faces, device)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for b in train_loader:
            image, gt, seg = (b[k].to(device) for k in ("image", "verts", "seg"))
            mirror = torch.rand(len(image), device=device) < args.mirror_prob
            image = torch.where(mirror[:, None, None, None], image.flip(-1), image)
            with torch.autocast(device, enabled=amp):
                outputs, segs, logit = model(image, with_orient=True)
            loss = args.orient_weight * F.binary_cross_entropy_with_logits(logit.float(), mirror.float())
            keep = ~mirror  # mesh targets only exist for the un-mirrored images
            if keep.any():
                mesh_loss, _ = total_loss([o[keep] for o in outputs], [s[keep] for s in segs],
                                          gt[keep], seg[keep], model.template, model.adj, edges, faces)
                loss = loss + mesh_loss
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() >= scale:  # the optimizer step was skipped when the scale shrank (AMP overflow)
                sched.step()
            running += loss.item()

        val = validate(model, val_loader, faces, device)
        val["deploy_px"] = val["orient_acc"] * val["mve_px"] + (1 - val["orient_acc"]) * wrong_px
        print(f"epoch {epoch:4d}  loss {running / len(train_loader):.4f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in val.items()), flush=True)

        ckpt = {"model": model.state_dict(), "size": args.size, "euler_steps": args.euler_steps,
                "edges": edges.cpu(), "labels": labels, "faces": faces.cpu()}
        torch.save(ckpt, out / "last.pt")
        if val["deploy_px"] < best:
            best = val["deploy_px"]
            torch.save(ckpt, out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    # Held-out test split: metrics.json, per_sample.csv and overlays/ go to <result-dir>/<experiment>/train_test
    test_dir = result_folder(args.result_dir, out, "train_test")
    test = run_test(model, split["test"], topo, args.size, device, test_dir, pair=pair)
    print("test:", {k: round(v, 3) if isinstance(v, float) else v for k, v in test.items()})
    print(f"test results in {test_dir}")


if __name__ == "__main__":
    main()
