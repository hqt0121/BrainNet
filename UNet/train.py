"""Training: python train.py --data data --out runs/exp1"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import geometry as G
from data import (UltrasoundMeshDataset, check_topology, find_pairs, mean_template,
                  split_by_subject)
from losses import metrics, total_loss
from model import Image2Mesh


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def evaluate(model, loader, faces, device):
    model.eval()
    acc = {}
    for b in loader:
        outputs, _ = model(b["image"].to(device))
        m = metrics(outputs[-1], b["verts"].to(device), b["px_per_unit"].to(device), faces)
        for k, v in m.items():
            acc.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(v).mean().item() for k, v in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--topology", help="default: <data>/topology.json")
    p.add_argument("--out", default="runs/exp1")
    p.add_argument("--size", type=int, default=256, help="must be a multiple of 16")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4, help="CNN learning rate")
    p.add_argument("--graph-lr", type=float, default=5e-5, help="graph network learning rate")
    p.add_argument("--euler-steps", type=int, default=1, help="use 5 for V2C-Flow style")
    p.add_argument("--subject-regex", default=r"^([^_]+)")
    p.add_argument("--workers", type=int, default=4)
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
    topo = G.load_topology(args.topology or Path(args.data) / "topology.json", n_verts)
    check_topology(pairs, topo, n_verts)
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

    graph_params = [x for n, x in model.named_parameters() if not n.startswith("cnn.")]
    optim = torch.optim.AdamW([{"params": model.cnn.parameters(), "lr": args.lr},
                               {"params": graph_params, "lr": args.graph_lr}],
                              weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs * len(train_loader))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for b in train_loader:
            image, gt, seg = (b[k].to(device) for k in ("image", "verts", "seg"))
            with torch.autocast(device, enabled=amp):
                outputs, segs = model(image)
            loss, _ = total_loss(outputs, segs, gt, seg, model.template, model.adj, edges, faces)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item()

        val = evaluate(model, val_loader, faces, device)
        print(f"epoch {epoch:4d}  loss {running / len(train_loader):.4f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in val.items()), flush=True)

        ckpt = {"model": model.state_dict(), "size": args.size, "euler_steps": args.euler_steps,
                "edges": edges.cpu(), "labels": labels, "faces": faces.cpu()}
        torch.save(ckpt, out / "last.pt")
        if val["mve_px"] < best:
            best = val["mve_px"]
            torch.save(ckpt, out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    test = evaluate(model, loader("test"), faces, device)
    # baseline: always output the mean shape. The model must clearly beat it to prove it uses the image.
    base = []
    for b in loader("test"):
        gt = b["verts"].to(device)
        base.append(metrics(model.template.expand_as(gt), gt,
                            b["px_per_unit"].to(device), faces)["mve_px"].cpu())
    test["mean_shape_baseline_mve_px"] = torch.cat(base).mean().item()
    (out / "test_metrics.json").write_text(json.dumps(test, indent=2))
    print("test:", test)


if __name__ == "__main__":
    main()
