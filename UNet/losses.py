"""Losses and metrics. Fixed topology and vertex order -> per-vertex supervision
(as in V2CC of the original repo) instead of Chamfer."""
import torch
import torch.nn.functional as F

WEIGHTS = {"vertex": 10.0, "edge": 5.0, "direction": 0.1,
           "laplacian": 1.0, "flip": 0.1, "seg": 1.0}


def neighbor_offset(x, adj):
    """Uniform Laplacian: neighbour mean - vertex. x: (B,V,2)"""
    deg = adj.sum(1, keepdim=True).clamp(min=1)
    return torch.matmul(adj, x) / deg - x


def signed_area(v, faces):
    a, b, c = v[:, faces[:, 0]], v[:, faces[:, 1]], v[:, faces[:, 2]]
    e1, e2 = b - a, c - a
    return 0.5 * (e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0])


def dice_loss(logits, target):
    p = logits.softmax(1)[:, 1:]
    t = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
    inter = (p * t).sum((2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((2, 3)) + t.sum((2, 3)) + 1)).mean()


def total_loss(outputs, segs, gt, seg_gt, template, adj, edges, faces):
    i, j = edges[:, 0], edges[:, 1]
    gt_edge = gt[:, i] - gt[:, j]
    gt_len = gt_edge.norm(dim=-1)

    # curvature weights: bends and boundaries count more, capped at 5 (curv_weight_max in the original)
    curv = neighbor_offset(gt, adj).norm(dim=-1) / gt_len.mean(dim=1, keepdim=True).clamp(min=1e-6)
    weight = (1 + curv).clamp(max=5.0)

    terms = {k: gt.new_zeros(()) for k in WEIGHTS}
    for v in outputs[1:]:  # supervise every deformation stage
        pred_edge = v[:, i] - v[:, j]
        terms["vertex"] += (weight * (v - gt).abs().sum(-1)).mean()
        terms["edge"] += (pred_edge.norm(dim=-1) - gt_len).abs().mean()
        terms["direction"] += (1 - F.cosine_similarity(pred_edge, gt_edge, dim=-1)).mean()
        # smooth the deformation field, not the shape itself
        terms["laplacian"] += neighbor_offset(v - template, adj).sub(
            neighbor_offset(gt - template, adj)).norm(dim=-1).mean()
        if len(faces):  # penalize flipped triangles
            area_gt = signed_area(gt, faces)
            ratio = signed_area(v, faces) * area_gt.sign() / area_gt.abs().clamp(min=1e-5)
            terms["flip"] += F.relu(0.1 - ratio).clamp(max=10).mean()
    for s in segs:
        terms["seg"] += F.cross_entropy(s.float(), seg_gt) + dice_loss(s.float(), seg_gt)

    return sum(WEIGHTS[k] * terms[k] for k in terms), terms


@torch.no_grad()
def metrics(pred, gt, px_per_unit, faces):
    """Per sample: mean vertex error (original pixels), 95th percentile, flipped-triangle ratio."""
    err = (pred - gt).norm(dim=-1) * px_per_unit[:, None]
    out = {"mve_px": err.mean(1), "p95_px": torch.quantile(err, 0.95, dim=1)}
    if len(faces):
        out["flip_ratio"] = (signed_area(pred, faces) * signed_area(gt, faces) < 0).float().mean(1)
    return out
