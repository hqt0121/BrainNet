"""2D version of Vox2Cortex: residual UNet + template-deforming graph network, pure PyTorch.

The topology is fixed, so the adjacency matrix is built once and shared across the batch;
pytorch3d / torch_geometric are not needed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- image network
class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm1 = nn.InstanceNorm2d(cout, affine=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm2 = nn.InstanceNorm2d(cout, affine=True)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(y)) + self.skip(x))


class ResidualUNet(nn.Module):
    """Returns feature maps at all scales (sampled by the GNN) and segmentation outputs
    (auxiliary supervision).

    Feature map indices: 0=input image, 1-5=encoder, 6-9=decoder, 10=segmentation logits
    """
    def __init__(self, n_classes, enc=(16, 32, 64, 128, 256), dec=(128, 64, 32, 16)):
        super().__init__()
        self.down = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(1, enc[0], 3, padding=1), ResidualBlock(enc[0], enc[0]))]
            + [nn.Sequential(nn.Conv2d(a, b, 2, stride=2), ResidualBlock(b, b))
               for a, b in zip(enc[:-1], enc[1:])])
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip((enc[-1],) + dec[:-1], dec)])
        self.blocks = nn.ModuleList([ResidualBlock(c, c) for c in dec])
        self.deep_sup = nn.ModuleList([nn.Conv2d(dec[i], n_classes, 1) for i in (1, 2)])
        self.head = nn.Conv2d(dec[-1], n_classes, 1)
        self.channels = [1, *enc, *dec, n_classes]

    def forward(self, x):
        feats = [x]
        h = x
        for layer in self.down:
            h = layer(h)
            feats.append(h)
        segs = []
        for i, (up, block) in enumerate(zip(self.up, self.blocks)):
            h = block(up(h) + feats[len(self.down) - 1 - i])
            feats.append(h)
            if i in (1, 2):
                segs.append(F.interpolate(self.deep_sup[i - 1](h), size=x.shape[-2:],
                                          mode="bilinear", align_corners=False))
        out = self.head(h)
        feats.append(out)
        segs.append(out)
        return feats, segs


# ---------------------------------------------------------------- graph network
class GraphConv(nn.Module):
    """x_i' = (W_root x_i + W_nbr sum_j x_j + b) / (1 + deg_i), like SparseGraphConv in the original."""
    def __init__(self, cin, cout, zero_init=False):
        super().__init__()
        self.nbr = nn.Linear(cin, cout)
        self.root = nn.Linear(cin, cout, bias=False)
        for w in (self.nbr.weight, self.root.weight):
            nn.init.zeros_(w) if zero_init else nn.init.normal_(w, std=0.01)
        nn.init.zeros_(self.nbr.bias)

    def forward(self, x, adj, d_inv):  # x: (B,V,C)
        return d_inv * (self.nbr(torch.matmul(adj.to(x.dtype), x)) + self.root(x))


class ResidualGraphBlock(nn.Module):
    def __init__(self, cin, cout, n_hidden=2):
        super().__init__()
        self.cout = cout
        self.convs = nn.ModuleList([GraphConv(cin if i == 0 else cout, cout)
                                    for i in range(n_hidden + 1)])
        self.norms = nn.ModuleList([nn.LayerNorm(cout) for _ in range(n_hidden + 1)])

    def forward(self, x, adj, d_inv):
        res = x
        if x.shape[-1] != self.cout:  # as in the original: nearest interpolation to match channels
            B, V, C = x.shape
            res = F.interpolate(x.reshape(B * V, 1, C), size=self.cout,
                                mode="nearest").reshape(B, V, self.cout)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = norm(conv(x, adj, d_inv))
            if i == len(self.convs) - 1:
                x = x + res
            x = F.relu(x)
        return x


def sample_features(feats, verts):
    """Bilinearly sample multi-scale feature maps at vertex positions. verts: (B,V,2), (x,y) in [-1,1]."""
    grid = verts[:, :, None, :].float()
    out = [F.grid_sample(f.float(), grid, mode="bilinear", padding_mode="border",
                         align_corners=True).squeeze(-1) for f in feats]
    return torch.cat(out, dim=1).transpose(1, 2)  # (B,V,C)


class DeformStage(nn.Module):
    """One deformation stage: solve dV/dt = f(V, image features) with Euler steps."""
    def __init__(self, c_latent, c_out, c_img, n_blocks=3):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ResidualGraphBlock(2 + c_latent + c_img if i == 0 else c_out, c_out)
             for i in range(n_blocks)])
        self.to_dv = GraphConv(c_out, 2, zero_init=True)  # initially output = template

    def forward(self, feats, v, latent, adj, d_inv, n_steps):
        for _ in range(n_steps):
            h = torch.cat([v, latent, sample_features(feats, v)], dim=-1)
            for block in self.blocks:
                h = block(h, adj, d_inv)
            v = v + self.to_dv(h, adj, d_inv).float() / n_steps
        return v, h


class Image2Mesh(nn.Module):
    def __init__(self, template, edges, labels,
                 graph_channels=(128, 64, 64, 64),
                 aggregate_indices=((4, 5, 6, 7), (2, 3, 7, 8), (1, 2, 8, 9)),
                 n_euler_steps=1):
        super().__init__()
        V = len(template)
        n_struct = int(labels.max()) + 1
        adj = torch.zeros(V, V)
        adj[edges[:, 0], edges[:, 1]] = 1
        adj[edges[:, 1], edges[:, 0]] = 1
        self.register_buffer("template", template.float())
        self.register_buffer("adj", adj)
        self.register_buffer("d_inv", 1.0 / (1.0 + adj.sum(1, keepdim=True)))
        self.register_buffer("onehot", F.one_hot(labels, n_struct).float())

        self.cnn = ResidualUNet(n_struct + 1)
        # Orientation head: tells whether the input image is mirrored (landmark #1 right of #2) compared with
        # the training orientation. It looks at the deepest encoder features on a coarse 4x4 grid, so left/right
        # layout information is kept (global pooling would throw it away).
        self.orient_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(self.cnn.channels[5] * 16, 64), nn.ReLU(), nn.Linear(64, 1))
        self.aggregate_indices = aggregate_indices
        self.n_euler_steps = n_euler_steps
        self.embed = ResidualGraphBlock(2 + n_struct, graph_channels[0])
        self.stages = nn.ModuleList(
            [DeformStage(graph_channels[i], graph_channels[i + 1],
                         sum(self.cnn.channels[j] for j in idx))
             for i, idx in enumerate(aggregate_indices)])

    def forward(self, image, with_orient=False):
        """Returns (vertices of [template, stage 1, ..., stage N], list of segmentation logits).
        With with_orient=True a third value is returned: the orientation logit (B,), > 0 means "mirrored"."""
        B = image.shape[0]
        feats, segs = self.cnn(image)
        v = self.template.expand(B, -1, -1)
        latent = self.embed(torch.cat([v, self.onehot.expand(B, -1, -1)], dim=-1),
                            self.adj, self.d_inv)
        outputs = [v]
        for stage, idx in zip(self.stages, self.aggregate_indices):
            v, latent = stage([feats[j] for j in idx], v, latent,
                              self.adj, self.d_inv, self.n_euler_steps)
            outputs.append(v)
        if with_orient:
            return outputs, segs, self.orient_head(feats[5]).squeeze(1)
        return outputs, segs

    def orientation_logit(self, image):
        """Orientation logit only (runs just the image network). > 0 means "mirrored"."""
        feats, _ = self.cnn(image)
        return self.orient_head(feats[5]).squeeze(1)

    @torch.no_grad()
    def predict_oriented(self, image):
        """Mesh for images of unknown orientation. image: (B,1,S,S) letterboxed and normalized.

        Mirrored images are flipped back, passed through the mesh network and the result is mirrored again,
        so the vertices are in the frame of the INPUT image (vertex i keeps its anatomical meaning).
        Returns (vertices (B,V,2) in [-1,1], probability of "mirrored" (B,)).
        """
        outputs, _, logit = self(image, with_orient=True)
        verts, p = outputs[-1], torch.sigmoid(logit.float())
        mirrored = p > 0.5
        if mirrored.any():
            flipped = self(image[mirrored].flip(-1))[0][-1]   # mesh in the frame of the flipped image
            verts = verts.clone()
            verts[mirrored] = flipped * flipped.new_tensor([-1.0, 1.0])  # x -> -x: back to the input frame
        return verts, p


def load_checkpoint(path, device="cpu"):
    """Build Image2Mesh from a checkpoint written by train.py. Returns (model in eval mode, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu")
    model = Image2Mesh(ck["model"]["template"], ck["edges"], ck["labels"], n_euler_steps=ck["euler_steps"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
