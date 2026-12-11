# us2mesh: ultrasound brain image -> fixed-topology 2D mesh

Adapted from the approach of [Vox2Cortex](https://github.com/ai-med/Vox2Cortex), in pure PyTorch.

## Relation to the original repository

| Vox2Cortex (3D MRI) | This project (2D ultrasound) |
|---|---|
| 3D residual UNet + auxiliary voxel segmentation | 2D residual UNet + auxiliary segmentation (labels rasterized from the mesh) |
| Template mesh (fsaverage) | Mean shape of the training set |
| Trilinear feature sampling | Bilinear `grid_sample` |
| Residual graph conv blocks, multi-stage deformation, Euler integration | Same structure (`--euler-steps 5` corresponds to V2C-Flow) |
| Chamfer + normal losses (no point correspondence) | Per-vertex L1 (as in V2CC) + edge length, edge direction, deformation smoothness, anti-flip |
| One-hot vertex structure classes | `vertex_labels` |

## Data format

    data/
      images/subj01_000.png      grayscale ultrasound image
      meshes/subj01_000.npy      (V,2) vertices, original pixel coords (x, y); .obj/.csv/.txt also work
      topology.json

`topology.json` (0-based indices):

    {"faces": [[0,1,2], ...],        // triangle mesh; for pure contours use "edges": [[0,1], ...]
     "vertex_labels": [0,0,1, ...]}  // optional, structure IDs

**Requirement: vertex i must be the same anatomical location in every sample.** If the
connectivity matches but the vertex order or starting point differs, per-vertex supervision
will not learn; register or resample the meshes first.

## Usage

    pip install -r requirements.txt

    # 1. check that everything runs on synthetic data
    python make_toy_data.py --out toy
    python train.py --data toy --out runs/toy --epochs 30

    # 2. real data
    python train.py --data data --out runs/exp1
    python predict.py --ckpt runs/exp1/best.pt --input new_images/ --out preds

The subject ID defaults to the part of the file name before the first `_` and is used for the
train/val/test split (80/10/10). Use `--subject-regex` for other naming schemes.

## Reading the results

- `mve_px`: mean vertex error in original pixels. Multiply by the pixel spacing for mm.
- `mean_shape_baseline_mve_px`: error when always predicting the mean shape; the model should be clearly lower.
- `flip_ratio`: fraction of flipped triangles; should be close to 0.

## Limitations

- No DICOM / video reading; export to images first (and crop burned-in text and scales).
- Graph convolutions use a dense adjacency matrix, suited to a few thousand vertices at most.
- Research code, not clinically validated.
