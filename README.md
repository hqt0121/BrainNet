# BrainNet

Fetal-head ultrasound slice → fixed-topology 2D brain mesh.

BrainNet is a small research pipeline around a 2D port of the [Vox2Cortex](https://github.com/ai-med/Vox2Cortex)
idea (Bongratz et al., CVPR 2022): a residual UNet predicts image features and an auxiliary segmentation, and a
graph network deforms a template mesh onto the image. Every predicted mesh has the same 88 vertices in the same order,
so vertex *i* always means the same anatomical point.

The repository covers the whole loop: annotate landmarks, prepare the data, train, test on new images and browse the
predicted meshes.

```
 ultrasound images ──► Label/unet_annotator.py ──► unet_data (images + 88-vertex meshes)
                                                        │
                                       Label/fix_flipped.py  (undo left-right mirrored samples)
                                                        ▼
                                                  unet_data_fixed
                                                        │
                                          UNet/train.py (train + held-out test)
                                                        ▼
        Test/*.jpg ──► UNet/evaluate_test_folder.py ──► Result/exp1/test_folder ──► Result/result_viewer.py
```

## Repository layout

```
BrainNet/
├── Label/                     annotation and data preparation
│   ├── unet_annotator.py      landmark annotation GUI (Tkinter)
│   ├── unet_schema.json       the 46-landmark layout used by the annotator
│   ├── fix_flipped.py         flips horizontally mirrored samples back (image + mesh)
│   ├── template_preview.png   reference layout (template_numbered.png: with point numbers)
│   └── README.md              detailed annotator guide (in Chinese)
├── UNet/                      model, training and testing
│   ├── train.py               training; runs the held-out test at the end
│   ├── evaluate.py            evaluation on labelled data (also used by train.py)
│   ├── evaluate_test_folder.py  test on a folder of unlabelled images
│   ├── predict.py             plain inference (.npy / .obj / overlay per image)
│   ├── model.py  data.py  losses.py  geometry.py
│   ├── make_toy_data.py       synthetic data to check that everything runs
│   └── README.md              notes on the model and the data format
├── Result/
│   ├── result_viewer.py       interactive viewer for the predicted meshes
│   └── exp1/                  one folder per experiment
│       ├── best.pt, last.pt, split.json   checkpoints and the subject split
│       ├── train_test/        held-out test from train.py (called test_fixed in older results)
│       └── test_folder/       output of evaluate_test_folder.py
├── Data/                      NOT in git (see "Data")
│   ├── FETAL_PLANES_ZENODO/   ultrasound images + annotations (unet_data, unet_data_fixed)
│   └── IXI-T2/                IXI T2 MRI volumes (not used by the UNet scripts)
└── Test/                      NOT in git: unlabelled images to run the trained model on
```

## Requirements

- Python 3 (developed on Windows; paths in this README use `\`). Tkinter ships with the standard Python installer.
- `Label/` scripts and `Result/result_viewer.py`: `pip install numpy Pillow`
  (the annotator additionally uses `nibabel` for `.nii/.nii.gz` volumes and `scipy` if installed).
- `UNet/`: `pip install numpy Pillow torch` (PyTorch 2.3 or newer). A CUDA GPU is used automatically for training
  (mixed precision); without one, training runs on the CPU and is slow.

## Workflow

Scripts with a `SETTINGS` block at the top (`fix_flipped.py`, `evaluate_test_folder.py`, `result_viewer.py`) are run
straight from PyCharm: edit the block, right-click → Run. `unet_annotator.py`, `train.py`, `evaluate.py` and
`predict.py` take command-line options (in PyCharm: Run configuration → Parameters).
Run the commands below from the BrainNet folder.

### 1. Annotate

```
python Label\unet_annotator.py Data\FETAL_PLANES_ZENODO
```

Place the 46 landmarks (34 dots and 12 stars, see "Mesh") on every slice, following the reference map. When all 46
points of a slice are placed it is exported automatically. Written next to the images:

| File | Content |
|---|---|
| `unet_annotations.json` | raw clicks (autosaved, annotation can be resumed) |
| `unet_data\images\<id>.png` | the grayscale image as shown |
| `unet_data\meshes\<id>.npy` | (88, 2) float32 vertices, pixel coordinates (x = column, y = row) |
| `unet_data\topology.json` | edges, vertex labels, vertex kinds, group ranges |
| `unet_data\triangulation.json` | 76 Delaunay triangles of the template landmarks |

After a slice is complete the annotator overlays the triangulation and marks flipped triangles in red, which is a quick
check for mislabelled points. All options and shortcuts: [`Label/README.md`](Label/README.md).

### 2. Fix mirrored samples

Some ultrasound images are mirrored left-right. In the template, landmark #1 lies left of landmark #2 (mesh vertices 56
and 57); if it lies to the right, the sample is mirrored. `Label\fix_flipped.py` flips the image and mirrors the mesh
(`x' = (W-1) - x`, vertex order unchanged) and never modifies the input folder.

Settings: `DATA_DIR` = `...\FETAL_PLANES_ZENODO\unet_data`, `OUT_DIR = None` (→ `unet_data_fixed`), `DRY_RUN`,
`SAVE_PREVIEW`. Output: `unet_data_fixed\` with `flip_report.csv` (one row per sample) and `flip_preview\`.
Current data: 204 annotated slices, 102 of them mirrored.

### 3. Train

```
python UNet\train.py
```

With no options this trains on `Data\FETAL_PLANES_ZENODO\unet_data_fixed` and writes everything to `Result\exp1`
(re-running it overwrites that experiment; use `--out Result\exp2` for a new one).

- The split is by subject (the part of the file name before the first `_`), 80 / 10 / 10, seed 42; it is saved as
  `split.json` in `--out`. For exp1: 161 train, 20 validation, 23 test slices.
- Besides the mesh, the network learns whether an image is mirrored (orientation head): training images are mirrored
  at random (`--mirror-prob 0.5`); mesh losses use the un-mirrored images only. The checkpoint with the best expected
  error on images of unknown orientation (`deploy_px`) is saved as `best.pt`.
- Defaults: `--size 384`, `--epochs 300`, `--batch-size 8`, `--lr 1e-4`, `--graph-lr 5e-5`, `--euler-steps 1`.
  `train.py` refuses to start if the data still contains mirrored samples (step 2) unless `--skip-orientation-check`.
- At the end it tests `best.pt` on the held-out test split and writes `metrics.json`, `per_sample.csv` and `overlays\`
  (green = ground truth, red = prediction) to `<result-dir>\<name of --out folder>\train_test`, i.e. by default
  `Result\exp1\train_test`, so the whole experiment lives in `Result\exp1\`. `--result-dir` (default `Result`)
  changes the root.
- `UNet\make_toy_data.py` creates synthetic data (`python UNet\make_toy_data.py --out toy`, then
  `python UNet\train.py --data toy --out runs\toy --result-dir runs --epochs 30`) to check the installation; delete
  the `toy` and `runs` folders afterwards.

`evaluate.py` runs the same test later, or on any other labelled folder (`--split test|val|train|all`, `--auto-orient`
to let the model find mirrored images itself), e.g.
`python UNet\evaluate.py --data <labelled folder> --auto-orient` (default `--ckpt Result\exp1\best.pt`).
Results go to `Result\<experiment>\eval_<split>[_auto]`. `python UNet\predict.py [--input <image or folder>]`
(default: the `Test` folder) writes the predicted meshes to `Result\<experiment>\predictions`.

### 4. Test on new images

`UNet\evaluate_test_folder.py` runs the model on every image in `Test\` (jpg/png/...). Settings:

```python
ROOT = Path(__file__).resolve().parent.parent   # the BrainNet folder

TEST_DIR = ROOT / "Test"                                              # images to test
CKPT = ROOT / "Result" / "exp1" / "best.pt"                           # trained model
TRAIN_DATA_DIR = ROOT / "Data" / "FETAL_PLANES_ZENODO" / "unet_data_fixed"
RESULT_DIR = ROOT / "Result"                    # output: <RESULT_DIR>\<experiment>\test_folder
```

The test images have no annotation, so no pixel error can be computed for them. The program reports instead:

- the predicted mesh on every image (`overlays\`, and contact sheets `sheets\` with the worst images first),
- whether the model treats the image as mirrored, and how confident it is,
- a ground-truth-free consistency score `seg_dist_px`: the distance between the predicted mesh vertices and the pixels
  of the same structure in the model's own segmentation (small = both outputs agree), compared with the same score on
  the held-out images that have ground truth, and
- a `review` flag for images that look unreliable (`test_folder_results.csv`, `summary.txt`).

If some test images are annotated with `unet_annotator.py` (export folder `Test\unet_data`, or set `GT_DIR`), the real
errors `mve_px` / `p95_px` are added. The predicted vertices are saved in `pred_meshes\<image>.npy` in the original
image pixels.

### 5. Browse the results

`Result\result_viewer.py` shows each test image with its predicted mesh. Settings: `TEST_DIR` (the images), `RUN_DIR`
(the `test_folder` output above, default `Result\exp1\test_folder`), `TOPOLOGY`, `STRUCTURES`, `INDEX_BASE`.

- Structures (checkboxes, or "only" to show one and zoom to it): Brain Outline, Brain Boundary, Cavum Septum Pellucidum,
  Cerebellum, Thalami; each shows its points and the triangles inside it. Extra point numbers can be typed in.
- Points and faces can be numbered. The purple outline points that belong to no triangle are hidden and the rest is
  renumbered 0–45 (the info line gives the row in the `.npy` file); folded triangles are drawn red.
- Mouse: wheel = zoom, drag = pan, hover = info, click = pin a point or face, right click = unpin.
  Keys: `n` / `p` = next / previous image, `f` = fit, `z` = zoom to selection, `Esc` = unpin.
- Needs only numpy and Pillow.

## Mesh

46 landmarks in 8 groups, exported as 88 mesh vertices (the outline gets 3 interpolated vertices between neighbouring
landmarks, all other landmarks are vertices themselves). "Left" / "Right" are the sides of the reference picture, not
anatomical sides.

| Group | Landmarks | Mesh vertices |
|---|---|---|
| Brain outline (closed contour) | 14 | 0–55 |
| Left short line | 2 | 56–57 |
| Left upper arc | 3 | 58–60 |
| Left lower arc | 3 | 61–63 |
| Center structure | 11 | 64–74 |
| Right bracket | 7 | 75–81 |
| Right inner arc | 3 | 82–84 |
| Right strip line | 3 | 85–87 |

The template is symmetric about its horizontal midline. `unet_schema.json` defines the layout and the colours;
`triangulation.json` (76 triangles) is used by the annotator's flip check and by the viewer, while training uses the
mesh edges and the per-vertex structure labels.

## Results so far (exp1)

One training run on the data above, held-out test split of 23 slices (errors in original image pixels; the images are
640–1495 px wide):

| | |
|---|---|
| Mean vertex error | 26.7 px (median 25.7, 95th percentile 61.5) |
| Mean-shape baseline (always predict the template) | 77.4 px |
| Orientation accuracy | 95.7 % |

On the 102 unlabelled `Test` images the model decided 51 mirrored / 51 normal and flagged 12 for review (median
`seg_dist_px` 4.8, the same as on the held-out images with ground truth). The score tracks the real error only
moderately (Spearman ρ = +0.58 on the held-out images), so use it to decide which images to look at first, not as a
measurement. Open the flagged images in the viewer before trusting them.

## Data

The data is not part of the repository (`Data/` and `Test/` are in `.gitignore`, as are the `test_folder`,
`test_fixed` and `train_test` result folders and `.idea/`).

- **FETAL_PLANES_ZENODO** – the ultrasound images are from the FETAL_PLANES_DB dataset
  ([Zenodo, DOI 10.5281/zenodo.3904280](https://zenodo.org/record/3904280), CC BY 4.0): Burgos-Artizzu et al.,
  *Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound
  planes*, Scientific Reports 10, 10200 (2020). `Data\FETAL_PLANES_ZENODO` holds 714 of its slices
  (`Patient*_Plane3_*.png`, 575 patients); the landmark annotations in `unet_data` and `unet_data_fixed` are this
  project's own.
- **IXI-T2** – T2-weighted MRI volumes from the [IXI dataset](https://brain-development.org/ixi-dataset/)
  (CC BY-SA 3.0) with the annotation file `ixi_annotations.json`. The annotator's interface comes from the earlier
  `ixi_annotator.py`; the UNet scripts do not use this data.
- **Test** – 102 unlabelled ultrasound images (jpg).

## Paths

No script contains an absolute path. Each one finds the BrainNet folder from its own location (`Label\`, `UNet\` and
`Result\` sit directly inside it), so the project works wherever it is cloned or moved to, and it does not matter which
working directory PyCharm uses. The defaults are:

| What | Default |
|---|---|
| Annotated training data | `Data\FETAL_PLANES_ZENODO\unet_data` (`unet_data_fixed` after step 2) |
| Images to test | `Test\` |
| Experiment (checkpoints and results) | `Result\exp1\` |

To use other folders, write the path in the settings block (`DATA_DIR` in `fix_flipped.py`; `TEST_DIR`, `CKPT`,
`TRAIN_DATA_DIR`, `RESULT_DIR` in `evaluate_test_folder.py`; `TEST_DIR`, `RUN_DIR`, `TOPOLOGY` in `result_viewer.py`) or
pass `--data`, `--out`, `--ckpt`, `--input`, `--result-dir` to the `UNet` scripts. The defaults of the `UNet` scripts are
defined once, as `DEFAULT_DATA`, `DEFAULT_RESULT_DIR` and `DEFAULT_CKPT` in `UNet\evaluate.py`. The viewer's `TEST_DIR`
and `RUN_DIR` must match the folders you tested with.
