# 3D Gaussian Splatting compression with lifted plans

Compresses a trained 3DGS scene to a fraction of its Gaussians by k-means for the mixture Wasserstein distance
(free target weights), where the plan step is solved on LSMT projections and lifted instead of computing all
K0 x K1 Gaussian Wasserstein costs. No cost matrix is stored, so the whole scene is compressed at once,
without the spatial blocks that GHAP and exact MW2 need.

## What is in this folder

| file | purpose |
|---|---|
| `compress.py` | PLY in, compressed PLY out: ours (`--plan lifted`), exact MW2 k-means (`--plan exact`), GHAP (`--plan ghap`) |
| `lifted_kmeans.py` | the method: lifted plan step, exact plan step, Bures barycenters, k-means loop |
| `gaussians.py`, `blocks.py` | 3DGS PLY <-> Gaussian mixture, KD blocks (GHAP's "pens") |
| `finetune_eval.py` | fine-tunes a compressed scene and reports PSNR / SSIM / LPIPS on the test views |
| `reproduce.sh`, `make_report.py` | all scenes and methods; table, fine-tuning curves, render figure |
| `pretrained/<scene>/point_cloud.ply` | the 15k-iteration 3DGS models used in the paper (Truck, Train, Playroom, DrJohnson) |

## Algorithm

For a block of Gaussians (or the whole scene), rescaled to a unit box, with weights = opacities:

1. Initialise K = `ratio` x K0 components at a random subset of the Gaussians.
2. Repeat until the k-means cost improves by less than 0.01% (at most 30 iterations):
   1. draw L new slices of the chosen LSMT projection;
   2. on every slice, each Gaussian proposes its nearest component on the line (sort + binary search);
   3. each Gaussian is assigned to the cheapest of its L proposals and its current component, by the true
      Gaussian W2^2;
   4. components without members are moved to the worst-served Gaussians;
   5. each component becomes the weighted mean and Bures barycenter of its members.
3. Each compressed Gaussian takes position and covariance from its component, and colour and opacity from the
   member closest to its mean.

Cost per iteration: K0 (L + 1) W2^2 evaluations, against K0 K for the exact plan step.

## Install

From the repository root:

```bash
pip install -e . plyfile
```

`compress.py` needs only this (a CUDA GPU, PyTorch, this repository). Fine-tuning and evaluation, and the GHAP
baseline, also need a 3DGS code base with its CUDA rasteriser. We used GHAP's fork of 3DGS, which serves both:

```bash
git clone --recursive https://github.com/DrunkenPoet/GHAP
cd GHAP
pip install submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim
```

With recent compilers, add `#include <cstdint>` at the top of
`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h` and `#include <cfloat>` at the top of
`submodules/simple-knn/simple_knn.cu` before installing.

Images and cameras (only for fine-tuning and evaluation) are the Tanks&Temples and Deep Blending scenes
distributed with 3DGS:

```bash
mkdir -p data && cd data
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip tandt_db.zip    # data/tandt/{truck,train}, data/db/{playroom,drjohnson}
```

## Compress a scene

```bash
python -m experiments.gs_compression.compress \
    --input experiments/gs_compression/pretrained/truck/point_cloud.ply \
    --output results/gs_compression/truck_lsmt_B1D.ply
```

Options: `--projection {Mix,SMix,B,B1D}` (paper: G, G1D, B, B1D; default B1D), `--slices 100`,
`--ratio 0.1`, `--level 0` (2^level KD blocks; 0 = whole scene). Baselines on GHAP's 2k blocks:

```bash
python -m experiments.gs_compression.compress --input ... --output ..._exact.ply --plan exact --level 10
python -m experiments.gs_compression.compress --input ... --output ..._ghap.ply  --plan ghap  --level 10 --ghap_repo /path/to/GHAP
```

The output PLY is a standard 3DGS model (open it in any 3DGS viewer). A JSON file next to it logs the
number of Gaussians and the time per block.

## Fine-tune and evaluate

```bash
python -m experiments.gs_compression.finetune_eval --gs_repo /path/to/GHAP \
    -s data/tandt/truck --ply results/gs_compression/truck_lsmt_B1D.ply \
    -m results/gs_compression/truck_lsmt_B1D_ft --render_views 0 10 20
```

As in GHAP, training continues from iteration 15000 for 15000 steps with all parameters trainable and no
densification; metrics are evaluated on the test views (every 8th image) at steps 0, 500, 1k, 3k, 7k and 15k
and written to `<model>/result.json`.

## Reproduce the paper's table and figures

```bash
GS_REPO=/path/to/GHAP DATA=data bash experiments/gs_compression/reproduce.sh
```

This runs 4 scenes x 6 methods (compression, then fine-tuning) and writes `results/gs_compression/table.md`,
`finetune_curves.pdf` (PSNR and LPIPS against fine-tuning steps) and `renders_{0,15000}.pdf`.
Compression alone (`COMPRESS_ONLY=1`) takes about 15 minutes for all scenes on one GPU; each fine-tuning run
takes about 5 to 10 minutes.

Expected results (10% of the Gaussians, mean over the four scenes, one seed, RTX-class GPU):

| method | blocks | PSNR / LPIPS before fine-tuning | PSNR / LPIPS after |
|---|---|---|---|
| GHAP | 2k | 15.32 / 0.464 | 26.58 / 0.258 |
| exact MW2 k-means | 2k | 14.39 / 0.472 | 26.59 / 0.256 |
| ours, LSMT B1D | none | 17.54 / 0.428 | 26.58 / 0.251 |

Small differences from these numbers are expected across GPUs and library versions (random slices and
non-deterministic rasterisation).

## Pretrained scenes

`pretrained/<scene>/point_cloud.ply` are 3DGS models trained for 15000 iterations with the
test split held out (GHAP's `train_and_prune.py -s <scene> --eval --iterations 15000`), 0.26 to 0.74 GB each. They are not tracked by git; download them from
`<LINK>` into `experiments/gs_compression/pretrained/`.
