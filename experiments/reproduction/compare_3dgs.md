# LSMT paper: reproduction of Table 5 (3DGS compression)

Run with `experiments/gs_compression/reproduce.sh` (10% of the Gaussians, L=100, compression seed 0, 15k fine-tuning steps) on one NVIDIA H100, PyTorch 2.5.1 / CUDA 12.4, GHAP code base at commit 27b3a58, starting from the paper's four 15k-iteration 3DGS models. One run per setting.

**Full model**: identical to the paper in all four scenes.

**Before fine-tuning**: PSNR within 0.14 dB, SSIM within 0.006, LPIPS within 0.002 of the paper.

**After fine-tuning**: PSNR within 0.19 dB except GHAP on Train (21.40 vs 21.88); SSIM within 0.004, LPIPS within 0.003. The repository's earlier run (`reference_results/table.md`) gave 21.59 for GHAP on Train. Run-to-run variation is the likely cause; it has not been tested with repeated runs.

### Means over the four scenes (PSNR / LPIPS)

| Method | Before, paper | Before, ours | After, paper | After, ours |
|---|---:|---:|---:|---:|
| GHAP | 15.32 / 0.464 | 15.32 / 0.465 | 26.58 / 0.258 | 26.43 / 0.259 |
| MW2 | 14.39 / 0.472 | 14.39 / 0.471 | 26.59 / 0.256 | 26.52 / 0.256 |
| LSMT2,G | 13.20 / 0.534 | 13.16 / 0.534 | 26.48 / 0.257 | 26.44 / 0.258 |
| LSMT2,G1D | 11.96 / 0.555 | 11.96 / 0.555 | 26.50 / 0.256 | 26.40 / 0.257 |
| LSMT1,B | 17.56 / 0.428 | 17.56 / 0.428 | 26.61 / 0.251 | 26.57 / 0.251 |
| LSMT1,B1D | 17.54 / 0.428 | 17.54 / 0.428 | 26.58 / 0.251 | 26.52 / 0.251 |

**What holds**: LSMT1,B and LSMT1,B1D are clearly ahead before fine-tuning and have the lowest mean LPIPS after it.

**What is within noise**: mean PSNR after fine-tuning spans only 0.14 dB across methods in the paper and 0.17 dB here, and the order changes. Paper: LSMT1,B, MW2, GHAP, LSMT1,B1D, LSMT2,G1D, LSMT2,G. Ours: LSMT1,B, LSMT1,B1D, MW2, LSMT2,G, GHAP, LSMT2,G1D.

**Full model with the same extra fine-tuning** (not in the paper): 26.75 dB / 0.881 / 0.206 (PSNR / SSIM / LPIPS), above every compressed model. The paper's Full model row is the 15k model without the extra 15k steps.

### Table 5a: before fine-tuning

| Scene | Method | PSNR paper | PSNR ours | diff (dB) | SSIM paper | SSIM ours | LPIPS paper | LPIPS ours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Truck | GHAP | 14.07 | 14.12 | +0.05 | 0.514 | 0.516 | 0.467 | 0.466 |
| Truck | MW2 | 13.17 | 13.17 | +0.00 | 0.474 | 0.474 | 0.471 | 0.471 |
| Truck | LSMT2,G | 12.39 | 12.37 | -0.02 | 0.397 | 0.396 | 0.531 | 0.531 |
| Truck | LSMT2,G1D | 11.38 | 11.38 | +0.00 | 0.360 | 0.360 | 0.541 | 0.541 |
| Truck | LSMT1,B | 15.36 | 15.35 | -0.01 | 0.551 | 0.550 | 0.434 | 0.434 |
| Truck | LSMT1,B1D | 15.40 | 15.40 | +0.00 | 0.553 | 0.553 | 0.432 | 0.432 |
| Train | GHAP | 13.35 | 13.44 | +0.09 | 0.472 | 0.475 | 0.507 | 0.508 |
| Train | MW2 | 12.63 | 12.63 | +0.00 | 0.439 | 0.439 | 0.510 | 0.509 |
| Train | LSMT2,G | 11.81 | 11.84 | +0.03 | 0.367 | 0.368 | 0.571 | 0.570 |
| Train | LSMT2,G1D | 11.21 | 11.21 | +0.00 | 0.343 | 0.343 | 0.577 | 0.577 |
| Train | LSMT1,B | 14.71 | 14.71 | +0.00 | 0.512 | 0.512 | 0.468 | 0.468 |
| Train | LSMT1,B1D | 14.77 | 14.77 | +0.00 | 0.512 | 0.512 | 0.467 | 0.467 |
| Playroom | GHAP | 16.02 | 15.88 | -0.14 | 0.742 | 0.740 | 0.456 | 0.458 |
| Playroom | MW2 | 14.71 | 14.71 | +0.00 | 0.702 | 0.702 | 0.478 | 0.478 |
| Playroom | LSMT2,G | 13.51 | 13.50 | -0.01 | 0.638 | 0.638 | 0.537 | 0.538 |
| Playroom | LSMT2,G1D | 11.44 | 11.44 | +0.00 | 0.567 | 0.567 | 0.592 | 0.592 |
| Playroom | LSMT1,B | 19.50 | 19.51 | +0.01 | 0.773 | 0.772 | 0.410 | 0.410 |
| Playroom | LSMT1,B1D | 19.44 | 19.44 | +0.00 | 0.771 | 0.771 | 0.412 | 0.412 |
| DrJohnson | GHAP | 17.85 | 17.83 | -0.02 | 0.730 | 0.729 | 0.427 | 0.428 |
| DrJohnson | MW2 | 17.05 | 17.05 | +0.00 | 0.701 | 0.701 | 0.428 | 0.428 |
| DrJohnson | LSMT2,G | 15.07 | 14.95 | -0.12 | 0.578 | 0.572 | 0.496 | 0.497 |
| DrJohnson | LSMT2,G1D | 13.81 | 13.81 | +0.00 | 0.514 | 0.514 | 0.509 | 0.509 |
| DrJohnson | LSMT1,B | 20.66 | 20.66 | +0.00 | 0.770 | 0.770 | 0.399 | 0.399 |
| DrJohnson | LSMT1,B1D | 20.55 | 20.55 | +0.00 | 0.768 | 0.768 | 0.400 | 0.400 |

### Table 5b: after 15k fine-tuning steps

| Scene | Method | PSNR paper | PSNR ours | diff (dB) | SSIM paper | SSIM ours | LPIPS paper | LPIPS ours |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Truck | Full model (15k) | 24.87 | 24.87 | +0.00 | 0.877 | 0.877 | 0.158 | 0.158 |
| Truck | GHAP | 25.01 | 24.97 | -0.04 | 0.860 | 0.859 | 0.209 | 0.210 |
| Truck | MW2 | 25.01 | 24.98 | -0.03 | 0.860 | 0.860 | 0.206 | 0.207 |
| Truck | LSMT2,G | 24.81 | 24.76 | -0.05 | 0.855 | 0.854 | 0.211 | 0.213 |
| Truck | LSMT2,G1D | 24.88 | 24.78 | -0.10 | 0.856 | 0.855 | 0.210 | 0.211 |
| Truck | LSMT1,B | 25.10 | 25.05 | -0.05 | 0.864 | 0.863 | 0.197 | 0.198 |
| Truck | LSMT1,B1D | 25.07 | 25.03 | -0.04 | 0.864 | 0.864 | 0.197 | 0.198 |
| Train | Full model (15k) | 21.30 | 21.30 | +0.00 | 0.799 | 0.799 | 0.231 | 0.231 |
| Train | GHAP | 21.88 | 21.40 | -0.48 | 0.779 | 0.775 | 0.282 | 0.285 |
| Train | MW2 | 21.84 | 21.68 | -0.16 | 0.778 | 0.777 | 0.282 | 0.283 |
| Train | LSMT2,G | 21.57 | 21.48 | -0.09 | 0.777 | 0.775 | 0.283 | 0.284 |
| Train | LSMT2,G1D | 21.74 | 21.55 | -0.19 | 0.778 | 0.777 | 0.281 | 0.282 |
| Train | LSMT1,B | 21.79 | 21.70 | -0.09 | 0.782 | 0.781 | 0.278 | 0.278 |
| Train | LSMT1,B1D | 21.64 | 21.53 | -0.11 | 0.781 | 0.780 | 0.278 | 0.279 |
| Playroom | Full model (15k) | 30.23 | 30.23 | +0.00 | 0.912 | 0.912 | 0.253 | 0.253 |
| Playroom | GHAP | 30.16 | 30.10 | -0.06 | 0.908 | 0.909 | 0.271 | 0.272 |
| Playroom | MW2 | 30.16 | 30.16 | +0.00 | 0.908 | 0.908 | 0.270 | 0.269 |
| Playroom | LSMT2,G | 30.14 | 30.16 | +0.02 | 0.908 | 0.908 | 0.269 | 0.269 |
| Playroom | LSMT2,G1D | 30.03 | 30.02 | -0.01 | 0.908 | 0.908 | 0.270 | 0.270 |
| Playroom | LSMT1,B | 30.11 | 30.15 | +0.04 | 0.909 | 0.909 | 0.266 | 0.266 |
| Playroom | LSMT1,B1D | 30.16 | 30.13 | -0.03 | 0.909 | 0.909 | 0.266 | 0.266 |
| DrJohnson | Full model (15k) | 28.99 | 28.99 | +0.00 | 0.905 | 0.905 | 0.253 | 0.253 |
| DrJohnson | GHAP | 29.28 | 29.26 | -0.02 | 0.903 | 0.903 | 0.268 | 0.268 |
| DrJohnson | MW2 | 29.34 | 29.26 | -0.08 | 0.902 | 0.902 | 0.266 | 0.266 |
| DrJohnson | LSMT2,G | 29.39 | 29.36 | -0.03 | 0.904 | 0.904 | 0.264 | 0.265 |
| DrJohnson | LSMT2,G1D | 29.33 | 29.26 | -0.07 | 0.904 | 0.904 | 0.263 | 0.264 |
| DrJohnson | LSMT1,B | 29.45 | 29.37 | -0.08 | 0.903 | 0.903 | 0.262 | 0.262 |
| DrJohnson | LSMT1,B1D | 29.45 | 29.40 | -0.05 | 0.904 | 0.904 | 0.262 | 0.262 |

### Full model after 15k further steps (30k in total)

| Scene | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|
| Truck | 25.46 | 0.885 | 0.143 |
| Train | 21.85 | 0.822 | 0.197 |
| Playroom | 30.22 | 0.910 | 0.245 |
| DrJohnson | 29.45 | 0.906 | 0.239 |

### Compression time (s, H100)

Table 5 reports no times; these are from this run. MW2 and GHAP work on 2k spatial blocks, the LSMT methods on the whole scene.

| Method | Truck | Train | Playroom | DrJohnson |
|---|---:|---:|---:|---:|
| GHAP | 6 | 6 | 6 | 6 |
| MW2 | 124 | 72 | 118 | 234 |
| LSMT2,G | 106 | 56 | 95 | 160 |
| LSMT2,G1D | 104 | 55 | 94 | 157 |
| LSMT1,B | 185 | 97 | 165 | 279 |
| LSMT1,B1D | 110 | 58 | 98 | 164 |
