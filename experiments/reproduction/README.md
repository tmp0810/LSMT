# Reproducing Tables 1-4

Run the four paper presets (CPU is fine; see the main README for details):

```bash
python -m experiments.intro.run --L 100 --output-dir results/intro
python -m experiments.color_transfer.wikiart_sweep --config experiments/color_transfer/configs/wikiart_shared_kernel.json --output-dir results/color_transfer
python -m experiments.barycenter.simple_initialization_grid --config experiments/barycenter/configs/simple_initialization_grid.json --output-dir results/barycenter
python -m experiments.texture.run --config experiments/texture/configs/paper.json --output-dir results/texture
```

Then compare with the published tables:

```bash
python experiments/reproduction/compare.py results comparison.md
```

`comparison.md` in this folder is our run: quality metrics match the paper to 5 digits
(Tables 1, 4) or within 0.7% (Tables 2-3); times depend on hardware.
