"""Balanced KD-tree blocks (GHAP's "pens"): median splits cycling over x, y, z.

level 10 gives 1024 blocks (about 2k Gaussians each on Tanks&Temples), level 0 the whole scene.
"""
import torch


def kd_blocks(means, level):
    """Block id of every Gaussian (int64, values in [0, 2**level))."""
    block = torch.zeros(len(means), dtype=torch.long, device=means.device)

    def split(idx, depth, b):
        if depth == level or len(idx) <= 1:
            block[idx] = b << (level - depth)
            return
        order = torch.argsort(means[idx, depth % 3].float(), stable=True)  # float32, as GHAP
        half = len(idx) // 2
        split(idx[order[:half]], depth + 1, 2 * b)
        split(idx[order[half:]], depth + 1, 2 * b + 1)

    split(torch.arange(len(means), device=means.device), 0, 0)
    return block
