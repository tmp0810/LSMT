"""Gaussian Splatting scenes as Gaussian mixtures.

A trained 3DGS scene is stored as a PLY file whose vertices are the Gaussians. We read it as a raw
structured array (every attribute is kept, so colours are carried over unchanged) and expose the
mixture view used by the compression code: weights = opacity, means = positions, covariances
R diag(s^2) R^T built from the stored log-scales and quaternions.
"""
import numpy as np
import torch
from plyfile import PlyData, PlyElement

EIGH_CHUNK = 4096  # some cuSOLVER builds reject larger batches of 3x3 eigendecompositions


def eigh(A):
    """torch.linalg.eigh in chunks (identical result)."""
    if A.shape[0] <= EIGH_CHUNK or not A.is_cuda:
        return torch.linalg.eigh(A)
    parts = [torch.linalg.eigh(A[s:s + EIGH_CHUNK]) for s in range(0, A.shape[0], EIGH_CHUNK)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def read_ply(path):
    """Raw vertex array of a 3DGS PLY file."""
    return PlyData.read(path).elements[0].data


def write_ply(path, vertices):
    PlyData([PlyElement.describe(vertices, "vertex")]).write(path)


def quat_to_rot(q):
    """Rotation matrices from (w, x, y, z) quaternions (3DGS convention)."""
    q = q / q.norm(dim=-1, keepdim=True)
    r, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def rot_to_quat(R):
    """(w, x, y, z) quaternions of proper rotation matrices (numerically robust branch selection)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    cand = torch.stack([
        torch.stack([1 + m00 + m11 + m22, R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1),
        torch.stack([R[:, 2, 1] - R[:, 1, 2], 1 + m00 - m11 - m22, R[:, 1, 0] + R[:, 0, 1], R[:, 0, 2] + R[:, 2, 0]], -1),
        torch.stack([R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] + R[:, 0, 1], 1 - m00 + m11 - m22, R[:, 2, 1] + R[:, 1, 2]], -1),
        torch.stack([R[:, 1, 0] - R[:, 0, 1], R[:, 0, 2] + R[:, 2, 0], R[:, 2, 1] + R[:, 1, 2], 1 - m00 - m11 + m22], -1),
    ], 1)                                                       # (n, 4 candidates, 4)
    k = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1).argmax(-1)
    q = cand[torch.arange(len(R), device=R.device), k]
    return q / q.norm(dim=-1, keepdim=True)


def mixture(vertices, device="cuda"):
    """(weights, means, covariances) in float64; weights are opacities (not normalised)."""
    f = lambda *names: torch.from_numpy(np.stack([vertices[n] for n in names], -1).astype(np.float64)).to(device)
    mu = f("x", "y", "z")
    scale = torch.exp(f("scale_0", "scale_1", "scale_2"))
    R = quat_to_rot(f("rot_0", "rot_1", "rot_2", "rot_3"))
    M = R * scale[:, None, :]
    op = torch.sigmoid(f("opacity")[:, 0])
    return op, mu, M @ M.transpose(1, 2)


def decompose(cov, min_eig=1e-6):
    """Covariance -> (scales, quaternions); eigenvalues floored at min_eig as in GHAP."""
    ev, V = eigh(cov)
    V = torch.where((torch.det(V) < 0)[:, None, None], -V, V)
    return ev.clamp_min(min_eig).sqrt(), rot_to_quat(V)


def compressed_vertices(vertices, keep, means, covs):
    """New PLY rows: geometry from (means, covs), colour and opacity copied from source rows `keep`."""
    out = vertices[keep.cpu().numpy()].copy()
    scale, quat = decompose(covs)
    m, s, q = means.float().cpu().numpy(), scale.log().float().cpu().numpy(), quat.float().cpu().numpy()
    for k, n in enumerate("xyz"):
        out[n] = m[:, k]
    for k in range(3):
        out[f"scale_{k}"] = s[:, k]
    for k in range(4):
        out[f"rot_{k}"] = q[:, k]
    for n in ("nx", "ny", "nz"):
        if n in out.dtype.names:
            out[n] = 0
    return out
