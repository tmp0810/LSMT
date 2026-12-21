"""Compress a trained 3DGS scene (PLY) to a fraction of its Gaussians.

    python -m experiments.gs_compression.compress --input scene.ply --output out.ply              # ours, whole scene
    python -m experiments.gs_compression.compress ... --plan exact --level 10                      # exact MW2 k-means, 2k blocks
    python -m experiments.gs_compression.compress ... --plan ghap --level 10 --ghap_repo GHAP     # GHAP baseline

The scene is split into 2**level KD blocks (level 0 = whole scene). In each block the Gaussians are rescaled to
a unit box, a random `ratio` of them initialise the components, and the mixture is reduced with k-means for
free-weight MW2, using the lifted (LSMT) or the exact plan step, or GHAP's own sampler. Each compressed Gaussian
takes its geometry from its component and its colour and opacity from the member closest to its mean
(GHAP, Algorithm 2). Empty components are dropped. A JSON log with timings is written next to the output.
"""
import argparse
import json
import os
import sys
import time

import torch

from . import gaussians as gs
from .blocks import kd_blocks
from .lifted_kmeans import free_mw2, reduce_mixture


def nearest_member(mu, centres, assign):
    """For every component, the index of its member whose mean is closest to the component mean."""
    d = (mu - centres[assign]).square().sum(-1)
    order = torch.argsort(d)
    order = order[torch.argsort(assign[order], stable=True)]
    a = assign[order]
    first = torch.ones_like(a, dtype=torch.bool)
    first[1:] = a[1:] != a[:-1]
    keep = torch.full((int(assign.max()) + 1,), -1, dtype=torch.long, device=mu.device)
    keep[a[first]] = order[first]
    return keep


def _import_ghap_sampler():
    """GHAP's GMM_Sampler. gmm_sampler.py imports pytorch3d only for quaternion helpers it does not use here."""
    import types
    try:
        import pytorch3d.transforms  # noqa: F401
    except ImportError:
        stub = types.ModuleType("pytorch3d.transforms")
        stub.matrix_to_quaternion = lambda m: gs.rot_to_quat(m)
        stub.quaternion_to_matrix = lambda q: gs.quat_to_rot(q)
        sys.modules.setdefault("pytorch3d", types.ModuleType("pytorch3d")).transforms = stub
        sys.modules["pytorch3d.transforms"] = stub
    from gmm_sampler import GMM_Sampler
    return GMM_Sampler


def ghap_reduce(w, mu, cov, k, seed):
    """GHAP baseline: its own k-means with cost |m - m'|^2 + |S - S'|_F^2 (one KD block)."""
    smp = _import_ghap_sampler()(mu.cpu().numpy(), cov.cpu().numpy(), w.cpu().numpy(), k, random_state=seed)
    smp.iterative()
    cm = smp.reduced_means.double().cuda()
    cc = smp.reduced_covs.double().cuda()
    assign = getattr(smp, "assign", None)
    if assign is None:  # released GHAP does not keep the assignment: recompute it with GHAP's cost
        d = torch.cdist(mu, cm).square() + torch.cdist(cov.reshape(-1, 9), cc.reshape(-1, 9)).square()
        assign = d.argmin(1)
    ev, V = torch.linalg.eigh(0.5 * (cc + cc.transpose(1, 2)))
    cc = (V * ev.clamp_min(1e-10).unsqueeze(-2)) @ V.transpose(1, 2)
    return cm, cc, assign.cuda()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="trained 3DGS point_cloud.ply")
    p.add_argument("--output", required=True, help="compressed PLY")
    p.add_argument("--plan", choices=["lifted", "exact", "ghap"], default="lifted")
    p.add_argument("--projection", choices=["Mix", "SMix", "B", "B1D"], default="B1D",
                   help="LSMT projection (paper: G, G1D, B, B1D)")
    p.add_argument("--slices", type=int, default=100, help="L, slices per iteration")
    p.add_argument("--ratio", type=float, default=0.1, help="fraction of Gaussians kept")
    p.add_argument("--level", type=int, default=0, help="KD blocks = 2**level (0 = whole scene)")
    p.add_argument("--max_iter", type=int, default=30)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--score", action="store_true", help="also compute exact free-weight MW2^2 per block (slow)")
    p.add_argument("--ghap_repo", default=os.environ.get("GHAP_REPO"), help="GHAP checkout, for --plan ghap")
    a = p.parse_args(argv)
    if a.plan == "ghap":
        if not a.ghap_repo:
            p.error("--plan ghap needs --ghap_repo (https://github.com/DrunkenPoet/GHAP)")
        sys.path.insert(0, os.path.abspath(a.ghap_repo))
    torch.set_grad_enabled(False)

    verts = gs.read_ply(a.input)
    op, mu_all, cov_all = gs.mixture(verts)
    eye = torch.eye(3, dtype=torch.float64, device="cuda")
    block = kd_blocks(mu_all, a.level)
    out_mu, out_cov, out_keep, log = [], [], [], []
    for b in range(1 << a.level):
        idx = torch.where(block == b)[0]
        n = len(idx)
        if n == 0:
            continue
        mu, cov, ob = mu_all[idx], cov_all[idx], op[idx]
        center, scale = mu.mean(0), (mu - mu.mean(0)).abs().max()
        mu = (mu - center) / scale
        cov = 0.5 * (cov + cov.transpose(1, 2)) / scale ** 2 + 1e-10 * eye
        w = ob / ob.sum()
        k = max(1, int(round(a.ratio * n)))
        pick = torch.randperm(n, generator=torch.Generator().manual_seed(a.seed))[:k].cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if a.plan == "ghap":
            cm, cc, assign = ghap_reduce(w, mu, cov, k, a.seed)
            iters = -1
        else:
            cm, cc, assign, _, iters = reduce_mixture(w, mu, cov, mu[pick], cov[pick], a.plan, a.projection,
                                                      a.slices, a.max_iter, a.tol, a.seed + 1000 * b)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        used = torch.unique(assign)
        remap = torch.full((len(cm),), -1, dtype=torch.long, device=cm.device)
        remap[used] = torch.arange(len(used), device=cm.device)
        cm, cc, assign = cm[used], cc[used], remap[assign]
        entry = dict(block=b, n=n, k=len(cm), seconds=sec, iterations=iters)
        if a.score:
            entry["mw2_sq"] = free_mw2(w, mu, cov, cm, cc) * float(scale) ** 2
        log.append(entry)
        out_keep.append(idx[nearest_member(mu, cm, assign)])
        out_mu.append(cm * scale + center)
        out_cov.append(cc * scale ** 2)
        if b % max(1, (1 << a.level) // 8) == 0:
            print(f"block {b + 1}/{1 << a.level}: {n} -> {len(cm)} in {sec:.2f}s ({iters} it)", flush=True)

    rows = gs.compressed_vertices(verts, torch.cat(out_keep), torch.cat(out_mu), torch.cat(out_cov))
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    gs.write_ply(a.output, rows)
    total = sum(e["seconds"] for e in log)
    summary = dict(input=a.input, output=a.output, args=vars(a), n_in=len(verts), n_out=len(rows),
                   compression_seconds=total, blocks=log)
    with open(os.path.splitext(a.output)[0] + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{len(verts)} -> {len(rows)} Gaussians, compression time {total:.1f}s, saved {a.output}")


if __name__ == "__main__":
    main()
