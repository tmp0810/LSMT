"""Mixture reduction under MW2 with a lifted plan step (sliced k-means with the Bures-Wasserstein cost).

Reducing mu = sum_i a_i N(m_i, S_i) to K components with free weights is
    min_phi  min_{pi >= 0, pi 1 = a}  sum_ij pi_ij c_ij,     c_ij = W2^2(N_i, N'_j),
i.e. k-means with the cost W2^2: a plan step (each source to its cheapest component) and a barycenter step
(each component to the weighted mean and Bures barycenter of its sources; weight = their total mass).

The exact plan step needs all K0*K1 costs. The lifted plan step solves it on random 1D projections instead
(the LSMT projections Mix, SMix, B, B1D): with free target weights the 1D plan sends each source to its nearest
component on the line, T_s(i). Lifting gives the pairs (i, T_s(i)); each source keeps the cheapest of them over
the L slices (and its current component), scored with the true W2^2. Cost per iteration: K0 (L + 1) W2^2
evaluations instead of K0 K1. The k-means cost never increases and always lies between the exact free-weight
MW2^2 of the current components and the per-source minimum LSMT.
"""
import math

import torch

import lsmt.projections as lproj
from .gaussians import eigh

PAIR_BATCH = 1 << 21
PROJ_CHUNK = 4096


# ---------------------------------------------------------------- Bures-Wasserstein geometry
def sqrtm_psd(C):
    ev, V = eigh(C)
    return (V * ev.clamp_min(0).sqrt().unsqueeze(-2)) @ V.transpose(-1, -2)


def eigvalsh3(A):
    """Closed-form eigenvalues of symmetric 3x3 matrices (any batch size), ascending."""
    a00, a11, a22 = A[..., 0, 0], A[..., 1, 1], A[..., 2, 2]
    a01, a02, a12 = A[..., 0, 1], A[..., 0, 2], A[..., 1, 2]
    q = (a00 + a11 + a22) / 3
    p1 = a01 ** 2 + a02 ** 2 + a12 ** 2
    p = (((a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2 * p1) / 6).sqrt()
    ps = p.clamp_min(torch.finfo(A.dtype).tiny)
    b00, b11, b22, b01, b02, b12 = (a00 - q) / ps, (a11 - q) / ps, (a22 - q) / ps, a01 / ps, a02 / ps, a12 / ps
    det = b00 * (b11 * b22 - b12 ** 2) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
    phi = torch.acos((det / 2).clamp(-1, 1)) / 3
    e1 = q + 2 * p * torch.cos(phi)
    e3 = q + 2 * p * torch.cos(phi + 2 * torch.pi / 3)
    return torch.stack([e3, 3 * q - e1 - e3, e1], -1)


def w2_pairs(mu_s, cov_s, root_s, mu_t, cov_t, i, j):
    """W2^2(N(mu_s[i], cov_s[i]), N(mu_t[j], cov_t[j])) for the listed pairs; root_s = cov_s^(1/2)."""
    out = mu_s.new_empty(i.numel())
    for s in range(0, i.numel(), PAIR_BATCH):
        a, b = i[s:s + PAIR_BATCH], j[s:s + PAIR_BATCH]
        mid = root_s[a] @ cov_t[b] @ root_s[a]
        cross = eigvalsh3(0.5 * (mid + mid.transpose(-1, -2))).clamp_min(0).sqrt().sum(-1)
        tr = torch.diagonal(cov_s[a] + cov_t[b], dim1=-2, dim2=-1).sum(-1)
        out[s:s + PAIR_BATCH] = ((mu_s[a] - mu_t[b]).square().sum(-1) + tr - 2 * cross).clamp_min(0)
    return out


def bures_barycenter(w, mu, cov, assign, m, cov_init, iters=5, min_eig=1e-10):
    """Weights, weighted means and Bures barycenters of the clusters given by `assign` (fixed-point iteration
    of Alvarez-Esteban et al. 2016, warm-started at cov_init)."""
    W = torch.zeros(m, dtype=w.dtype, device=w.device).index_add_(0, assign, w)
    Wc = W.clamp_min(1e-300)
    mean = torch.zeros(m, 3, dtype=w.dtype, device=w.device).index_add_(0, assign, w[:, None] * mu) / Wc[:, None]
    S = cov_init.clone()
    for _ in range(iters):
        R = sqrtm_psd(S)
        T = sqrtm_psd(R[assign] @ cov @ R[assign])
        M = torch.zeros_like(S).index_add_(0, assign, w[:, None, None] * T) / Wc[:, None, None]
        ev, V = eigh(R)
        Rinv = (V / ev.clamp_min(1e-150).unsqueeze(-2)) @ V.transpose(-1, -2)
        S = Rinv @ M @ M @ Rinv
        ev, V = eigh(0.5 * (S + S.transpose(-1, -2)))
        S = (V * ev.clamp_min(min_eig).unsqueeze(-2)) @ V.transpose(-1, -2)
    return W, mean, S


# ---------------------------------------------------------------- projections
def project_busemann(mu, cov, bank):
    """Busemann projection B of the LSMT paper (same formula as distribution_proj.project_busemann, with
    closed-form 3x3 eigenvalues and large batches)."""
    v, S = bank.mean_directions, bank.tangent_matrices
    L = bank.count
    cross = mu.new_empty(len(mu) * L)
    for s in range(0, cross.numel(), PAIR_BATCH):
        idx = torch.arange(s, min(s + PAIR_BATCH, cross.numel()), device=mu.device)
        k, l = idx // L, idx % L
        mid = S[l] @ cov[k] @ S[l]
        cross[s:s + len(idx)] = eigvalsh3(0.5 * (mid + mid.transpose(-1, -2))).clamp_min(0).sqrt().sum(-1)
    off = torch.diagonal(S, dim1=-2, dim2=-1).sum(-1)
    return -(mu @ v.T) + off - cross.reshape(len(mu), L)


def project(mu, cov, bank, kind):
    """(K, L) projections of K Gaussians onto the L slices of `bank` (each component independently)."""
    if kind == "B":
        return project_busemann(mu, cov, bank)
    return torch.cat([lproj.project_gaussians(mu[s:s + PROJ_CHUNK], cov[s:s + PROJ_CHUNK], bank, kind)
                      for s in range(0, len(mu), PROJ_CHUNK)])


# ---------------------------------------------------------------- plan steps
def plan_exact(src, root, mu_t, cov_t):
    """Exact plan step: argmin_j c_ij for every source (all K0*K1 costs, evaluated in batches)."""
    mu_s, cov_s = src
    n, m = len(mu_s), len(mu_t)
    best = torch.empty(n, dtype=torch.long, device=mu_t.device)
    cost = torch.empty(n, dtype=mu_t.dtype, device=mu_t.device)
    rows = max(1, PAIR_BATCH // m)
    for s in range(0, n, rows):
        r = torch.arange(s, min(s + rows, n), device=mu_t.device)
        i, j = r.repeat_interleave(m), torch.arange(m, device=mu_t.device).repeat(len(r))
        cost[r], best[r] = w2_pairs(mu_s, cov_s, root, mu_t, cov_t, i, j).reshape(len(r), m).min(1)
    return best, cost


def plan_lifted(src, root, mu_t, cov_t, kind, L, seed, current=None):
    """Lifted plan step: on each of L slices, every source proposes its nearest component on the line
    (the optimal free-weight 1D plan); each source keeps the proposal (or its current component) with the
    smallest true W2^2."""
    mu_s, cov_s = src
    n, dev = len(mu_s), mu_t.device
    bank = lproj.sample_projection_bank(3, L, kind=kind, seed=seed, device=dev, dtype=mu_t.dtype)
    ps, pt = project(mu_s, cov_s, bank, kind), project(mu_t, cov_t, bank, kind)
    vals, order = torch.sort(pt, dim=0)                                  # (m, L)
    q, v = ps.T.contiguous(), vals.T.contiguous()                        # (L, n), (L, m)
    k = torch.searchsorted(v, q)
    lo, hi = (k - 1).clamp(0, v.shape[1] - 1), k.clamp(0, v.shape[1] - 1)
    nearest = torch.where((q - v.gather(1, lo)).abs() <= (v.gather(1, hi) - q).abs(), lo, hi)
    cand = order.T.gather(1, nearest).T                                  # (n, L): T_s(i)
    c = w2_pairs(mu_s, cov_s, root, mu_t, cov_t, torch.arange(n, device=dev).repeat_interleave(L),
                 cand.reshape(-1)).reshape(n, L)
    if current is not None:
        cc = w2_pairs(mu_s, cov_s, root, mu_t, cov_t, torch.arange(n, device=dev), current)
        cand, c = torch.cat([cand, current[:, None]], 1), torch.cat([c, cc[:, None]], 1)
    cost, pick = c.min(1)
    return cand.gather(1, pick[:, None]).squeeze(1), cost


# ---------------------------------------------------------------- k-means
def reduce_mixture(w, mu, cov, init_mu, init_cov, plan="lifted", kind="B1D", L=100, max_iter=30, tol=1e-4,
                   seed=0, bary_iters=5):
    """k-means for free-weight MW2. w: (n,) weights summing to 1; init_*: starting components.
    plan: 'lifted' (LSMT plan step) or 'exact'. Returns (means, covs, assign, history, iterations)."""
    root = sqrtm_psd(cov)
    src = (mu, cov)
    cm, cc = init_mu.clone(), init_cov.clone()
    m = len(cm)
    assign, hist, prev = None, [], math.inf
    for it in range(max_iter):
        if plan == "exact":
            assign, cost = plan_exact(src, root, cm, cc)
        else:
            assign, cost = plan_lifted(src, root, cm, cc, kind, L, seed + it, assign)
        obj = float((w * cost).sum())
        hist.append(obj)
        used = torch.zeros(m, dtype=torch.bool, device=mu.device)
        used[assign] = True
        empty = torch.where(~used)[0]
        if len(empty):                                       # re-seed empty components at the worst-served sources
            assign = assign.clone()
            assign[torch.topk(w * cost, len(empty)).indices] = empty
        _, cm, cc = bures_barycenter(w, mu, cov, assign, m, cc, bary_iters)
        if prev - obj <= tol * obj:
            break
        prev = obj
    return cm, cc, assign, hist, it + 1


def free_mw2(w, mu, cov, cm, cc):
    """Exact free-weight MW2^2 = sum_i w_i min_j W2^2 (w normalised)."""
    _, cost = plan_exact((mu, cov), sqrtm_psd(cov), cm, cc)
    return float((w / w.sum() * cost).sum())
