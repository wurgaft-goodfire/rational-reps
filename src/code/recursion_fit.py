"""The typed tree walk's form fit to per-word codes: code(word) = c(word class) + alpha code(head) + v(relation),
with alpha a scalar on a grid and c, v fitted by backfitting their means; scored by cross-validated R^2 over
sentences. Runs on the GPU when there is one."""
import numpy as np
import torch


def _fit(Y, H, groups, alpha, idx, sweeps=6):
    """Backfit the group means of Y - alpha H over the rows ``idx``; returns {name: (n_levels, d) means}."""
    R = Y[idx] - alpha * H[idx]; comp = {k: torch.zeros(int(g.max()) + 1, Y.shape[1], device=Y.device) for k, g in groups.items()}
    count = {k: torch.bincount(g[idx], minlength=len(comp[k])).clamp(min=1)[:, None].float() for k, g in groups.items()}
    for _ in range(sweeps):
        for k, g in groups.items():
            other = sum(comp[o][groups[o][idx]] for o in groups if o != k) if len(groups) > 1 else 0
            comp[k] = torch.zeros_like(comp[k]).index_add_(0, g[idx], R - other) / count[k]
    return comp


def recursion_fit(Y, H, groups, sentence_of, alphas=(0.0,), folds=5, seed=0):
    """``Y`` (n, d) codes of words that have a head, ``H`` (n, d) their heads' codes, ``groups`` {name: (n,) level
    ids}, ``sentence_of`` (n,) sentence ids for the folds. Returns (best alpha, its cross-validated R^2, the
    components fitted on all rows, as numpy)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Y = torch.as_tensor(np.asarray(Y, np.float32), device=dev); H = torch.as_tensor(np.asarray(H, np.float32), device=dev)
    Y = Y - Y.mean(0); H = H - H.mean(0)
    groups = {k: torch.as_tensor(np.asarray(g), device=dev) for k, g in groups.items()}
    sid = np.unique(sentence_of); fold = dict(zip(sid, np.random.default_rng(seed).permutation(len(sid)) % folds))
    f = torch.as_tensor(np.array([fold[s] for s in sentence_of]), device=dev); tot = (Y ** 2).sum(); best = None
    for a in alphas:
        err = 0.0
        for k in range(folds):
            tr, te = torch.nonzero(f != k).squeeze(1), torch.nonzero(f == k).squeeze(1)
            comp = _fit(Y, H, groups, a, tr)
            err += float(((Y[te] - a * H[te] - sum(comp[g][groups[g][te]] for g in groups)) ** 2).sum())
        r2 = 1 - err / float(tot)
        if best is None or r2 > best[1]:
            best = (a, r2)
    comp = _fit(Y, H, groups, best[0], torch.arange(len(Y), device=dev))
    return best[0], best[1], {k: v.cpu().numpy() for k, v in comp.items()}
