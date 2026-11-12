"""The typed tree walk's kernel from dependency-parsed text: rows are latent states, estimated as (word, its own
relation); columns are what a state emits one edge away, its head ("u", own relation, head word) and each dependent
("d", relation, dependent word). Factored as positive PMI with the context distribution smoothed (P(c)^0.75), its
singular values split evenly (Levy, Goldberg & Dagan 2015); the row factor is the predicted code of each state."""
from collections import Counter

import numpy as np
import torch


def kernel_counts(sentences):
    """Counter of (row, column) over every edge of every sentence; words lowercased."""
    c = Counter()
    for s in sentences:
        w = [x.lower() for x in s["words"]]
        for j, (h, r) in enumerate(zip(s["heads"], s["rels"])):
            if h < 0:
                continue
            c[(w[j], r), ("u", r, w[h])] += 1
            c[(w[h], s["rels"][h]), ("d", r, w[j])] += 1
    return c


def factor(counts, min_count, d, cds=0.75, device=None):
    """``(codes, index)``: the row factor U sqrt(S) of the PPMI of rows and columns seen at least ``min_count``
    times, and {row: index}."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rc, cc = Counter(), Counter()
    for (r, c), n in counts.items():
        rc[r] += n; cc[c] += n
    rows = [r for r, n in rc.items() if n >= min_count]; cols = [c for c, n in cc.items() if n >= min_count]
    ri, ci = {r: i for i, r in enumerate(rows)}, {c: i for i, c in enumerate(cols)}
    cells = [(ri[r], ci[c], n) for (r, c), n in counts.items() if r in ri and c in ci]
    I, J, V = (torch.tensor(x, device=device) for x in zip(*cells)); V = V.float()
    Z = V.sum(); pw = torch.zeros(len(rows), device=device).index_add_(0, I, V) / Z
    pc = torch.zeros(len(cols), device=device).index_add_(0, J, V) ** cds; pc = pc / pc.sum()
    ppmi = torch.log((V / Z) / (pw[I] * pc[J])).clamp(min=0); keep = ppmi > 0
    P = torch.sparse_coo_tensor(torch.stack([I[keep], J[keep]]), ppmi[keep], (len(rows), len(cols))).coalesce()
    U, S, _ = torch.svd_lowrank(P, q=d + 20, niter=6)
    return (U[:, :d] * S[:d].sqrt()).cpu().numpy(), ri


def instance_map(codes, index, sentences, target):
    """(d_code, d_target) least-squares map, with intercept, from each word instance's row code to its target vector
    ``target(i, s, j)`` (None to skip); the map between the two spaces, fit on instances and not on any direction."""
    X, Y = [], []
    for i, s in enumerate(sentences):
        w = [x.lower() for x in s["words"]]
        for j, r in enumerate(s["rels"]):
            k, y = index.get((w[j], r)), target(i, s, j)
            if k is not None and y is not None:
                X.append(codes[k]); Y.append(y)
    X, Y = np.array(X), np.array(Y)
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0][:-1]


def relation_directions(codes, index, sentences, relations):
    """{relation: mean over its edges of code(head's row) - code(dependent's row)}, over edges whose two rows exist."""
    out = {r: [] for r in relations}
    for s in sentences:
        w = [x.lower() for x in s["words"]]
        for j, (h, r) in enumerate(zip(s["heads"], s["rels"])):
            if h >= 0 and r in out:
                a, b = index.get((w[h], s["rels"][h])), index.get((w[j], r))
                if a is not None and b is not None:
                    out[r].append(codes[a] - codes[b])
    return {r: np.mean(v, 0) for r, v in out.items() if v}
