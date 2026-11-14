"""The dependency-parsing kernel from a probabilistic parser: for every word in its sentence, the parser's
(calibrated) probability of each head and relation, summed by the head's class (upward: "I am the nsubj of a
VERB"), and the expected number of its dependents by relation and class (downward: "I have 0.9 det dependents that
are 'the'"). The row is the word in its full context; nothing about its own relation is given."""
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar


def kernel_rows(sentence, head_logp, rel_logp, relations, cls, prune=1e-3):
    """``(up, down)``: one dict per word {(relation, class): probability or expected count}. ``head_logp`` (n, n+1):
    log p(head = j) for each word over [root, word 1, ..., word n]; ``rel_logp`` (n, n+1, R): log p(relation | head).
    ``cls(sentence, j)`` names word j's class; the root's is "ROOT". Entries below ``prune`` are dropped."""
    n = len(sentence["words"])
    joint = np.exp(head_logp[:, :, None] + rel_logp)                      # (n, n+1, R): p(head = j, relation = r)
    names = ["ROOT"] + [cls(sentence, j) for j in range(n)]
    up, down = [defaultdict(float) for _ in range(n)], [defaultdict(float) for _ in range(n)]
    for i, j, r in zip(*np.nonzero(joint > prune)):
        p = joint[i, j, r]
        up[i][relations[r], names[j]] += p
        if j > 0:
            down[j - 1][relations[r], names[i + 1]] += p
    return [dict(u) for u in up], [dict(d) for d in down]


def fit_temperature(logp, gold):
    """The temperature T maximising the gold labels' likelihood under softmax(logp / T); ``logp`` (n, k), ``gold`` (n,)."""
    def nll(T):
        z = logp / T; z = z - z.max(1, keepdims=True)
        return -(z[np.arange(len(gold)), gold] - np.log(np.exp(z).sum(1))).mean()
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
