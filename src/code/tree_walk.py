"""A typed random walk on a dependency tree (the generative model behind the polar code): each word's latent state
is its head's, scaled by alpha, plus its relation's step and isotropic noise; each word is emitted from its own state
by a log-linear model."""
import numpy as np


def walk(sentence, steps, alpha, sigma, root_scale, rng):
    """States (n, d) for a tree given by ``sentence["heads"]`` (0-based, -1 for the root) and ``["rels"]``:
    root ~ N(0, root_scale^2), z(dependent) = alpha z(head) + steps[relation] + N(0, sigma^2)."""
    heads, rels = sentence["heads"], sentence["rels"]
    d = len(next(iter(steps.values()))); Z = np.zeros((len(heads), d)); done = [False] * len(heads)

    def state(i):
        if not done[i]:
            h = heads[i]
            Z[i] = rng.normal(size=d) * root_scale if h < 0 else alpha * state(h) + steps[rels[i]] + rng.normal(size=d) * sigma
            done[i] = True
        return Z[i]

    for i in range(len(heads)):
        state(i)
    return Z


def emit(Z, U, b, rng):
    """One word index per state: p(w | z) proportional to exp(<U_w, z> + b_w), sampled by the Gumbel-max trick."""
    logits = Z @ U.T + b
    return np.argmax(logits + rng.gumbel(size=logits.shape), axis=1)
