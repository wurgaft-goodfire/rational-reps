import numpy as np
from scipy.stats import spearmanr

from src.code.dep_kernel import factor, instance_map, kernel_counts, relation_directions
from src.code.tree_walk import emit, walk

SENT = {"words": ["The", "cat", "chases", "the", "mouse"], "heads": [1, 2, -1, 4, 2],
        "rels": ["det", "nsubj", "root", "det", "obj"]}


def test_walk_is_the_head_state_kept_plus_the_relation_step():
    steps = {"det": np.array([1.0, 0]), "nsubj": np.array([0, 1.0]), "obj": np.array([0, -1.0])}
    Z = walk(SENT, steps, alpha=0.5, sigma=0.0, root_scale=0.0, rng=np.random.default_rng(0))
    assert np.allclose(Z[2], 0) and np.allclose(Z[1], [0, 1]) and np.allclose(Z[0], [1, 0.5])
    assert np.allclose(Z[4], [0, -1]) and np.allclose(Z[3], [1, -0.5])


def test_emission_follows_the_state():
    """With a large gain each state emits its best-aligned word."""
    U = np.array([[10.0, 0], [-10.0, 0], [0, 10.0]])
    w = emit(np.array([[1.0, 0], [-1.0, 0], [0, 1.0]]), U, np.zeros(3), np.random.default_rng(0))
    assert w.tolist() == [0, 1, 2]


def test_kernel_counts_rows_are_word_and_relation_columns_are_typed_neighbours():
    """'cat' as nsubj: up its nsubj edge to 'chases', down its det edge to 'the'."""
    c = kernel_counts([SENT])
    assert c[("cat", "nsubj"), ("u", "nsubj", "chases")] == 1
    assert c[("cat", "nsubj"), ("d", "det", "the")] == 1
    assert c[("chases", "root"), ("d", "obj", "mouse")] == 1


def test_planted_relation_angles_are_recovered_from_the_kernel():
    """Integration: a typed tree walk on random trees, words emitted log-linearly. The kernel's factored codes, mapped
    to the latent space by a linear map fit on word instances, give relation directions whose angles match the planted
    walk's; random codes of the same dimension do not (the map alone does not make the result)."""
    rng = np.random.default_rng(1); R = list("abcdefghijkl"); d, V = 6, 300
    steps = {r: rng.normal(size=d) for r in R}; U = rng.normal(size=(V, d)) * 1.5; b = np.zeros(V)
    sents = []
    for _ in range(30000):
        n = int(rng.integers(6, 14)); heads = [-1] + [int(rng.integers(0, j)) for j in range(1, n)]
        rels = ["root"] + [R[int(rng.integers(len(R)))] for _ in range(1, n)]
        s = {"heads": heads, "rels": rels}; Z = walk(s, steps, alpha=0.6, sigma=0.5, root_scale=1.0, rng=rng)
        s["words"] = [f"w{i}" for i in emit(Z, U, b, rng)]; s["Z"] = Z; sents.append(s)
    fit, test = sents[:15000], sents[15000:]
    codes, index = factor(kernel_counts(sents), min_count=20, d=12)
    true = {r: np.mean([s["Z"][s["heads"][j]] - s["Z"][j] for s in test for j, rr in enumerate(s["rels"]) if rr == r], 0) for r in R}
    cos = lambda V: (lambda W: W @ W.T)(V / np.linalg.norm(V, axis=1, keepdims=True))
    iu = np.triu_indices(len(R), 1)

    def score(C):
        A = instance_map(C, index, fit, lambda i, s, j: s["Z"][j])
        pred = relation_directions(C, index, test, R)
        return spearmanr(cos(np.array([pred[r] @ A for r in R]))[iu], cos(np.array([true[r] for r in R]))[iu])[0]

    kern, rand = score(codes), score(rng.normal(size=codes.shape))
    assert kern > 0.9 and rand < 0.5, (kern, rand)
