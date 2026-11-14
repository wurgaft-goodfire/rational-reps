import numpy as np

from src.code.parser_kernel import fit_temperature, kernel_rows

S = {"words": ["The", "cat", "sleeps"], "upos": ["DET", "NOUN", "VERB"]}
HEADS = np.log(np.array([[1e-9, 1e-9, 0.9, 0.1], [0.05, 1e-9, 1e-9, 0.95], [0.99, 1e-9, 0.005, 0.005]]))   # over [root, The, cat, sleeps]
RELS = np.log(np.full((3, 4, 2), 0.5))                                    # two relations, uniform whatever the head
CLS = lambda s, j: s["upos"][j]


def test_upward_entries_are_head_probability_by_relation_and_head_class():
    """'The' attaches to 'cat' (a NOUN) with probability 0.9, half of it under each relation."""
    up, down = kernel_rows(S, HEADS, RELS, ["a", "b"], CLS)
    assert np.isclose(up[0][("a", "NOUN")], 0.45) and np.isclose(up[2][("a", "ROOT")], 0.495)


def test_downward_entries_are_expected_dependents_by_relation_and_class():
    """'cat' expects 0.9 'The' dependents (a DET), split over the two relations."""
    up, down = kernel_rows(S, HEADS, RELS, ["a", "b"], CLS)
    assert np.isclose(down[1][("a", "DET")], 0.45)


def test_temperature_recovers_a_planted_one():
    """Log-probabilities sharpened 3x refit to temperature 3: the gold heads were drawn from the softer distribution."""
    rng = np.random.default_rng(0); n, k = 4000, 6
    logits = rng.normal(size=(n, k)); p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    gold = np.array([rng.choice(k, p=q) for q in p])
    assert abs(fit_temperature(np.log(p) * 3.0, gold) - 3.0) < 0.3
