"""Stanza's dependency parser with its probabilities: the per-word log-probabilities of every head and of every
relation given the head, captured from the graph parser before it decodes a tree."""
import contextlib

import numpy as np
from stanza.models.depparse import model as _model

PREFIX = 4                                                                # <PAD>, <UNK>, <EMPTY>, <ROOT> lead the relation vocabulary


def key(words):
    """A sentence's lookup key: its tokens, punctuation-only ones cut to their first character (the parser sees
    repeated punctuation normalised, '!!' as '!')."""
    return tuple(w if any(c.isalnum() for c in w) else w[:1] for w in words)


@contextlib.contextmanager
def captured_probs():
    """Within the block, every parser batch appends {key(words): (head_logp (n, n+1), rel_logp (n, n+1, R))} to the
    yielded dict, and the relation names (base UD labels, index-aligned with rel_logp's last axis) to its "_rels"."""
    store, orig = {}, _model.GraphParser.predict

    def predict(self, *args, **kwargs):
        _, preds = self(*args)
        sentlens, text = args[12], args[14]
        store["_rels"] = [self.vocab["deprel"].id2unit(k + PREFIX).split(":")[0] for k in range(preds[2].shape[-1])]
        for i, words in enumerate(text):
            n = sentlens[i] - 1
            store[key(words)] = (preds[0][i][1:n + 1, :n + 1], preds[2][i][1:n + 1, :n + 1])
        return orig(self, *args, **kwargs)

    _model.GraphParser.predict = predict
    try:
        yield store
    finally:
        _model.GraphParser.predict = orig


def tempered(logp, T, axis=-1):
    """log softmax(logp / T) along ``axis``."""
    z = logp / T
    return z - np.logaddexp.reduce(z, axis=axis, keepdims=True)
