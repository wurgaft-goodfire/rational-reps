"""Universal Dependencies treebanks for the syntactic Polar Probe (Diego-Simon et al. 2024): sentences as
words, 0-based heads and base relation labels; tree distances; and each word's residual at chosen layers,
averaged over its sub-tokens."""
import re

import numpy as np
import torch

WEB = re.compile(r"\S+@\S+|https?://|www\.", re.I)                    # sentences with e-mail or web addresses are dropped


def parse_conllu(path):
    """[{"words", "heads", "rels"}] for every sentence of a CoNLL-U file without an e-mail or web address.
    Multi-word token lines and empty nodes are skipped; relation subtypes are dropped (obl:tmod -> obl)."""
    out, rows = [], []
    for line in open(path, encoding="utf-8").read().split("\n") + [""]:
        if not line:
            if rows:
                words = [r[1] for r in rows]
                if not WEB.search(" ".join(words)):
                    out.append({"words": words, "heads": [int(r[6]) - 1 for r in rows],
                                "rels": [r[7].split(":")[0] for r in rows], "upos": [r[3] for r in rows]})
            rows = []
        elif not line.startswith("#"):
            r = line.split("\t")
            if r[0].isdigit():
                rows.append(r)
    return out


def root_paths(s):
    """Each word's tree position: the relations on the path from the root down to it (the root's is ())."""
    out = [None] * len(s["heads"])
    def path(i):
        if out[i] is None:
            h = s["heads"][i]
            out[i] = () if h < 0 else path(h) + (s["rels"][i],)
        return out[i]
    return [path(i) for i in range(len(out))]


def context_counts(sentences, child_types, classes):
    """``(C, rows, cols)``: how often a word at each tree position (row: its root path) has each class at each
    relative path (column: (path, class)). Paths: its parent ("up"), grandparent ("up2"), and its first child
    by each relation in ``child_types`` (("down", rel)); a missing word, or one of another class, counts as
    'none'. Rows in order of first appearance."""
    paths = ["up", "up2"] + [("down", t) for t in child_types]
    labels = list(classes) + ["none"]
    cols = [(p, c) for p in paths for c in labels]; col = {c: i for i, c in enumerate(cols)}
    rows, row, counts = [], {}, []
    for s in sentences:
        rp = root_paths(s); heads, rels, upos = s["heads"], s["rels"], s["upos"]
        children = {}
        for j, h in enumerate(heads):
            if h >= 0:
                children.setdefault((h, rels[j]), j)
        for i in range(len(heads)):
            if rp[i] not in row:
                row[rp[i]] = len(rows); rows.append(rp[i]); counts.append(np.zeros(len(cols)))
            h = heads[i]; g = heads[h] if h >= 0 else -1
            at = {"up": h, "up2": g, **{("down", t): children.get((i, t), -1) for t in child_types}}
            for p, j in at.items():
                c = upos[j] if j >= 0 and upos[j] in classes else "none"
                counts[row[rp[i]]][col[(p, c)]] += 1
    return np.array(counts), rows, cols


def typed_path_counts(sentences, max_len, key="upos"):
    """``{root path: Counter{(typed path, class): count}}``: from every word, every path through its tree of
    up to ``max_len`` steps without revisiting a word, and the class at its end (``s[key]``). A step up is
    ("u", relation of the word left), a step down ("d", relation of the child reached)."""
    from collections import Counter
    out = {}
    for s in sentences:
        heads, rels, upos = s["heads"], s["rels"], s[key]
        nbrs = [[] for _ in heads]
        for j, h in enumerate(heads):
            if h >= 0:
                nbrs[j].append((h, ("u", rels[j]))); nbrs[h].append((j, ("d", rels[j])))
        for i, rp in enumerate(root_paths(s)):
            c = out.setdefault(rp, Counter())
            frontier = [(i, (), {i})]
            for _ in range(max_len):
                nxt = []
                for node, path, seen in frontier:
                    for k, step in nbrs[node]:
                        if k not in seen:
                            p = path + (step,); c[p, upos[k]] += 1; nxt.append((k, p, seen | {k}))
                frontier = nxt
    return out


SITES = ["self", "parent", "grandparent", "higher ancestor", "elsewhere"]


def forward_counts(sentences, rows, offsets, classes, key="upos"):
    """``(words, sites)`` for the tree positions ``rows``: how often the word ``k`` ahead of a word at each position
    has each class (one block of len(classes) + 1 columns per offset, the last 'END' past the sentence), and where
    it attaches relative to that word (one block of len(SITES) per offset: to the word itself, its parent, its
    grandparent, a higher ancestor, or elsewhere)."""
    ri = {p: i for i, p in enumerate(rows)}; B = len(classes) + 1
    words = np.zeros((len(rows), len(offsets) * B)); sites = np.zeros((len(rows), len(offsets) * len(SITES)))
    for s in sentences:
        heads, n = s["heads"], len(s["heads"])
        for i, rp in enumerate(root_paths(s)):
            if rp not in ri:
                continue
            r, anc, a = ri[rp], [], heads[i]
            while a >= 0:
                anc.append(a); a = heads[a]
            for b, k in enumerate(offsets):
                j = i + k
                words[r, b * B + (classes.index(s[key][j]) if j < n else len(classes))] += 1
                if j < n:
                    h = heads[j]
                    site = 0 if h == i else 1 if anc[:1] == [h] else 2 if anc[1:2] == [h] else 3 if h in anc[2:] else 4
                    sites[r, b * len(SITES) + site] += 1
    return words, sites


def tree_distances(heads):
    """Path lengths between every pair of words in the dependency tree."""
    n = len(heads); D = np.full((n, n), n, dtype=int); np.fill_diagonal(D, 0)
    for i, h in enumerate(heads):
        if h >= 0:
            D[i, h] = D[h, i] = 1
    for k in range(n):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


@torch.no_grad()
def read_words(model, tok, sentences, layers, batch_size=32):
    """Each word's residual at ``layers``, averaged over its sub-tokens (each word encoded with a leading
    space after BOS). Returns (len(layers), total words, d) float16, words of all sentences concatenated."""
    device = next(model.parameters()).device
    enc = []
    for s in sentences:
        ids, spans = [tok.bos_token_id], []
        for w in s["words"]:
            t = tok.encode(" " + w, add_special_tokens=False)
            spans.append((len(ids), len(ids) + len(t))); ids += t
        enc.append((ids, spans))
    out = np.zeros((len(layers), sum(len(s["words"]) for s in sentences), model.config.hidden_size), dtype=np.float16)
    w = 0
    for b in range(0, len(enc), batch_size):
        chunk = enc[b:b + batch_size]
        L = max(len(ids) for ids, _ in chunk)
        x = torch.full((len(chunk), L), tok.eos_token_id, device=device); mask = torch.zeros_like(x)
        for r, (ids, _) in enumerate(chunk):
            x[r, :len(ids)] = torch.tensor(ids); mask[r, :len(ids)] = 1
        hs = model(x, attention_mask=mask, output_hidden_states=True)["hidden_states"]
        H = torch.stack([hs[l] for l in layers])                              # (layers, b, T, d)
        for r, (_, spans) in enumerate(chunk):
            for a, e in spans:
                out[:, w] = H[:, r, a:e].float().mean(1).half().cpu().numpy(); w += 1
    return out
