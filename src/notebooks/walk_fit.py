"""The typed tree walk fit on both sides. ``llama``: Llama-3.1-8B word vectors (20k Wikipedia sentences, Stanza's
trees) at layers 8, 14, 20. ``corpus``: codes factored from the calibrated parser kernel (instances x (direction,
relation, class), entries log(p / 1e-3) where p > 1e-3, d = 50). Each: code(word) = c(word class) + alpha code(head)
+ v(relation), with nested fits for the controls. ``compare``: cosines between relation steps v across the two
sides (Spearman; shuffled-label null; part-of-speech control) and the alphas. Fits under $CACHE_DIR/walk_fit/."""
import glob
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from src.code.recursion_fit import recursion_fit

CACHE = Path(os.environ.get("CACHE_DIR", "outputs")); OUT = CACHE / "walk_fit"; ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
TOP = 5000


def word_classes(sentences, vocab):
    return [w.lower() if w.lower() in vocab else "POS:" + u for s in sentences for w, u in zip(s["words"], s["upos"])]


def fit_all(codes, sentences, vocab):
    """Recursion fits on ``codes`` (one row per word of ``sentences``): word only, relation only, both, full."""
    start = np.cumsum([0] + [len(s["words"]) for s in sentences])[:-1]
    dep, head, rel, sid = [], [], [], []
    for k, (st, s) in enumerate(zip(start, sentences)):
        for j, (h, r) in enumerate(zip(s["heads"], s["rels"])):
            if h >= 0:
                dep.append(st + j); head.append(st + h); rel.append(r); sid.append(k)
    dep, head, sid = map(np.array, (dep, head, sid))
    cls = np.array(word_classes(sentences, vocab))[dep]; cu = {c: i for i, c in enumerate(sorted(set(cls)))}
    ru = {r: i for i, r in enumerate(sorted(set(rel)))}
    g = {"word": np.array([cu[c] for c in cls]), "relation": np.array([ru[r] for r in rel])}
    Y, Hh = codes[dep].astype(np.float32), codes[head].astype(np.float32)
    out = {}
    for name, groups, alphas in (("word only", {"word": g["word"]}, (0.0,)), ("relation only", {"relation": g["relation"]}, (0.0,)),
                                 ("word + relation", g, (0.0,)), ("full recursion", g, ALPHAS)):
        a, r2, comp = recursion_fit(Y, Hh, groups, sid, alphas=alphas, folds=3)
        out[name] = {"alpha": a, "r2": r2}
        print(f"   {name:16s} alpha {a:.1f}  cross-validated R2 {r2:.3f}", flush=True)
    out["v"] = {r: comp["relation"][i] for r, i in ru.items()}; out["count"] = Counter(rel)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = [s for f in sorted(glob.glob(str(CACHE / "parsed/parser_kernel/part_*.pkl"))) for s in pickle.load(open(f, "rb"))]
    wiki = [s for f in sorted(glob.glob(str(CACHE / "parsed/wikipedia_stanza/part_*.pkl"))) for s in pickle.load(open(f, "rb"))["sentences"]]
    vocab = {w for w, _ in Counter(w.lower() for s in wiki for w in s["words"]).most_common(TOP)}
    if sys.argv[1] == "llama":
        sents = pickle.load(open(CACHE / "syntax/llama-3.1-8b/wiki20k_sentences.pkl", "rb"))
        H = np.load(CACHE / "syntax/llama-3.1-8b/wiki20k_layers8-14-20.npy", mmap_mode="r")
        for k, layer in enumerate((8, 14, 20)):
            X = torch.as_tensor(np.asarray(H[k], np.float32), device="cuda"); X = X - X.mean(0)
            _, S, V = torch.svd_lowrank(X[::4], q=532, niter=4)              # top 512 PCs, unsupervised, to fit on the GPU
            Z = (X @ V[:, :512]).cpu().numpy(); share = float((S[:512] ** 2).sum() / (X[::4] ** 2).sum()); del X
            np.save(OUT / f"llama_layer{layer}_pcs.npy", Z.astype(np.float16))
            print(f"Llama layer {layer} (top 512 PCs, {share:.0%} of variance):", flush=True)
            pickle.dump(fit_all(Z, sents, vocab), open(OUT / f"llama_layer{layer}.pkl", "wb"))
    elif sys.argv[1] == "corpus":
        cols, I, J, V = {}, [], [], []
        n = 0
        for s in corpus:
            for u, d in zip(s["up"], s["down"]):
                for (r, c), p in u.items():
                    I.append(n); J.append(cols.setdefault(("up", r, c), len(cols))); V.append(np.log(p / 1e-3))
                for (r, c), p in d.items():
                    I.append(n); J.append(cols.setdefault(("down", r, c), len(cols))); V.append(np.log(p / 1e-3))
                n += 1
        print(f"parser kernel: {n:,} word instances x {len(cols):,} columns, {len(V):,} entries", flush=True)
        X = torch.sparse_coo_tensor(torch.tensor([I, J]), torch.tensor(V, dtype=torch.float32), (n, len(cols))).coalesce().cuda()
        U, S, V = torch.svd_lowrank(X, q=70, niter=6)
        codes = (U[:, :50] * S[:50].sqrt()).cpu().numpy()
        np.save(OUT / "corpus_codes.npy", codes); np.save(OUT / "corpus_column_factors.npy", (V[:, :50] * S[:50].sqrt()).cpu().numpy())
        pickle.dump(sorted(cols, key=cols.get), open(OUT / "corpus_columns.pkl", "wb"))
        print("corpus codes:", flush=True)
        pickle.dump(fit_all(codes, corpus, vocab), open(OUT / "corpus.pkl", "wb"))
    else:
        cos = lambda V: (lambda W: W @ W.T)(V / np.linalg.norm(V, axis=1, keepdims=True))
        corp = pickle.load(open(OUT / "corpus.pkl", "rb"))
        upos = sorted({u for s in wiki[:20000] for u in s["upos"]}); posd = {}
        for s in wiki[:20000]:
            for j, (h, r) in enumerate(zip(s["heads"], s["rels"])):
                if h >= 0:
                    v = np.zeros(len(upos)); v[upos.index(s["upos"][h])] += 1; v[upos.index(s["upos"][j])] -= 1; posd.setdefault(r, []).append(v)
        for layer in (8, 14, 20):
            ll = pickle.load(open(OUT / f"llama_layer{layer}.pkl", "rb"))
            rels = [r for r, _ in ll["count"].most_common() if r in corp["v"] and r in posd and ll["count"][r] >= 300][:20]
            iu = np.triu_indices(len(rels), 1)
            def gram(v): V = np.array([v[r] for r in rels]); return cos(V - V.mean(0))[iu]
            gl, gc, gp = gram(ll["v"]), gram(corp["v"]), gram({r: np.mean(posd[r], 0) for r in rels})
            rho = spearmanr(gl, gc)[0]; rng = np.random.default_rng(0); null = []
            for _ in range(2000):
                p = rng.permutation(len(rels)); null.append(spearmanr(gl, gram({r: corp["v"][rels[p[i]]] for i, r in enumerate(rels)}))[0])
            a, b, z = rankdata(gc), rankdata(gl), rankdata(gp)
            part = np.corrcoef(a - np.polyval(np.polyfit(z, a, 1), z), b - np.polyval(np.polyfit(z, b, 1), z))[0, 1]
            print(f"layer {layer}: {len(rels)} relations | relation steps, Llama vs corpus Spearman {rho:.2f} (shuffled p = {np.mean(np.array(null) >= rho):.4f}) | "
                  f"beyond part of speech {part:.2f} | part of speech alone {spearmanr(gl, gp)[0]:.2f} | alpha Llama {ll['full recursion']['alpha']:.1f}, corpus {corp['full recursion']['alpha']:.1f}")
