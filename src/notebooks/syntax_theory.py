import marimo

__generated_with = "0.24.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Theory tests on the syntactic polar code

    If what a word predicts about its tree neighbours is a sum of one tied term per relation along its path,
    its code is linear in the path: a step per relation, plus terms for its own relation and its parent's
    (the observations above a word see the path with its last steps removed). So an edge's direction is
    $v_t - w_q$: its type $t$, shifted by its parent's relation $q$, the same shift for every child type.
    Probe: the polar probe (all types) at Llama-3.1-8B's best layer, 14, read on the EWT test split.

    1. **Parent effect.** Variance of edge vectors explained by type and by type x parent relation, against
       the parent relation shuffled within each type; and whether the shift a parent relation induces is
       shared across child types.
    2. **Angles between types.** Each relation's predicted direction from the EWT context kernel (rows: tree
       positions; columns: the part of speech at the parent, grandparent and first child by each common
       relation), against the probe's prototype cosines; control: the same from part-of-speech pairs alone.
    """)
    return


@app.cell
def _(mo):
    import os, sys
    from collections import Counter
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    ROOT = mo.notebook_dir().parent.parent    # src/notebooks -> <repo>
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    from src.code.treebank import context_counts, forward_counts, parse_conllu, root_paths, typed_path_counts
    from src.code.syntax_probe import prototypes, sentence_index, train_probe
    from src.code.geometry import predicted_geometry
    from src.code.plot_utils import save_figure

    CACHE = Path(os.environ.get("CACHE_DIR", ROOT / "outputs"))
    FIGURES = CACHE / "figures"; FIGURES.mkdir(parents=True, exist_ok=True)
    return (
        CACHE,
        Counter,
        FIGURES,
        context_counts,
        forward_counts,
        np,
        parse_conllu,
        plt,
        predicted_geometry,
        prototypes,
        root_paths,
        save_figure,
        typed_path_counts,
        sentence_index,
        spearmanr,
        train_probe,
    )


@app.cell
def _(CACHE, Counter, np, parse_conllu, prototypes, train_probe):
    LAYERS = [0, 4, 8, 12, 14, 16, 18, 20, 24, 28, 32]; LAYER = 14
    tr = parse_conllu(CACHE / "ud_ewt/en_ewt-ud-train.conllu"); te = parse_conllu(CACHE / "ud_ewt/en_ewt-ud-test.conllu")
    _f = lambda s: CACHE / f"syntax/llama-3.1-8b/{s}_layers{'-'.join(map(str, LAYERS))}.npy"
    Xtr = np.asarray(np.load(_f("train"), mmap_mode="r")[LAYERS.index(LAYER)], dtype=np.float32)
    Xte = np.asarray(np.load(_f("test"), mmap_mode="r")[LAYERS.index(LAYER)], dtype=np.float32)
    _counts = Counter(r for s in tr for r in s["rels"] if r != "root")
    TYPES = {r: i for i, (r, _) in enumerate(_counts.most_common())}
    COMMON = [r for r, _ in _counts.most_common(13)]                          # the relations analysed, punctuation included
    probe = train_probe(Xtr, tr, TYPES, rank=128, epochs=30, lr=5e-3, lam=10.0, batch_size=200, seed=0)
    P = prototypes(probe, Xtr, tr)
    structural = train_probe(Xtr, tr, TYPES, rank=128, epochs=30, lr=5e-3, lam=0.0, batch_size=200, seed=0)
    print("relations analysed:", COMMON)
    return COMMON, P, TYPES, Xte, Xtr, probe, structural, te, tr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Parent effect

    Edge vectors $s = z_{head} - z_{dependent}$ in probe space. $R^2$ of the type means, of the (type, parent
    relation) means, and of the latter with parent relations shuffled within each type (100 shuffles): the gain
    over the shuffle is the parent effect. Then the offsets $m_{t,q} - m_t$ of each child type $t$ under parent
    relation $q$: the theory says they are one vector $-w_q$ for every $t$, so offsets of two child types under
    the same parent should align (mean cosine), unlike offsets under different parents.
    """)
    return


@app.cell
def _(COMMON, Xte, np, probe, sentence_index, te):
    _Z = ((Xte - probe["mu"]) / probe["sd"]) @ probe["B"].T
    _rows = [(_Z[k + h] - _Z[k + j], r, s["rels"][h]) for k, s in zip(sentence_index(te), te)
             for j, (h, r) in enumerate(zip(s["heads"], s["rels"])) if h >= 0 and r in COMMON and s["rels"][h] in COMMON + ["root"]]
    S = np.array([v for v, _, _ in _rows]); t_lab = np.array([r for _, r, _ in _rows]); q_lab = np.array([q for _, _, q in _rows])


    def r2(V, g):
        V = V - V.mean(0); res = 0.0
        for x in np.unique(g):
            m = g == x; res += ((V[m] - V[m].mean(0)) ** 2).sum()
        return 1 - res / (V ** 2).sum()


    _rng = np.random.default_rng(0)
    def _shuffle_within(t, q):
        q = q.copy()
        for x in np.unique(t):
            m = np.flatnonzero(t == x); q[m] = q[_rng.permutation(m)]
        return q
    _tq = np.char.add(np.char.add(t_lab, "|"), q_lab)
    _null = [r2(S, np.char.add(np.char.add(t_lab, "|"), _shuffle_within(t_lab, q_lab))) for _ in range(100)]
    print(f"R2 type {r2(S, t_lab):.3f} | type x parent {r2(S, _tq):.3f} | parent shuffled within type {np.mean(_null):.3f} "
          f"(97.5% {np.percentile(_null, 97.5):.3f})")

    # offsets m_{t,q} - m_t, for (t, q) cells with >= 30 edges
    _cells = {}
    for t in np.unique(t_lab):
        mt = S[t_lab == t].mean(0)
        for q in np.unique(q_lab[t_lab == t]):
            m = (t_lab == t) & (q_lab == q)
            if m.sum() >= 30:
                _cells[t, q] = S[m].mean(0) - mt
    _keys = list(_cells); _U = {k: v / np.linalg.norm(v) for k, v in _cells.items()}
    same = [_U[a] @ _U[b] for i, a in enumerate(_keys) for b in _keys[i + 1:] if a[1] == b[1] and a[0] != b[0]]
    diff = [_U[a] @ _U[b] for i, a in enumerate(_keys) for b in _keys[i + 1:] if a[1] != b[1] and a[0] != b[0]]
    print(f"parent offsets of different child types: same parent relation cos {np.mean(same):+.3f} (n={len(same)}), "
          f"different parent relations {np.mean(diff):+.3f} (n={len(diff)})")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Angles between relation types

    The EWT context kernel, row-centred per column block (each block a distribution over parts of speech) and
    factored, $E = U\sqrt{S}$: one predicted code per tree position (positions seen at least 30 times). A
    relation's predicted direction is the mean, over positions $p$ with both $p$ and $p + t$ kept, of
    $E[p] - E[p + t]$ (head minus dependent, as the probe's edges). Control: the same mean of the dependent's
    minus the head's part-of-speech one-hot over training edges. Scored: Spearman correlation, over pairs of the
    analysed relations, of the predicted cosines with the probe prototypes' cosines.
    """)
    return


@app.cell
def _(
    COMMON,
    FIGURES,
    P,
    TYPES,
    context_counts,
    np,
    plt,
    predicted_geometry,
    save_figure,
    spearmanr,
    tr,
):
    UPOS = sorted({u for s in tr for u in s["upos"]})
    _C, _rows, _cols = context_counts(tr, COMMON[:8], UPOS)
    _B = len(UPOS) + 1
    _keep = [i for i, r in enumerate(_rows) if _C[i, :_B].sum() >= 30]
    _C = _C[_keep]; rows = [_rows[i] for i in _keep]
    _L = np.log(_C + 1.0)
    _L = np.concatenate([b - b.mean(1, keepdims=True) for b in np.split(_L, _C.shape[1] // _B, axis=1)], 1)
    E = predicted_geometry(_L)
    _ix = {r: i for i, r in enumerate(rows)}


    def kernel_direction(t):
        d = [E[_ix[p]] - E[_ix[p + (t,)]] for p in rows if p + (t,) in _ix]
        return np.mean(d, 0) if d else None


    _pos = {}
    for s in tr:
        for j, (h, r) in enumerate(zip(s["heads"], s["rels"])):
            if h >= 0 and r in COMMON:
                v = np.zeros(len(UPOS)); v[UPOS.index(s["upos"][h])] += 1; v[UPOS.index(s["upos"][j])] -= 1
                _pos.setdefault(r, []).append(v)
    kern = {t: kernel_direction(t) for t in COMMON}
    types = [t for t in COMMON if kern[t] is not None]
    cos = lambda V: (V / np.linalg.norm(V, axis=1, keepdims=True)) @ (V / np.linalg.norm(V, axis=1, keepdims=True)).T
    G_llm = P[[TYPES[t] for t in types]] @ P[[TYPES[t] for t in types]].T
    G_kern = cos(np.array([kern[t] for t in types]))
    G_pos = cos(np.array([np.mean(_pos[t], 0) for t in types]))
    _iu = np.triu_indices(len(types), 1)
    print(f"{len(rows)} tree positions; {len(types)} relations: {types}")
    print(f"Spearman over relation pairs with the probe's prototype cosines: kernel {spearmanr(G_kern[_iu], G_llm[_iu])[0]:.2f} | "
          f"part of speech only {spearmanr(G_pos[_iu], G_llm[_iu])[0]:.2f} | kernel beyond part of speech (partial) "
          f"{spearmanr(G_kern[_iu] - np.polyval(np.polyfit(G_pos[_iu], G_kern[_iu], 1), G_pos[_iu]), G_llm[_iu] - np.polyval(np.polyfit(G_pos[_iu], G_llm[_iu], 1), G_pos[_iu]))[0]:.2f}")
    _fig, _axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for _ax, (_t, _G) in zip(_axes, {"probe prototypes (Llama layer 14)": G_llm, "predicted: context kernel": G_kern,
                                     "control: part of speech of head and dependent": G_pos}.items()):
        _ax.imshow(_G, cmap="RdBu_r", vmin=-1, vmax=1); _ax.set_title(_t, fontsize=10)
        _ax.set_xticks(range(len(types)), types, rotation=90, fontsize=7); _ax.set_yticks(range(len(types)), types, fontsize=7)
    _fig.tight_layout()
    save_figure(_fig, FIGURES / "syntax_type_angles.png")
    _c = lambda V: cos(V - V.mean(0))                                          # centred over relations, as the raw type means
    Gc_kern = _c(np.array([kern[t] for t in types])); Gc_pos = _c(np.array([np.mean(_pos[t], 0) for t in types]))
    return Gc_kern, Gc_pos, types


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Their Figure 2C, and the raw type means

    Top: cosine between individual test edges (50 per relation, sorted by relation), with no probe (raw
    hidden-state differences), the structural probe, and the polar probe. Bottom: the target the theory should
    predict without any probe shaping it, the cosines between relations' mean raw edge vectors (training
    edges), beside the kernel prediction and the part-of-speech control, all centred over relations.
    """)
    return


@app.cell
def _(FIGURES, Gc_kern, Gc_pos, Xte, Xtr, np, plt, probe, save_figure, sentence_index, spearmanr, structural, te, tr, types):
    def edges(X, sents, keep):
        return [(X[k + h] - X[k + j], r) for k, s in zip(sentence_index(sents), sents)
                for j, (h, r) in enumerate(zip(s["heads"], s["rels"])) if h >= 0 and r in keep]


    _rng = np.random.default_rng(0)
    _all = edges(Xte, te, types)
    _pick = np.concatenate([_rng.permutation([i for i, (_, r) in enumerate(_all) if r == t])[:50] for t in types])
    _V = np.array([_all[i][0] for i in _pick]); _lab = [_all[i][1] for i in _pick]
    _unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    _views = {"no probe (raw)": _V, "structural probe": _V @ structural["B"].T, "polar probe": _V @ probe["B"].T}
    _tr = edges(Xtr, tr, types)
    _means = np.array([np.mean([v for v, r in _tr if r == t], 0) for t in types])
    G_raw = _unit(_means - _means.mean(0)) @ _unit(_means - _means.mean(0)).T                 # centred over relations
    _iu = np.triu_indices(len(types), 1)
    _part = lambda a, b, z: spearmanr(a - np.polyval(np.polyfit(z, a, 1), z), b - np.polyval(np.polyfit(z, b, 1), z))[0]
    print(f"raw type-mean cosines (all centred over relations) vs kernel prediction: Spearman {spearmanr(Gc_kern[_iu], G_raw[_iu])[0]:.2f} | "
          f"vs part of speech only {spearmanr(Gc_pos[_iu], G_raw[_iu])[0]:.2f} | kernel beyond part of speech {_part(Gc_kern[_iu], G_raw[_iu], Gc_pos[_iu]):.2f}")
    _fig, _axes = plt.subplots(2, 3, figsize=(15, 9.6))
    _ticks = [i * 50 + 25 for i in range(len(types))]
    for _ax, (_t, _W) in zip(_axes[0], _views.items()):
        _ax.imshow(_unit(_W) @ _unit(_W).T, cmap="RdBu_r", vmin=-1, vmax=1); _ax.set_title(f"edge cosines: {_t}", fontsize=10)
        _ax.set_xticks(_ticks, types, rotation=90, fontsize=7); _ax.set_yticks(_ticks, types, fontsize=7)
    for _ax, (_t, _G) in zip(_axes[1], {"raw type means (Llama layer 14)": G_raw, "predicted: context kernel": Gc_kern,
                                         "control: part of speech": Gc_pos}.items()):
        _ax.imshow(_G, cmap="RdBu_r", vmin=-1, vmax=1); _ax.set_title(_t, fontsize=10)
        _ax.set_xticks(range(len(types)), types, rotation=90, fontsize=7); _ax.set_yticks(range(len(types)), types, fontsize=7)
    _fig.tight_layout()
    save_figure(_fig, FIGURES / "syntax_fig2c_and_type_means.png")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The typed-path kernel: how far up the tree the code remembers

    Rows: tree positions (relation sequences from the root) seen at least 30 times. Columns: the 80 commonest
    typed paths of up to 3 steps (a step up is labelled by the relation left, a step down by the child's
    relation) x part of speech. Entries: the log rate, per word at that position, of meeting that part of speech
    at the end of that path (smoothed by 1/2). Factored, $E = U\sqrt{S}$, one code per position. Each code set
    (the kernel's, and Llama's per-position means, raw and in polar-probe space) is fit by least squares on
    features of the position, scored by 5-fold cross-validated $R^2$ over positions on its top 5 and 20 PCs:
    **path sum** (count of each relation on the path, one vector per relation), **+ last k** (one-hot of the last
    k relations). Controls: **own relation only**, **depth only**, and **shuffled** (positions permuted against
    their codes). Last, the relation vectors (the path-sum coefficients) of the kernel and of Llama's raw codes,
    compared by their cosines, centred over relations; control: part-of-speech differences.
    """)
    return


@app.cell
def _(Counter, Xtr, np, predicted_geometry, probe, root_paths, tr, typed_path_counts):
    occ = Counter(p for s in tr for p in root_paths(s))
    ROWS = [p for p, n in occ.items() if n >= 30]
    _counts = typed_path_counts(tr, max_len=3)
    _tot = Counter()
    for _c in _counts.values():
        for (_p, _), _n in _c.items():
            _tot[_p] += _n
    _UPOS = sorted({u for s in tr for u in s["upos"]})
    _paths = [p for p, _ in _tot.most_common(80)]
    _ci = {c: i for i, c in enumerate((p, u) for p in _paths for u in _UPOS)}
    _C = np.zeros((len(ROWS), len(_ci)))
    for _r, _p in enumerate(ROWS):
        for _k, _n in _counts[_p].items():
            if _k in _ci:
                _C[_r, _ci[_k]] = _n
    E_full = predicted_geometry(np.log((_C + 0.5) / np.array([occ[p] for p in ROWS])[:, None]))
    _ri = {p: i for i, p in enumerate(ROWS)}
    _lab = np.array([_ri.get(p, -1) for s in tr for p in root_paths(s)]); _m = _lab >= 0


    def position_means(Z):
        H = np.zeros((len(ROWS), Z.shape[1])); np.add.at(H, _lab[_m], Z[_m])
        return H / np.bincount(_lab[_m], minlength=len(ROWS))[:, None]


    CODES = {"corpus kernel": E_full, "Llama raw": position_means(Xtr),
             "Llama polar-probe space": position_means(((Xtr - probe["mu"]) / probe["sd"]) @ probe["B"].T)}
    print(f"{len(ROWS)} positions x {len(_paths)} typed paths x {len(_UPOS)} parts of speech")
    return CODES, ROWS


@app.cell
def _(CODES, FIGURES, ROWS, np, plt, save_figure):
    _R = sorted({r for p in ROWS for r in p}); _ix = {r: i for i, r in enumerate(_R)}; _D = max(map(len, ROWS))


    def features(kind):
        out = []
        for p in ROWS:
            f = []
            if kind.startswith("path sum"):
                v = np.zeros(len(_R))
                for r in p:
                    v[_ix[r]] += 1
                f.append(v)
                for j in range(1, int(kind[-1]) + 1 if kind[-1].isdigit() else 1):
                    u = np.zeros(len(_R) + 1); u[_ix[p[-j]] if len(p) >= j else len(_R)] = 1; f.append(u)
            elif kind == "own relation only":
                u = np.zeros(len(_R) + 1); u[_ix[p[-1]] if p else len(_R)] = 1; f.append(u)
            elif kind == "depth only":
                u = np.zeros(_D + 1); u[len(p)] = 1; f.append(u)
            out.append(np.concatenate(f))
        return np.c_[np.ones(len(ROWS)), np.array(out)]


    def pcs(M, k):
        M = M - M.mean(0); U, S, _ = np.linalg.svd(M, full_matrices=False)
        return U[:, :k] * S[:k]


    def cv_r2(X, Y, shuffle=False):
        rng = np.random.default_rng(0); Y = Y[rng.permutation(len(Y))] if shuffle else Y
        idx = rng.permutation(len(Y)); err = 0.0
        for f in range(5):
            te = idx[f::5]; trn = np.setdiff1d(idx, te)
            A = np.linalg.lstsq(X[trn], Y[trn], rcond=None)[0]; err += ((Y[te] - X[te] @ A) ** 2).sum()
        return 1 - err / ((Y - Y.mean(0)) ** 2).sum()


    KINDS = ["depth only", "own relation only", "path sum", "path sum + last 1", "path sum + last 2", "path sum + last 3"]
    fits = {(c, k): {kind: cv_r2(features(kind), pcs(Y, k)) for kind in KINDS} | {"shuffled": cv_r2(features("path sum + last 1"), pcs(Y, k), True)}
            for c, Y in CODES.items() for k in (5, 20)}
    for (_c, _k), _f in fits.items():
        print(f"{_c:24s} top {_k:2d}: " + " | ".join(f"{n} {v:.2f}" for n, v in _f.items()))
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for _ax, _k in zip(_axes, (5, 20)):
        _w = 0.27
        for _i, _c in enumerate(CODES):
            _v = list(fits[_c, _k].values())
            _ax.bar(np.arange(len(_v)) + (_i - 1) * _w, _v, _w, label=_c)
        _ax.set_xticks(range(len(KINDS) + 1), KINDS + ["shuffled"], rotation=30, ha="right", fontsize=8)
        _ax.set_title(f"top {_k} PCs"); _ax.axhline(0, color="0.5", lw=0.6)
    _axes[0].set_ylabel("cross-validated R2"); _axes[0].legend(frameon=False, fontsize=8)
    _fig.tight_layout(); save_figure(_fig, FIGURES / "syntax_path_sum_fits.png")
    return features, pcs


@app.cell
def _(CODES, COMMON, FIGURES, ROWS, features, np, pcs, plt, save_figure, spearmanr, tr):
    _R = sorted({r for p in ROWS for r in p})
    _X = features("path sum + last 1")


    def relation_vectors(Y, k=20):
        A = np.linalg.lstsq(_X, pcs(Y, k), rcond=None)[0]
        return {r: A[1 + i] for i, r in enumerate(_R)}                       # the path-sum coefficient of each relation


    _types = [t for t in COMMON if t in _R]
    _UPOS = sorted({u for s in tr for u in s["upos"]}); _pos = {}
    for _s in tr:
        for _j, (_h, _r) in enumerate(zip(_s["heads"], _s["rels"])):
            if _h >= 0 and _r in _types:
                _v = np.zeros(len(_UPOS)); _v[_UPOS.index(_s["upos"][_j])] += 1; _v[_UPOS.index(_s["upos"][_h])] -= 1
                _pos.setdefault(_r, []).append(_v)                          # dependent minus head, as the path step
    _cos = lambda V: (lambda W: W @ W.T)((V - V.mean(0)) / np.linalg.norm(V - V.mean(0), axis=1, keepdims=True))
    G = {"Llama raw": _cos(np.array([relation_vectors(CODES["Llama raw"])[t] for t in _types])),
         "corpus kernel": _cos(np.array([relation_vectors(CODES["corpus kernel"])[t] for t in _types])),
         "part of speech": _cos(np.array([np.mean(_pos[t], 0) for t in _types]))}
    _iu = np.triu_indices(len(_types), 1)
    _part = lambda a, b, z: spearmanr(a - np.polyval(np.polyfit(z, a, 1), z), b - np.polyval(np.polyfit(z, b, 1), z))[0]
    print(f"relation vectors (path-sum coefficients), Llama raw vs: corpus kernel {spearmanr(G['corpus kernel'][_iu], G['Llama raw'][_iu])[0]:.2f} | "
          f"part of speech {spearmanr(G['part of speech'][_iu], G['Llama raw'][_iu])[0]:.2f} | kernel beyond part of speech "
          f"{_part(G['corpus kernel'][_iu], G['Llama raw'][_iu], G['part of speech'][_iu]):.2f}")
    _fig, _axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for _ax, (_t, _G) in zip(_axes, G.items()):
        _ax.imshow(_G, cmap="RdBu_r", vmin=-1, vmax=1); _ax.set_title(f"relation vectors: {_t}", fontsize=10)
        _ax.set_xticks(range(len(_types)), _types, rotation=90, fontsize=7); _ax.set_yticks(range(len(_types)), _types, fontsize=7)
    _fig.tight_layout(); save_figure(_fig, FIGURES / "syntax_relation_vectors.png")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The forward kernel: what a tree position predicts about the next words

    Rows: the same tree positions. Columns: the part of speech of the word 1, 2 and 3 ahead (or the sentence's
    end), one distribution per offset: $\log p(\text{class at } +k \mid \text{position})$, centred per offset,
    factored as before. This is what next-token prediction pins down, so the theory predicts the geometry from it.
    **Theory**: the analytical form (path sum + own relation) fit to the forward kernel's codes, its 5-fold
    cross-validated predictions. RDMs over the 40 commonest positions (ordered by own relation, then path);
    RSA (Spearman of pairwise distances) by layer over positions seen at least 100 times.
    """)
    return


@app.cell
def _(CACHE, CODES, ROWS, features, forward_counts, np, pcs, predicted_geometry, root_paths, tr):
    _UPOS = sorted({u for s in tr for u in s["upos"]})
    _W, _ = forward_counts(tr, ROWS, (1, 2, 3), _UPOS)
    _B = len(_UPOS) + 1
    _L = np.concatenate([np.log((b + 0.5) / (b + 0.5).sum(1, keepdims=True)) for b in np.split(_W, 3, axis=1)], 1)
    _L = np.concatenate([b - b.mean(1, keepdims=True) for b in np.split(_L, 3, axis=1)], 1)
    E_fwd = predicted_geometry(_L)


    def cv_predict(X, Y):
        idx = np.random.default_rng(0).permutation(len(Y)); out = np.zeros_like(Y)
        for f in range(5):
            te = idx[f::5]; trn = np.setdiff1d(idx, te)
            out[te] = X[te] @ np.linalg.lstsq(X[trn], Y[trn], rcond=None)[0]
        return out


    E_theory = cv_predict(features("path sum + last 1"), pcs(E_fwd, 20))
    _ri = {p: i for i, p in enumerate(ROWS)}
    _lab = np.array([_ri.get(p, -1) for s in tr for p in root_paths(s)]); _m = _lab >= 0
    _LAYERS = [0, 4, 8, 12, 14, 16, 18, 20, 24, 28, 32]
    _reads = np.load(CACHE / f"syntax/llama-3.1-8b/train_layers{'-'.join(map(str, _LAYERS))}.npy", mmap_mode="r")
    llama_by_layer = {}
    for _k, _l in enumerate(_LAYERS):
        _H = np.zeros((len(ROWS), _reads.shape[2])); np.add.at(_H, _lab[_m], np.asarray(_reads[_k][_m], dtype=np.float32))
        llama_by_layer[_l] = _H / np.bincount(_lab[_m], minlength=len(ROWS))[:, None]
    from collections import Counter as _Counter
    _occ = _Counter(p for s in tr for p in root_paths(s))
    FREQ = np.array([_occ[p] for p in ROWS])
    REF = {"forward kernel (data)": E_fwd, "theory (fit to forward kernel)": E_theory, "tree-neighbourhood kernel": CODES["corpus kernel"]}
    return E_fwd, FREQ, REF, llama_by_layer


@app.cell
def _(FIGURES, FREQ, REF, ROWS, llama_by_layer, np, plt, save_figure, spearmanr):
    def rdm(X):
        X = X - X.mean(0); G = X @ X.T; d = np.diag(G)
        return np.sqrt(np.maximum(d[:, None] + d[None] - 2 * G, 0))


    _keep = np.flatnonzero(FREQ >= 100); _iu = np.triu_indices(len(_keep), 1)
    rsa = {n: [spearmanr(rdm(H[_keep])[_iu], rdm(R[_keep])[_iu])[0] for H in llama_by_layer.values()] for n, R in REF.items()}
    for _n, _v in rsa.items():
        print(f"RSA with Llama by layer, {_n:32s}: " + " ".join(f"{x:.2f}" for x in _v))
    _show = sorted(np.argsort(-FREQ)[:40], key=lambda i: (ROWS[i][-1:] , ROWS[i]))
    _labels = [" > ".join(ROWS[i]) or "root" for i in _show]
    _fig, _axes = plt.subplots(1, 5, figsize=(26, 5.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.25]})
    _panels = {"Llama layer 14 (raw)": llama_by_layer[14], **REF}
    for _ax, (_t, _X) in zip(_axes, _panels.items()):
        _D = rdm(_X[_show]); _ax.imshow(_D / _D.max(), cmap="viridis"); _ax.set_title(_t, fontsize=10)
        _ax.set_xticks([]); _ax.set_yticks(range(len(_show)), _labels if _ax is _axes[0] else [""] * len(_show), fontsize=5)
    for _n, _v in rsa.items():
        _axes[4].plot(list(llama_by_layer), _v, marker="o", label=_n)
    _axes[4].set_xlabel("Llama layer"); _axes[4].set_ylabel("RSA (Spearman of distances)"); _axes[4].legend(frameon=False, fontsize=7)
    _axes[4].set_title(f"agreement by layer ({len(_keep)} positions)", fontsize=10)
    _fig.tight_layout(); save_figure(_fig, FIGURES / "syntax_rdms_kernel_theory_llama.png")
    return


@app.cell
def _(COMMON, E_fwd, FIGURES, ROWS, features, llama_by_layer, np, pcs, plt, save_figure, spearmanr, tr):
    _R = sorted({r for p in ROWS for r in p}); _X = features("path sum + last 1")
    _vecs = lambda Y: np.linalg.lstsq(_X, pcs(Y, 20), rcond=None)[0][1:1 + len(_R)]   # path-sum coefficient per relation
    _types = [t for t in COMMON if t in _R]; _ix = [_R.index(t) for t in _types]
    _UPOS = sorted({u for s in tr for u in s["upos"]}); _pos = {}
    for _s in tr:
        for _j, (_h, _r) in enumerate(zip(_s["heads"], _s["rels"])):
            if _h >= 0 and _r in _types:
                _v = np.zeros(len(_UPOS)); _v[_UPOS.index(_s["upos"][_j])] += 1; _v[_UPOS.index(_s["upos"][_h])] -= 1
                _pos.setdefault(_r, []).append(_v)
    _cos = lambda V: (lambda W: W @ W.T)((V - V.mean(0)) / np.linalg.norm(V - V.mean(0), axis=1, keepdims=True))
    _G = {"Llama layer 14 (raw)": _cos(_vecs(llama_by_layer[14])[_ix]), "forward kernel": _cos(_vecs(E_fwd)[_ix]),
          "part of speech": _cos(np.array([np.mean(_pos[t], 0) for t in _types]))}
    _iu = np.triu_indices(len(_types), 1)
    _part = lambda a, b, z: spearmanr(a - np.polyval(np.polyfit(z, a, 1), z), b - np.polyval(np.polyfit(z, b, 1), z))[0]
    print(f"relation vectors, Llama vs forward kernel {spearmanr(_G['forward kernel'][_iu], _G['Llama layer 14 (raw)'][_iu])[0]:.2f} | vs part of speech "
          f"{spearmanr(_G['part of speech'][_iu], _G['Llama layer 14 (raw)'][_iu])[0]:.2f} | forward kernel beyond part of speech "
          f"{_part(_G['forward kernel'][_iu], _G['Llama layer 14 (raw)'][_iu], _G['part of speech'][_iu]):.2f}")
    _fig, _axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for _a, (_t, _M) in zip(_axes, _G.items()):
        _a.imshow(_M, cmap="RdBu_r", vmin=-1, vmax=1); _a.set_title(f"relation vectors: {_t}", fontsize=10)
        _a.set_xticks(range(len(_types)), _types, rotation=90, fontsize=7); _a.set_yticks(range(len(_types)), _types, fontsize=7)
    _fig.tight_layout(); save_figure(_fig, FIGURES / "syntax_relation_vectors_forward.png")
    return


if __name__ == "__main__":
    app.run()
