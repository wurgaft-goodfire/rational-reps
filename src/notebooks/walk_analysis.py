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
    # The polar code as a typed random walk on the dependency tree

    Hypothesis: a word's state is its head's, partly kept, plus a step for its relation
    ($z_{dep} = \alpha z_{head} + v_r + \varepsilon$); the parsing kernel (Stanza's calibrated head and relation
    probabilities on 2M words of Wikipedia, `build_parser_kernel.py`) and Llama-3.1-8B's word representations should
    both have this form, with the same relation steps $v_r$. Fits from `walk_fit.py` (Llama in its top 512 PCs).

    **A.** In the statistics: the kernel's column vectors ("I am the $r$ of a word of class $c$") should be additive,
    a class vector plus a relation vector; scored on held-out (relation, class) columns.
    **B, C.** The relation steps on both sides: their cosines, and their 2D layout (Llama rotated onto the corpus,
    rotation only). **D.** Word-level edges (head minus dependent) of four relations on each side.
    """)
    return


@app.cell
def _(mo):
    import os, sys, pickle
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    ROOT = mo.notebook_dir().parent.parent    # src/notebooks -> <repo>
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    from src.code.plot_utils import save_figure

    CACHE = Path(os.environ.get("CACHE_DIR", ROOT / "outputs")); FIT = CACHE / "walk_fit"
    FIGURES = CACHE / "figures"; FIGURES.mkdir(parents=True, exist_ok=True)
    corp = pickle.load(open(FIT / "corpus.pkl", "rb")); llama = pickle.load(open(FIT / "llama_layer14.pkl", "rb"))
    RELS = [r for r, _ in llama["count"].most_common() if r in corp["v"] and llama["count"][r] >= 300][:20]
    return CACHE, FIGURES, FIT, RELS, corp, llama, np, pickle, plt, save_figure, spearmanr


@app.cell
def _(FIGURES, FIT, np, pickle, plt, save_figure):
    def additivity(direction, seed=0):
        """Held-out R2 and cosine of unit-normalised column vectors predicted from class and relation vectors."""
        F = np.load(FIT / "corpus_column_factors.npy"); cols = pickle.load(open(FIT / "corpus_columns.pkl", "rb"))
        idx = np.array([i for i, c in enumerate(cols) if c[0] == direction]); Y = F[idx]
        rel = np.array([cols[i][1] for i in idx]); cls = np.array([cols[i][2] for i in idx])
        keep = np.linalg.norm(Y, axis=1) > np.percentile(np.linalg.norm(Y, axis=1), 25)
        Y, rel, cls = Y[keep] / np.linalg.norm(Y[keep], axis=1, keepdims=True), rel[keep], cls[keep]
        rng = np.random.default_rng(seed); folds = rng.permutation(len(Y)) % 5

        def predict(groups, tr, te):
            mu = Y[tr].mean(0); comp = {k: {} for k in groups}
            look = lambda k, g: np.array([comp[k].get(x, np.zeros(Y.shape[1])) for x in g])
            for _ in range(10):
                for k, g in groups.items():
                    other = sum(look(o, groups[o][tr]) for o in groups if o != k) if len(groups) > 1 else 0
                    res = Y[tr] - mu - other; comp[k] = {lvl: res[g[tr] == lvl].mean(0) for lvl in np.unique(g[tr])}
            return mu + sum(look(k, g[te]) for k, g in groups.items())

        out = {}
        for name, groups in (("class", {"c": cls}), ("relation", {"r": rel}), ("class + relation", {"c": cls, "r": rel}),
                             ("class + shuffled relation", {"c": cls, "r": rng.permutation(rel)})):
            P = np.zeros_like(Y)
            for f in range(5):
                tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f); P[te] = predict(groups, tr, te)
            out[name] = 1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
        return out


    _res = {d: additivity(d) for d in ("up", "down")}
    _fig, _ax = plt.subplots(figsize=(6.5, 3.4)); _names = list(_res["up"]); _w = 0.38
    for _k, (_d, _lab) in enumerate((("up", "upward: I am the r of a c"), ("down", "downward: I have an r dependent c"))):
        _ax.bar(np.arange(len(_names)) + (_k - 0.5) * _w, [_res[_d][n] for n in _names], _w, label=_lab)
    _ax.set_xticks(range(len(_names)), _names, fontsize=8); _ax.set_ylabel("held-out R2 (column directions)")
    _ax.set_title("A. Parsing kernel columns are additive: class + relation", fontsize=10); _ax.legend(frameon=False, fontsize=8)
    save_figure(_fig, FIGURES / "walk_A_column_additivity.png")
    return


@app.cell
def _(FIGURES, RELS, corp, llama, np, plt, save_figure, spearmanr):
    def steps(fit):
        V = np.array([fit["v"][r] for r in RELS]); return V - V.mean(0)


    def cosines(V):
        W = V / np.linalg.norm(V, axis=1, keepdims=True); return W @ W.T


    Vc, Vl = steps(corp), steps(llama); Gc, Gl = cosines(Vc), cosines(Vl)
    _order = np.argsort(np.argmax(np.abs(np.linalg.eigh(Gc)[1][:, -2:]), 1) * 100 + np.linalg.eigh(Gc)[1][:, -1] * 10)
    _fig, _axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for _ax, (_t, _G) in zip(_axes[:2], (("corpus parsing kernel", Gc), ("Llama-3.1-8B, layer 14", Gl))):
        _im = _ax.imshow(_G[np.ix_(_order, _order)], cmap="RdBu_r", vmin=-1, vmax=1)
        _ax.set_xticks(range(len(RELS)), np.array(RELS)[_order], rotation=90, fontsize=7); _ax.set_yticks(range(len(RELS)), np.array(RELS)[_order], fontsize=7)
        _ax.set_title(f"B. relation steps: cosines, {_t}", fontsize=9)
    _iu = np.triu_indices(len(RELS), 1)
    _axes[2].scatter(Gc[_iu], Gl[_iu], s=10, alpha=0.7)
    _axes[2].set_xlabel("cosine, corpus kernel"); _axes[2].set_ylabel("cosine, Llama layer 14")
    _axes[2].set_title(f"relation pairs: Spearman {spearmanr(Gc[_iu], Gl[_iu])[0]:.2f}", fontsize=9)
    _fig.colorbar(_im, ax=_axes[:2], shrink=0.7)
    save_figure(_fig, FIGURES / "walk_B_relation_cosines.png")
    return Vc, Vl


@app.cell
def _(FIGURES, RELS, Vc, Vl, np, plt, save_figure):
    def pcs(V, k):
        U, S, Wt = np.linalg.svd(V, full_matrices=False); return U[:, :k] * S[:k]


    _k = len(RELS) - 1
    _C, _L = pcs(Vc, _k), pcs(Vl, _k)
    _C, _L = _C / np.linalg.norm(_C), _L / np.linalg.norm(_L)
    _U, _, _Wt = np.linalg.svd(_L.T @ _C); _Lr = _L @ (_U @ _Wt)                # orthogonal Procrustes: rotation only
    _P = np.linalg.svd(_C, full_matrices=False)[2][:2].T
    _c2, _l2 = _C @ _P, _Lr @ _P
    _fig, _ax = plt.subplots(figsize=(6.5, 6))
    _ax.scatter(*_c2.T, color="C0", label="corpus parsing kernel"); _ax.scatter(*_l2.T, color="C1", marker="s", label="Llama layer 14 (rotated)")
    for _i, _r in enumerate(RELS):
        _ax.plot([_c2[_i, 0], _l2[_i, 0]], [_c2[_i, 1], _l2[_i, 1]], color="0.75", lw=0.8)
        _ax.annotate(_r, _c2[_i], fontsize=7, xytext=(3, 3), textcoords="offset points")
    _ax.axhline(0, color="0.85", lw=0.6); _ax.axvline(0, color="0.85", lw=0.6); _ax.set_aspect("equal")
    _ax.set_title("C. relation steps, top 2 PCs of the corpus's; Llama rotated onto it", fontsize=9); _ax.legend(frameon=False, fontsize=8)
    save_figure(_fig, FIGURES / "walk_C_relation_layout.png")
    return


@app.cell
def _(CACHE, FIGURES, FIT, RELS, Vc, Vl, np, pickle, plt, save_figure):
    import glob as _glob
    _show = ["nsubj", "obj", "det", "amod"]
    _corpus = [s for f in sorted(_glob.glob(str(CACHE / "parsed/parser_kernel/part_*.pkl")))[:4] for s in pickle.load(open(f, "rb"))]
    _wiki = pickle.load(open(CACHE / "syntax/llama-3.1-8b/wiki20k_sentences.pkl", "rb"))
    _codes = np.load(FIT / "corpus_codes.npy", mmap_mode="r"); _Z = np.load(FIT / "llama_layer14_pcs.npy", mmap_mode="r")


    def edges(sents, X, per=300, seed=0):
        st = np.cumsum([0] + [len(s["words"]) for s in sents])[:-1]; out = {r: [] for r in _show}
        for k, s in zip(st, sents):
            for j, (h, r) in enumerate(zip(s["heads"], s["rels"])):
                if h >= 0 and r in out and len(out[r]) < per * 4:
                    out[r].append(np.asarray(X[k + h], np.float32) - np.asarray(X[k + j], np.float32))
        rng = np.random.default_rng(seed)
        return {r: np.array(v)[rng.permutation(len(v))[:per]] for r, v in out.items()}


    def plane(V):
        return np.linalg.svd(V, full_matrices=False)[2][:2].T


    _sides = (("corpus parsing kernel codes", edges(_corpus, _codes), plane(Vc)), ("Llama layer 14 (top 512 PCs)", edges(_wiki, _Z), plane(Vl)))
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for _ax, (_t, _E, _Pp) in zip(_axes, _sides):
        _all = np.concatenate(list(_E.values())); _mu = _all.mean(0)
        for _c, _r in zip(("C0", "C1", "C2", "C3"), _show):
            _xy = (_E[_r] - _mu) @ _Pp; _ax.scatter(*_xy.T, s=5, alpha=0.4, color=_c, label=_r)
            _ax.scatter(*_xy.mean(0), s=80, color=_c, edgecolor="k", zorder=3)
        _ax.set_title(f"D. edges (head minus dependent), {_t}\non the top 2 PCs of its relation steps", fontsize=9); _ax.legend(frameon=False, markerscale=3, fontsize=8)
        _ax.axhline(0, color="0.85", lw=0.6); _ax.axvline(0, color="0.85", lw=0.6)
    save_figure(_fig, FIGURES / "walk_D_edges.png")
    return


if __name__ == "__main__":
    app.run()
