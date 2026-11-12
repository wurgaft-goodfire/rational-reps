"""Google Books syntactic n-grams (Goldberg & Orwant 2013): counted dependency fragments, Stanford basic labels.
An arc line is ``head<TAB>tok tok<TAB>count<TAB>year,count...`` with each token ``word/POS/relation/head-index``
(the fragment's head has head-index 0 and carries its own relation to its external head). Relations are mapped to
UD base labels where the mapping is clean; the rest (prep, pobj, dep, ...) are dropped."""
import gzip
from collections import Counter

STANFORD_TO_UD = {
    "nsubj": "nsubj", "nsubjpass": "nsubj", "dobj": "obj", "iobj": "iobj", "csubj": "csubj", "csubjpass": "csubj",
    "ccomp": "ccomp", "xcomp": "xcomp", "advcl": "advcl", "advmod": "advmod", "neg": "advmod", "amod": "amod",
    "det": "det", "predet": "det", "nn": "compound", "prt": "compound", "num": "nummod", "poss": "nmod",
    "aux": "aux", "auxpass": "aux", "cop": "cop", "cc": "cc", "conj": "conj", "mark": "mark", "expl": "expl",
    "appos": "appos", "discourse": "discourse", "parataxis": "parataxis", "punct": "punct",
    "rcmod": "acl", "partmod": "acl", "infmod": "acl", "vmod": "acl", "ROOT": "root",
}


def parse_arc(line):
    """``((head word, head's relation), (dependent's relation, dependent word), count)``, words lowercased, or
    None when either relation has no clean UD counterpart."""
    head, toks, count = line.split("\t")[:3]
    toks = [t.rsplit("/", 3) for t in toks.split(" ")]
    if len(toks) != 2:
        return None
    hi = 0 if toks[0][3] == "0" else 1
    h, d = toks[hi], toks[1 - hi]
    rh, rd = STANFORD_TO_UD.get(h[2]), STANFORD_TO_UD.get(d[2])
    if rh is None or rd is None:
        return None
    return (h[0].lower(), rh), (rd, d[0].lower()), int(count)


def count_arcs(path, vocab):
    """Counter of ((head word, relation), (relation, dependent word)) over one arcs file, words in ``vocab``."""
    c = Counter()
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            a = parse_arc(line)
            if a and a[0][0] in vocab and a[1][1] in vocab:
                c[a[0], a[1]] += a[2]
    return c
