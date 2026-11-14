"""The parsing kernel from Stanza's calibrated probabilities. ``calibrate``: parse EWT dev (gold tokens) and fit one
temperature for heads and one for relations to the gold trees. ``wikipedia N``: parse Wikipedia paragraphs (the
same shard and filter as build_parsed_corpus) until N words, and write per chunk each sentence's words, upos,
Stanza's tree, and every word's sparse upward / downward kernel rows (parser_kernel.kernel_rows; head classes: the
300 commonest words of the earlier parse, else the part of speech). Outputs under $CACHE_DIR/parsed/parser_kernel/."""
import glob
import json
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import stanza
from huggingface_hub import hf_hub_download

from src.code.parser_kernel import fit_temperature, kernel_rows
from src.code.stanza_probs import captured_probs, key, tempered
from src.code.treebank import parse_conllu

CACHE = Path(os.environ.get("CACHE_DIR", "outputs")); OUT = CACHE / "parsed" / "parser_kernel"; CHUNK = 50_000


def pipeline(pretokenized):
    return stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse", dir=os.environ.get("STANZA_RESOURCES_DIR"), use_gpu=True,
                           verbose=False, tokenize_pretokenized=pretokenized, pos_batch_size=3000, depparse_batch_size=3000)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "calibrate":
        dev = parse_conllu(CACHE / "ud_ewt" / "en_ewt-ud-dev.conllu")
        with captured_probs() as P:
            pipeline(True)([s["words"] for s in dev])
        H, Hg, Rl, Rg = [], [], [], []
        for s in dev:
            h, r = P[key(s["words"])]; rels = P["_rels"]
            base = sorted(set(rels)); merge = np.array([[x == b for b in base] for x in rels], float)   # sum subtypes into base labels
            for i, (g, gr) in enumerate(zip(s["heads"], s["rels"])):
                H.append(h[i]); Hg.append(g + 1)
                if gr in base:
                    Rl.append(np.log(np.exp(r[i, g + 1]) @ merge + 1e-12)); Rg.append(base.index(gr))
        pad = max(len(x) for x in H); Hm = np.full((len(H), pad), -1e9)
        for k, x in enumerate(H):
            Hm[k, :len(x)] = x
        T = {"head": fit_temperature(Hm, np.array(Hg)), "relation": fit_temperature(np.array(Rl), np.array(Rg))}
        json.dump(T, open(OUT / "temperature.json", "w")); print("temperatures fitted on EWT dev:", T)
    else:
        target, T = int(sys.argv[2]), json.load(open(OUT / "temperature.json"))
        cnt = Counter(w.lower() for f in sorted(glob.glob(str(CACHE / "parsed/wikipedia_stanza/part_*.pkl")))
                      for s in pickle.load(open(f, "rb"))["sentences"] for w in s["words"])
        top = {w for w, _ in cnt.most_common(300)}
        cls = lambda s, j: s["words"][j].lower() if s["words"][j].lower() in top else s["upos"][j]
        shard = hf_hub_download("wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet", repo_type="dataset")
        paragraphs = (p for a in pq.read_table(shard, columns=["text"]).column("text").to_pylist() for p in a.split("\n") if len(p.split()) >= 8)
        nlp, words, part, t = pipeline(False), 0, 0, time.time()
        while words < target:
            batch = []
            for p in paragraphs:
                batch.append(p)
                if sum(len(x.split()) for x in batch) >= CHUNK:
                    break
            with captured_probs() as P:
                docs = nlp.bulk_process(batch)
            out = []
            for d in docs:
                for sen in d.sentences:
                    s = {"words": [w.text for w in sen.words], "upos": [w.upos for w in sen.words],
                         "heads": [w.head - 1 for w in sen.words], "rels": [w.deprel.split(":")[0] for w in sen.words]}
                    h, r = P[key(s["words"])]
                    s["up"], s["down"] = kernel_rows(s, tempered(h, T["head"]), tempered(r, T["relation"]), P["_rels"], cls)
                    out.append(s)
            n = sum(len(s["words"]) for s in out); words += n
            pickle.dump(out, open(OUT / f"part_{part:04d}.pkl", "wb")); part += 1
            print(f"{words:,} words in {part} chunks, {words / (time.time() - t):.0f} words/s", flush=True)
