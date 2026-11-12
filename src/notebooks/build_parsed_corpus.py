"""Parse Wikipedia text with Stanza into UD dependency trees: paragraphs of at least 8 words from one shard of
English Wikipedia 2023-11, parsed in order until ``words`` words, written in chunks of about 100k words to
``$CACHE_DIR/parsed/wikipedia_stanza/part_NNNN.pkl`` as lists of {"words", "heads" (0-based, -1 for the root),
"rels" (base UD relations), "upos"}. Resumes after the last chunk. Run:
``uv run python -m src.notebooks.build_parsed_corpus 10000000``."""
import os
import pickle
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import stanza
from huggingface_hub import hf_hub_download

CHUNK = 100_000

if __name__ == "__main__":
    target = int(sys.argv[1])
    out = Path(os.environ.get("CACHE_DIR", "outputs")) / "parsed" / "wikipedia_stanza"; out.mkdir(parents=True, exist_ok=True)
    shard = hf_hub_download("wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet", repo_type="dataset")
    paragraphs = (p for a in pq.read_table(shard, columns=["text"]).column("text").to_pylist()
                  for p in a.split("\n") if len(p.split()) >= 8)
    done = sorted(out.glob("part_*.pkl")); skip = sum(n for n in (pickle.load(open(f, "rb"))["paragraphs"] for f in done))
    for _ in range(skip):
        next(paragraphs)
    words = sum(pickle.load(open(f, "rb"))["words"] for f in done)
    nlp = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse", dir=os.environ.get("STANZA_RESOURCES_DIR"),
                          use_gpu=True, verbose=False, pos_batch_size=3000, depparse_batch_size=3000)
    t = time.time()
    while words < target:
        batch = []
        for p in paragraphs:
            batch.append(p)
            if sum(len(x.split()) for x in batch) >= CHUNK:
                break
        sents = [{"words": [w.text for w in s.words], "heads": [w.head - 1 for w in s.words],
                  "rels": [w.deprel.split(":")[0] for w in s.words], "upos": [w.upos for w in s.words]}
                 for d in nlp.bulk_process(batch) for s in d.sentences]
        n = sum(len(s["words"]) for s in sents); words += n
        pickle.dump({"sentences": sents, "paragraphs": len(batch), "words": n}, open(out / f"part_{len(done):04d}.pkl", "wb"))
        done.append(None)
        print(f"{words:,} words in {len(done)} chunks, {words / (time.time() - t):.0f} words/s", flush=True)
