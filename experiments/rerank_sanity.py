"""Can a cross-encoder tell the cited norm from a random norm, and from the first stage's
best wrong candidate? Run after experiments/rerank.py (it reads the candidates it saved).

    python experiments/rerank_sanity.py
"""

import json
import random
from pathlib import Path

from sentence_transformers import CrossEncoder

from fundstelle.corpus import load
from fundstelle.data import splits

MODELS = ["cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "models/reranker-gerlayqa"]


def main(n: int = 40) -> None:
    passages = load(Path("data/corpus.jsonl"))
    dev = splits(Path("data"), {p.norm_id for p in passages})["dev"][:n]
    texts: dict[str, list[str]] = {}
    titles: dict[str, str] = {}
    for p in passages:
        texts.setdefault(p.norm_id, []).append(p.text)
        titles.setdefault(p.norm_id, p.title)
    doc = {k: f"{k} {titles[k]}: {' '.join(t)}"[:1200] for k, t in texts.items()}
    saved = Path("results/rerank-dev-reranker-gerlayqa.json")
    cands = json.loads(saved.read_text(encoding="utf-8"))["cands"]
    rng = random.Random(0)
    for name in MODELS:
        model = CrossEncoder(name, device="cpu", max_length=384)
        beats_random = beats_hard = with_hard = 0
        for k, q in enumerate(dev):
            gold, rand = q.gold[0], rng.choice(list(doc))
            hard = [c for c in cands[k][:10] if c not in q.gold][:1]
            pairs = [(q.text, doc[gold]), (q.text, doc[rand])] + [(q.text, doc[h]) for h in hard]
            s = model.predict(pairs)
            beats_random += s[0] > s[1]
            if hard:
                with_hard += 1
                beats_hard += s[0] > s[2]
        print(f"{name.split('/')[-1]}: cited > random {beats_random}/{len(dev)}, "
              f"cited > best wrong candidate {beats_hard}/{with_hard}")  # fmt: skip


if __name__ == "__main__":
    main()
