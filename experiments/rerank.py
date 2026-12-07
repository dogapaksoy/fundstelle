"""Reranker on a split: score the first stage's top 30 norms per question with a
cross-encoder once, then compare reranking depths and fusion weights.

    python experiments/rerank.py dev cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
    python experiments/rerank.py dev models/reranker-gerlayqa
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from fundstelle.cli import build
from fundstelle.corpus import load
from fundstelle.data import splits
from fundstelle.retrieval import Rerank

FIRST_STAGE = "models/e5-small-gerlayqa-full"


def evaluate(questions, cands, scores, depth: int, weight: float) -> str:
    h1 = h5 = h10 = rr = 0.0
    for q, c, s in zip(questions, cands, scores, strict=True):
        top_c = c[:depth]
        fused = {n: 1 / (61 + r) for r, n in enumerate(top_c)}
        for r, j in enumerate(np.argsort(-np.array(s[:depth]))):
            fused[top_c[j]] += weight / (61 + r)
        order = sorted(top_c, key=lambda n: -fused[n]) + c[depth:]
        gold = set(q.gold)
        h1 += order[0] in gold
        h5 += any(n in gold for n in order[:5])
        h10 += any(n in gold for n in order[:10])
        rr += next((1 / (i + 1) for i, n in enumerate(order) if n in gold), 0.0)
    n = len(questions)
    return f"hit@1 {h1 / n:.1%} hit@5 {h5 / n:.1%} hit@10 {h10 / n:.1%} MRR {rr / n:.3f}"


def main(split: str, model: str) -> None:
    data = Path("data")
    passages = load(data / "corpus.jsonl")
    questions = splits(data, {p.norm_id for p in passages})[split]
    base = build(f"dense:{FIRST_STAGE}+2*cases:{FIRST_STAGE}", passages, data)
    reranker = Rerank(base, passages, model, depth=30)
    t0 = time.time()
    cands = []
    for ranking in base.search([q.text for q in questions], 100):
        cands.append(list(dict.fromkeys(passages[i].norm_id for i, _ in ranking)))
    scores = [
        reranker.scores(q.text, c[:30]).tolist() for q, c in zip(questions, cands, strict=True)
    ]
    print(f"scored in {time.time() - t0:.0f}s ({(time.time() - t0) / len(questions):.2f} s/q)")
    print("first stage       ", evaluate(questions, cands, scores, 30, 0))
    for depth in (10, 20, 30):
        for weight in (0.5, 1, 2, 100):
            print(
                f"depth {depth:2d} w {weight:>5}", evaluate(questions, cands, scores, depth, weight)
            )
    out = Path("results") / f"rerank-{split}-{model.split('/')[-1]}.json"
    out.write_text(json.dumps({"cands": cands, "scores": scores}), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
