"""Build the data files of the in-browser demo (space/web): statutes and training cases
(question excerpt + cited norms), with their embeddings quantised to int8. Run after
`fundstelle train` and one `fundstelle eval` with `dense:<model>+2*cases:<model>`, which
cache the embeddings. The query encoder runs in the browser (transformers.js) from the
int8 ONNX export in the model repository.

    python space/build.py models/e5-small-gerlayqa-full space/web
"""

import json
import sys
from pathlib import Path

import numpy as np

from fundstelle.cli import _dense
from fundstelle.corpus import load
from fundstelle.data import splits
from fundstelle.retrieval import Cases
from fundstelle.train import training_questions

model, out = sys.argv[1], Path(sys.argv[2])
data = Path("data")
out.mkdir(parents=True, exist_ok=True)
passages = load(data / "corpus.jsonl")
norm_ids = {p.norm_id for p in passages}
held = [q for qs in splits(data, norm_ids).values() for q in qs]
questions = training_questions(data, held, norm_ids)
dense = _dense(model, passages, data)  # loads cached passage embeddings
cases = Cases(questions, dense, passages, data / "cache")  # loads cached case embeddings


def int8(a: np.ndarray) -> np.ndarray:  # unit vectors: int8 costs < 1 point of hit@10
    return np.clip(np.round(a.astype(np.float32) * 127), -127, 127).astype(np.int8)


def excerpt(text: str, n: int = 220) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


int8(dense.emb).tofile(out / "passages.i8")
int8(cases.emb).tofile(out / "cases.i8")
compact = {"ensure_ascii": False, "separators": (",", ":")}
(out / "corpus.json").write_text(
    json.dumps([[p.law, p.norm, p.title, p.text] for p in passages], **compact), encoding="utf-8"
)
(out / "cases.json").write_text(
    json.dumps([[excerpt(q.text), list(q.gold)] for q in questions], **compact), encoding="utf-8"
)
print(len(passages), "passages,", len(questions), "cases ->", out)
