# fundstelle

**Finds the statute a lawyer would cite for a layperson's legal question, and answers
only with what that statute says.**

People describe legal problems as stories: *"Mein Vermieter will mich rauswerfen, weil
seine Tochter einziehen soll."* Statutes are written in another language: *"ordentliche
Kündigung des Vermieters, berechtigtes Interesse"*. `fundstelle` (German for the exact
place a citation points to) bridges the two for the German Civil Code (BGB), Criminal
Code (StGB) and Code of Civil Procedure (ZPO), and runs on a laptop CPU.

**Try it:** [huggingface.co/spaces/dogapaksoyy/fundstelle](https://huggingface.co/spaces/dogapaksoyy/fundstelle)
finds the statutes for your question **entirely in the browser**: the fine-tuned model
runs as int8 ONNX in transformers.js, the question never leaves the device, and no server
is needed. Model: [dogapaksoyy/fundstelle-e5-small-gerlayqa](https://huggingface.co/dogapaksoyy/fundstelle-e5-small-gerlayqa).

It is evaluated on **real questions**: 1,000 held-out questions that people posted to an
online legal advice forum, each answered by a lawyer who cited the norms they relied on
([GerLayQA](https://huggingface.co/datasets/ViolaCamille/GerLayQA), Büttner & Habernal,
2024). The statute texts are the current official XML from
[gesetze-im-internet.de](https://www.gesetze-im-internet.de).

## Results

### Retrieval: is the lawyer's norm among the results?

1,000 test questions (600 BGB, 200 StGB, 200 ZPO), 8,688 passages (one per Absatz) from
4,055 norms. *hit@10*: a norm the lawyer cited is among the first 10 distinct norms.
4 CPU cores.

| retriever | hit@1 | hit@5 | **hit@10** | hit@20 | MRR | s / question |
|---|---|---|---|---|---|---|
| BM25 (German stemming) | 3.2% | 8.8% | 13.0% | 17.7% | 0.064 | 0.00 |
| multilingual-e5-small | 4.6% | 12.1% | 17.3% | 23.2% | 0.086 | 0.05 |
| bge-m3 (568M) | 6.1% | 16.0% | 23.3% | 29.8% | 0.114 | 0.43 |
| BM25 + bge-m3 (rank fusion) | 5.3% | 15.1% | 21.8% | 29.0% | 0.106 | 0.44 |
| e5-small, fine-tuned on 10k GerLayQA questions | 11.3% | 28.0% | 37.8% | 45.8% | 0.197 | 0.05 |
| BM25 + fine-tuned e5-small (10k) | 10.3% | 21.9% | 31.1% | 41.2% | 0.168 | 0.04 |
| e5-small, fine-tuned on all 22.6k training questions | 14.7% | 31.0% | 41.9% | 51.3% | 0.230 | 0.04 |
| the same, indexing whole norms instead of Absätze | 15.5% | 34.2% | 43.6% | 53.0% | 0.248 | 0.04 |
| *popularity: the 10 most cited norms, ignoring the question* | – | – | *16.9%* | – | – | – |
| similar cases: 30 nearest training questions vote | 23.9% | 48.6% | 57.7% | 66.0% | 0.352 | 0.04 |
| **fine-tuned e5-small + 2 × similar cases (fusion per norm)** | **25.6%** | **50.3%** | **60.6%** | **67.3%** | **0.373** | 0.08 |

- **The task is hard for off-the-shelf retrieval.** Questions are ~1,100 characters of
  story; BM25 finds the lawyer's norm in the top 10 for 13% of them, a 568M multilingual
  embedding model for 23%.
- **Fine-tuning a 118M model on 10,000 question → cited-norm pairs more than doubles
  hit@10 (17.3% → 37.8%)** and beats bge-m3, a model five times its size, by 14.5 points
  (95% bootstrap CI 11.6–17.5) at a ninth of the latency. Training took 85 minutes on
  4 CPU cores.
- **More training questions keep helping.** Training on all 22.6k questions instead of
  10k (3 h instead of 85 min) adds 4.1 points of hit@10 (95% CI 2.2–6.1) and 3.4 points of
  hit@1; StGB gains most (42.5% → 50.0%). The answer evaluation below still uses the 10k
  model.
- **Similar past questions are the strongest signal.** Legal problems repeat (noisy
  neighbours, a deposit not returned, a dog that bit someone). Retrieving the 30 most
  similar *training* questions with the same fine-tuned encoder and letting each vote for
  the norms its lawyer cited reaches 57.7% hit@10 on its own; fused with direct
  retrieval, **60.6% (+18.7 points over direct retrieval, 95% CI 15.8–21.7)**. It is not
  just a popularity prior: always answering with the 10 most cited norms scores 16.9%,
  and 33.2% even when told which law the question is about. BGB gains most (46% → 73%),
  ZPO least (21% → 24%), because it has the fewest past cases. Settings (30 neighbours,
  weight 2) were chosen on the 200 dev questions; the test set was run once.
- **Indexing whole norms helps a little** (41.9% → 43.6%): the model was trained with whole
  norms as targets, and Absätze without their neighbours lose context.
- **A cross-encoder reranker did not help.** Re-scoring the top 10–30 norms with a
  multilingual cross-encoder (mMiniLM-L12, trained on mMARCO) lowered dev hit@1 from 26.5%
  to 4–25% depending on how its order was fused with the first stage's. Fine-tuning it on
  6,000 GerLayQA questions with hard negatives barely changed that. A sanity check shows
  why: the fine-tuned reranker now prefers the cited norm over a random norm (34 of 40
  questions, up from 23) but not over the first stage's best wrong candidate (16 of 40,
  chance level). It learned the topic, not the fine distinction (§ 573 vs. § 573c) the first
  stage already makes with 22.6k cases behind it. A likely cause is that long questions and
  norms are cut to 384 tokens; it also costs 2.7 s per question on a CPU instead of 0.08 s.
  Not adopted; the code is in `Rerank`, `fundstelle train-reranker` and
  [`experiments/`](experiments).
- **Rank fusion with BM25 hurts the fine-tuned model** (37.8% → 31.1%): once the
  embeddings know the domain, BM25 mostly adds noise from shared story words.
- **ZPO stays weak** (24% with the best retriever vs. 73% for BGB and 62% for StGB). It
  has the fewest training questions (~1,300 of 23,000); civil procedure questions also
  tend to cite general procedural norms that match many stories.

hit@10 is a lower bound: a lawyer cites one or two norms, and other norms in the top 10
are often also relevant. All per-question rankings are in
[`results/retrieval/`](results/retrieval).

### Answers: what reaches the user

40 test questions (20 BGB, 10 StGB, 10 ZPO), Qwen3-4B (Q4, local), top 8 passages of
a retriever. Each condition answers the same 40 questions. *Oracle* puts the passages of the lawyer's norms first, to
separate retrieval errors from generation errors.

| condition | lawyer's norm shown | answer cites lawyer's norm | rules NLI accepts | accepted rules flagged | no answer | s / answer |
|---|---|---|---|---|---|---|
| **best retriever + case hints in the prompt (default)** | **57%** | **42%** | 89% | 15% | 8% | 195 |
| best retriever + case hints + "keep every qualifier" prompt | 57% | 28% | 95% | 3% | 50% | 229 |
| top 8 Absätze, best retriever (direct + similar cases) | 57% | 35% | 91% | 16% | 10% | 146 |
| top 8 Absätze, fine-tuned e5-small (10k) only | 32% | 25% | 97% | 8% | 10% | 145 |
| top 4 norms, all their Absätze (10k retriever) | 28% | 20% | 91% | 16% | 12% | 186 |
| oracle: lawyer's norms shown first | 100% | 62% | 92% | 17% | 15% | 166 |

- **Better retrieval carries through to the answers.** With similar-case voting the
  lawyer's norm is shown for 57% of the questions instead of 32%, and the answer cites it
  for 35% instead of 25%.
- **Now generation is the bottleneck.** When the lawyer's norm is shown, the 4B model
  cites it for 14 of 23 questions (61%); the oracle gives the same 62%. Among eight
  plausible passages it often picks related but secondary ones, and it simplifies more
  (16% of kept rules flagged, 91% accepted by NLI): the new passages are longer, more
  conditional norms.
- **Telling the model what lawyers cited in similar cases helps.** The similar-case
  retriever already knows that, say, 16 of the 30 nearest cases cited § 573c BGB. Putting
  that into the prompt ("Hinweis: In 30 ähnlichen früheren Fällen ... § 573c BGB (16 von
  30)", only for norms among the shown passages) raises answers citing the lawyer's norm
  from 35% to 42% (draft: 40% → 50%). With 40 questions that is 3 questions, so read it as
  a consistent direction rather than a precise size.
- **Asking the model to keep every qualifier backfired.** Flagged rules fell from 15% to
  3%, but the 4B model then returned no points at all for half of the questions. The
  qualifier problem is handled after generation instead: a flagged rule is shown as the
  statute's own sentence ("„Der Vermieter kann nur kündigen, wenn ...“ (Wortlaut)"), so a
  dropped condition never reaches the user as a plain statement of law.
- A stronger model is the next lever, not more retrieval.
- **Showing whole norms did not help.** The worked example below suggested it: the
  model saw § 573 Abs. 1 but not Abs. 2 Nr. 2, the Absatz that makes a landlord's own need
  a legitimate reason. Showing the top 4 norms with all their Absätze covers fewer
  distinct norms than 8 Absätze (the lawyer's norm is shown for 28% instead of 32%), the
  model simplifies more in longer context (16% of rules flagged instead of 8%), and each
  answer takes 40 s longer. The default stays at Absätze.
- **The model says when nothing fits.** Every "no answer" (10–15%) is the model returning
  no points because none of the passages matched the question, not the check rejecting
  everything.

**Does the check catch wrong rules?** Accepted rules were broken on purpose and checked
again ([`fundstelle perturb`](src/fundstelle/perturb.py)):

| rule | tested | rejected |
|---|---|---|
| negated ("kann" → "kann nicht", "nur" → "nicht") | 183 | 92% |
| a number changed ("zwei Wochen" → "vier Wochen") | 33 | 100% |
| correct rule, cited to another passage shown | 255 | 91% |

**What NLI misses, and the qualifier check.** A hand audit of 20 accepted rules
([`results/answers/audit.md`](results/answers/audit.md)) found 14 correct, 5 simplified (a
condition dropped: "Die Veränderung von amtlichen Ausweisen ist strafbar" without "zur
Täuschung im Rechtsverkehr"), and 1 wrong: for § 637 BGB the model wrote that the customer
may fix a defect *if the contractor refuses*, where the statute says *unless the
contractor rightly refuses*, after a deadline. NLI scored it 0.99: it catches flipped and
swapped statements, not dropped or inverted conditions.

So a second, simple check compares the rule with the statute sentence it restates: if
the statute restricts with "nur", "soweit", "nicht", "es sei denn", "solange",
"spätestens" ... and the rule doesn't, the paraphrase is replaced by the statute's own
sentence, marked as wording ("„Der Vermieter kann nur kündigen, wenn ...“ (Wortlaut)").
On
the audited sample it flags **5 of the 6 wrong or simplified rules** (including the
inverted § 637 condition) and 2 of the 14 correct ones; it also found one dropped
exception the first pass of the audit had missed. It flags 8–16% of accepted rules,
depending on how conditional the retrieved norms are.

## How it works

```
question ──► fine-tuned e5-small ──┬─► nearest Absätze
                                    └─► 30 most similar past questions ─► their lawyers' norms
             fused per norm ──► top 8 Absätze ("BGB § 573 Abs. 2", title, text)
                                         │
                                         ▼
                   + hint: the norms lawyers cited in the 30 most similar cases
                   LLM (Qwen3-4B, local), JSON schema: up to 4 points
                   {cite: one of the 8 ids, rule: what it says, relevance: why it matters}
                                         │
                                         ▼  check, before anything is shown
                   NLI (multilingual, via belegt): does the cited Absatz entail `rule`?
                   qualifiers: does `rule` drop a "nur", "soweit", "nicht" ... of the statute?
                                         │
                     no ──► point dropped │ yes ──► "§ 573 Abs. 2 BGB: <rule>
                                         │          (statute wording instead if a qualifier is missing)
                                         │          Einschätzung: <relevance>"
                     nothing left ──► "Die gefundenen Gesetzesstellen beantworten
                                       Ihre Frage nicht sicher." + where to get advice
```

Design decisions, each from a failure:

- **Passages are Absätze, labelled the way lawyers cite them.** "§ 573 Abs. 2 BGB" is
  both the retrieval unit and the citation the user sees. The XML parser keeps list items
  ("1. der Mieter ...") and drops repealed norms.
- **Questions that name their answer are excluded from evaluation.** 3–5% of questions
  already mention the cited paragraph ("gilt § 573 hier?"); for them retrieval is string
  matching.
- **Training data never overlaps the evaluation.** Dev and test questions are sampled
  first; fine-tuning uses the remaining 23k. Hard negatives are norms BM25 ranks high that
  the lawyer did not cite; the multilingual word embeddings are frozen (they are most of
  the parameters and a legal corpus uses few of the 250k tokens), which keeps training in
  9 GB of RAM.
- **Citations can't be invented.** The answer schema only allows the ids of the passages
  shown, so a citation can be misapplied but never made up.
- **Check the rule, label the reading.** A first version checked whole answer sentences
  against the cited text, and almost nothing passed (median entailment 0.01): the model
  mixes the rule with its application to the user's story ("Die Vereinbarung kann
  anfechtbar sein, wenn die Mieter getäuscht haben"), which no statute entails. Now each
  point restates one Absatz (checked) and says separately why it matters (shown as
  *Einschätzung*, the model's assessment).

## Service

`fundstelle serve` runs a FastAPI service with a small web page:

- `POST /search {"question": ...}`: the top passages with citations and scores
- `POST /ask {"question": ...}`: checked points, the dropped ones, the passages, and a
  trace (retrieval / model / check seconds, points drafted and kept)
- `GET /metrics`: request counts and seconds in Prometheus text format; every request
  is also logged as one JSON line

The model is configurable: a local GGUF model (`FUNDSTELLE_LLM=llama:qwen3-4b`) or any
OpenAI-compatible server (`FUNDSTELLE_LLM=openai:<model>@<base url>`).

```bash
docker build -t fundstelle .          # two stages, no apt; runtime image 2.2 GB
docker run -p 8000:8000 fundstelle   # then open http://localhost:8000
# retriever by default: the fine-tuned model from Hugging Face + similar-case voting
```

**One request, end to end** (the container on 4 CPU cores, Qwen3-4B): *"Mein Vermieter
will mir kündigen, weil seine Tochter in meine Wohnung ziehen soll. Ich wohne seit acht
Jahren dort. Darf er das, und wie lange habe ich Zeit?"*

- Retrieval (0.03 s) returns § 573c (notice periods), § 573 (landlord's notice), § 573a,
  all on point.
- The model drafts four points (160 s). One quotes § 573 Abs. 1 but cites § 573c Abs. 1;
  the check rejects it (entailment 0.00). The three kept points restate their Absätze
  correctly (0.99).
- The *Einschätzung* of the kept points is weak: the model never says that the notice
  period grows to nine months after eight years (§ 573c Abs. 1), and in the rejected point
  it claimed that needing the flat for a daughter is no legitimate interest, which § 573
  Abs. 2 Nr. 2 says it is. The check guarantees that what is attributed to a statute is
  in the statute; it can't make a 4B model reason like a lawyer. A stronger model behind
  `FUNDSTELLE_LLM=openai:...` is the obvious next step.

## In-browser demo

The Space ([`space/web/index.html`](space/web/index.html)) is a static page. It loads the
int8 ONNX export of the fine-tuned model with transformers.js, int8 embeddings of the 8,688
Absätze and the 22,612 training cases (12 MB), and runs the same fusion as `fundstelle`:
nearest Absätze + 2 × votes of the 30 most similar cases. A search takes about 1 s after
the model (118 MB, cached by the browser) has loaded.

Quantising costs little: on the 1,000 test questions the in-browser version reaches 58.9%
hit@10 against 60.6% at full precision, almost all of it from the int8 query encoder
(int8 statute and case embeddings change nothing measurable). `python space/build.py
<model> space/web` rebuilds the data files.

It shows retrieval only: a 4B model would take minutes per answer on a phone, and hosted
GPU Spaces are not free.

## Usage

```bash
pip install "fundstelle[retrieval,answer,serve] @ git+https://github.com/dogapaksoy/fundstelle.git"
fundstelle download                       # statutes from gesetze-im-internet.de
fundstelle eval --split test bm25 dense:BAAI/bge-m3
fundstelle train --questions 30000 --out models/e5-small-gerlayqa-full   # ~3 h on 4 cores
M=models/e5-small-gerlayqa-full
fundstelle eval --split test "dense:$M+2*cases:$M"   # best: direct + similar cases
fundstelle answers -n 40                  # end-to-end answers with Qwen3-4B
fundstelle serve
```

## Limitations

- **The checks are not a proof.** NLI catches nine in ten negated or misattributed
  rules; the qualifier check flags most dropped conditions but is a word list, not
  understanding (1 of 6 problems in the audit got through both). The statute text is
  always shown next to each rule.
- **Not legal advice.** The assistant restates statutes and points to them. Whether a
  rule applies to a case depends on facts and case law it does not know; the
  *Einschätzung* is a model's guess and is labelled as such.
- **Three laws.** BGB, StGB, ZPO, because GerLayQA covers them. Questions about
  residence law or social benefits need other statutes and other training data.
- **Gold labels are partial.** A lawyer cites the norms they needed for their answer, not
  every relevant norm. Retrieval and citation scores against them are lower bounds.
- **Statutes change, questions are older.** The questions are from past years; the
  statute text is current. A few gold norms (1%) no longer exist and those questions are
  excluded.
- **CPU latency.** Retrieval takes 0.05 s; a local 4B model takes 2–3 minutes per answer
  on 4 cores. A deployment wants a GPU or a hosted model (the service supports both).

## License

MIT. GerLayQA is Apache-2.0. Statute texts are official works and not subject to
copyright (§ 5 UrhG).
