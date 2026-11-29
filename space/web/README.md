---
title: fundstelle
emoji: ⚖️
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
license: mit
models:
- dogapaksoyy/fundstelle-e5-small-gerlayqa
datasets:
- ViolaCamille/GerLayQA
short_description: Finds the German statutes a lawyer would cite
---

# fundstelle

Describe a legal problem in your own words (German); fundstelle finds the norms of the
BGB, StGB and ZPO a lawyer would likely cite, and shows similar past cases. Runs entirely
in the browser (transformers.js, int8 ONNX); the question never leaves the device.

Ranking fuses a fine-tuned e5-small retriever with the votes of the 30 most similar
questions from [GerLayQA](https://huggingface.co/datasets/ViolaCamille/GerLayQA) (real
questions answered by lawyers). On 1,000 held-out questions, a norm the lawyer cited is
among the first ten for 59% with this in-browser int8 version (61% at full precision).

Retrieval only; the full project, with answers whose every statement is checked against
the statute it cites, is on [GitHub](https://github.com/dogapaksoy/fundstelle).
Not legal advice. Statute texts: gesetze-im-internet.de (official works, § 5 UrhG).
Case excerpts: GerLayQA (Apache-2.0).
