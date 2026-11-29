from fundstelle.answer import FALLBACK, Answerer, cite, schema
from fundstelle.corpus import Passage
from fundstelle.llm import ScriptedBackend

P = [
    Passage(
        "BGB § 573 Abs. 1",
        "BGB",
        "§ 573",
        "Ordentliche Kündigung des Vermieters",
        "(1) Der Vermieter kann nur kündigen, wenn er ein berechtigtes Interesse hat.",
    ),
    Passage("BGB § 1", "BGB", "§ 1", "Beginn der Rechtsfähigkeit", "Die Rechtsfähigkeit ..."),
]


def fake_support(premise: str, hypothesis: str) -> float:
    return 0.9 if "berechtigtes Interesse" in premise and "Interesse" in hypothesis else 0.1


def point(cite, rule, relevance="Das betrifft Ihren Fall."):
    return {"cite": cite, "rule": rule, "relevance": relevance}


def test_unsupported_rules_are_dropped_and_repeats_removed():
    rule = "Der Vermieter braucht ein berechtigtes Interesse [BGB § 573 Abs. 1]."
    llm = ScriptedBackend([{"points": [
        point("BGB § 573 Abs. 1", rule), point("BGB § 573 Abs. 1", rule),
        point("BGB § 573 Abs. 1", "Die Frist beträgt drei Monate."),
    ]}])  # fmt: skip
    a = Answerer(llm, fake_support)("Darf mein Vermieter kündigen?", P)
    assert len(a.draft) == 2
    assert [p.rule for p in a.kept] == ["Der Vermieter braucht ein berechtigtes Interesse."]
    assert a.kept[0].missing == ["nur"]  # the statute says "nur", the rule doesn't
    assert a.text() == (  # so the statute's own sentence is shown instead of the paraphrase
        "§ 573 Abs. 1 BGB: „Der Vermieter kann nur kündigen, wenn er ein berechtigtes Interesse "
        "hat.“ (Wortlaut) Einschätzung: Das betrifft Ihren Fall."
    )
    assert a.cited_norms() == ["BGB § 573"]


def test_no_point_left_means_fallback():
    llm = ScriptedBackend([{"points": [point("BGB § 1", "Die Frist ist kurz.")]}])
    a = Answerer(llm, fake_support)("Wie lange ist die Frist?", P)
    assert a.abstained and a.text() == FALLBACK


def test_schema_only_allows_shown_citations_and_bad_json_abstains():
    s = schema(["BGB § 1"])
    assert s["properties"]["points"]["items"]["properties"]["cite"]["enum"] == ["BGB § 1"]
    assert Answerer(ScriptedBackend(["not json"]))("?", P).abstained
    assert cite("StGB § 242 Abs. 2") == "§ 242 Abs. 2 StGB"


def test_perturbations_flip_meaning_and_numbers():
    from fundstelle.perturb import change_number, negate, run

    assert negate("Der Vermieter kann nur kündigen, wenn er ein Interesse hat.") == (
        "Der Vermieter kann nicht kündigen, wenn er ein Interesse hat."
    )
    assert negate("Der Käufer muss nicht zahlen.") == "Der Käufer muss zahlen."
    assert change_number("Die Frist beträgt zwei Wochen.") == "Die Frist beträgt vier Wochen."
    kept = {"cite": "BGB § 573 Abs. 1", "rule": "Er muss ein berechtigtes Interesse haben."}
    row = {"draft": [{"cite": p.id} for p in P], "kept": [kept]}
    counts = run([row], {p.id: p for p in P}, fake_support)["counts"]
    assert counts["wrong passage"] == [1, 1]  # § 1 does not support it


def test_missing_qualifiers_finds_dropped_and_inverted_conditions():
    from fundstelle.answer import missing_qualifiers

    law = (
        "(1) Der Besteller kann wegen eines Mangels des Werkes nach erfolglosem Ablauf einer "
        "Frist den Mangel selbst beseitigen, wenn nicht der Unternehmer die Nacherfüllung zu "
        "Recht verweigert. Satz 2 bleibt unberührt."
    )
    wrong = "Der Besteller kann den Mangel selbst beseitigen, wenn der Unternehmer verweigert."
    assert missing_qualifiers(law, wrong) == ["nicht"]
    right = (
        "Der Besteller kann den Mangel beseitigen, wenn der Unternehmer nicht zu Recht verweigert."
    )
    assert missing_qualifiers(law, right) == []


def test_whole_norms_adds_the_other_absaetze_of_retrieved_norms():
    from fundstelle.answer import whole_norms

    abs2 = Passage("BGB § 573 Abs. 2", "BGB", "§ 573", "Ordentliche Kündigung", "(2) Eigenbedarf")
    by_norm = {"BGB § 573": [P[0], abs2], "BGB § 1": [P[1]]}
    assert [p.id for p in whole_norms([P[0], P[1]], by_norm, norms=1)] == [
        "BGB § 573 Abs. 1", "BGB § 573 Abs. 2"
    ]  # fmt: skip
    assert len(whole_norms([P[0], P[1]], by_norm, norms=2, max_chars=10)) == 1


def test_prompt_lists_only_hints_for_shown_norms():
    from fundstelle.answer import prompt

    user = prompt("Darf er kündigen?", P, hints=[("BGB § 573", 12), ("BGB § 574", 9),
                                                 ("BGB § 1", 1)])[1]["content"]  # fmt: skip
    assert "§ 573 BGB (12 von 30)" in user
    assert "§ 574" not in user and "§ 1 BGB" not in user  # not shown / only one case
    assert "Hinweis" not in prompt("?", P)[1]["content"]
