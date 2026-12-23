"""Pure input-contract checks, not model runs or performance estimates."""

from decimal import Decimal

import pytest

from research.accuracy import claims, reader, requests, verify
from research.accuracy.context import Context

PAPERS = [{"id": "a", "title": "Study A"}, {"id": "b", "title": "Study B"}]
CARDS = [
    {
        "id": "a1",
        "page": 1,
        "paper_id": "a",
        "kind": "text",
        "text": "System A had a mean response time of 15.5 ms on the first corpus.",
    },
    {
        "id": "b2",
        "page": 1,
        "paper_id": "b",
        "kind": "text",
        "text": "System B had a mean response time of 13.5 ms on the second corpus.",
    },
    {
        "id": "a3",
        "page": 2,
        "paper_id": "a",
        "kind": "text",
        "text": "The experiment for System A used a 6-hour timeout on the first corpus.",
    },
]
TASK = "What are the system response times?"
CTX = Context(PAPERS, CARDS, requests.automatic(TASK, PAPERS))


def element(sources, text=None):
    return {
        "kind": "reported",
        "text": text or CARDS[0]["text"],
        "evidence": sources,
        "aspects": ["D1"],
    }


def submit(*items):
    return reader.assemble(
        {"claims": list(items), "missing": []}, TASK, CTX, "contract"
    )


def decision(status="SUPPORTED", codes=("E1",), issue="none", repair=""):
    return {
        "claim": "C1",
        "status": status,
        "evidence": list(codes),
        "issue": issue,
        "repair": repair,
    }


def check(item, record, repair=True):
    block, _ = verify.describe([item], CTX, allow_repair=repair)
    return verify.validate(record, item, CTX, block["C1"], repair)


@pytest.mark.parametrize(
    "source",
    [
        [],
        ["E0"],
        ["E8"],
        ["V1"],
        ["E1", "E9"],
        ["E1", "E2"] * 3,
        "E1 and E2",
        None,
        [{}],
    ],
)
def test_unknown_citation_cannot_publish_or_become_refusal(source):
    out = submit(element(source))
    assert not out["drafts"] and not out["gaps"] and out["invalid"]


def test_reject_unsupported_and_unsafe_fields():
    out = submit(
        None,
        element(["E1"], "<script>alert(1)</script>"),
        element(["E1"], "[E2] Ambiguous"),
        element(["E2"]) | {"kind": "calculation"},
    )
    assert not out["drafts"]
    with pytest.raises(ValueError):
        claims.bind(TASK, PAPERS, "claim", CARDS[:1], quotes=[CARDS[1]["text"]])
    with pytest.raises(ValueError):
        claims.bind(TASK, PAPERS, "claim", CARDS[:1], quotes=[])
    with pytest.raises(ValueError):
        claims.bind(TASK, PAPERS, "claim", [CARDS[0] | {"paper_id": "unavailable"}])
    with pytest.raises(ValueError):
        reader.cited(submit(element(["E1"]))["drafts"], CARDS[1:])


def test_unambiguous_refusal_requires_a_real_gap():
    assert reader.unchecked(submit()) == []
    out = reader.assemble(
        {"claims": [], "missing": ["No matching conditions."]}, TASK, CTX, "contract"
    )
    assert out["gaps"][0]["origin"] == "gap" and out["gaps"][0]["evidence_ids"] == []
    assert out["gaps"][0]["status"] == "insufficient"


def test_binding_persists_only_with_same_sources_and_statement():
    it = submit(element(["[E1]", "E1"]))["drafts"][0]
    lookup = {c["id"]: c for c in CARDS}
    assert not claims.intact(it, lookup, PAPERS)
    item, patched = check(it, decision())
    assert (
        item["status"] == "supported"
        and not patched
        and claims.intact(item, lookup, PAPERS)
    )
    assert not claims.intact(item, lookup, [PAPERS[0] | {"version": 2}, PAPERS[1]])
    assert not claims.intact(item | {"text": "Changed"}, lookup, PAPERS)
    for change in [
        {"page": 3},
        {"paper_id": "b"},
        {"text": "different"},
        {"bbox": [0, 0, 0.3, 0.6]},
    ]:
        assert not claims.intact(item, lookup | {"a1": CARDS[0] | change}, PAPERS)


def test_no_cross_source_vote_impersonation():
    item = submit(element(["E1"]))["drafts"][0]
    assert check(item, decision(codes=["E2"]))[0]["status"] != "supported"
    out, repair = check(
        item, decision("INSUFFICIENT", ["E2"], "citation", CARDS[1]["text"])
    )
    assert out["status"] != "supported" and repair is None
    with pytest.raises(ValueError):
        check(item, decision("UNKNOWN"))


def test_repaired_claim_never_inherits_verdict():
    it = submit(
        element(["E1"], CARDS[0]["text"] + " All other settings are identical.")
    )["drafts"][0]
    patch = decision("PARTIALLY_SUPPORTED", ["E1"], "setting", CARDS[0]["text"])
    old, new = check(it, patch)
    assert old["verification_status"] == "PARTIALLY_SUPPORTED"
    assert old["status"] == new["status"] == "insufficient"
    assert old["id"] != new["id"]
    assert check(new, decision(), False)[0]["status"] == "supported"
    assert not check(it, patch, False)[1]


def test_quantities_and_ids():
    assert verify.quantities("A100, 2.5%, 12,400, .54，约−0.22，1e-3") == [
        (Decimal("2.5"), True),
        (Decimal(12400), False),
        (Decimal(".54"), False),
        (Decimal("-.22"), False),
        (Decimal(".001"), False),
    ]
    bad = submit(element(["E1"], "System A took 13.5 ms."))["drafts"][0]
    assert check(bad, decision())[0]["status"] != "supported"
    bad = submit(element(["E1"], "System A used an H100."))["drafts"][0]
    assert check(bad, decision())[0]["status"] != "supported"
    assert verify.quantities("1e999999999") == []
    assert (
        verify.flags(
            {"text": "通过率为 34%。", "kind": "reported"},
            [CARDS[0] | {"text": "the pass fraction was 0.34"}],
            PAPERS,
        )["hard"]
        == []
    )


def test_two_required_papers():
    it = submit(
        element(["E1", "E2"], "Systems A and B used distinct corpora.")
        | {"kind": "incomparable"}
    )["drafts"][0]
    assert check(it, decision())[0]["status"] != "supported"
    judged = check(it, decision(codes=["E1", "E2"]))[0]
    assert judged["status"] == "supported"
    assert judged["dependencies"] == ["a", "b"]
    assert len(judged["bindings"]) == 2
    assert (
        verify.hybrid(judged | {"nli": 0.1, "nli_contradiction": 0.9})["status"]
        == "supported"
    )
    assert (
        verify.hybrid(
            judged | {"kind": "reported", "nli": 0.1, "nli_contradiction": 0.9}
        )["status"]
        != "supported"
    )


def test_development_direct_json_uses_cap_and_rejects_unknown_source():
    import json
    from types import SimpleNamespace

    from eval26.read_trial import answer
    from research.accuracy.runtime import GEMMA

    class Client:
        name = GEMMA

        def generate(self, prompt, *, stage, cap, schema):
            assert stage == "direct answer JSON"
            assert cap == 2900 and schema is not None
            assert CARDS[0]["text"] in prompt[1]["content"]
            return json.dumps(
                {
                    "statements": [
                        {"text": CARDS[0]["text"], "evidence": "E1"},
                        {"text": "An unresolved statement.", "evidence": "E99"},
                    ],
                    "missing": [],
                }
            )

    result = answer(
        Client(),
        {"topic": TASK},
        CTX,
        SimpleNamespace(mode="direct-json", cap=2900),
        {},
    )
    assert [i["evidence_ids"] for i in result["insights"]] == [["a1"]]
    assert result["warnings"] == ["Unknown source code"]


@pytest.mark.parametrize(
    "line",
    [
        "[E1, E2] The studies differ.",
        "* The studies differ [E1][E2].",
        "1. The studies differ [E1], [E2].",
    ],
)
def test_direct_edge_citations_resolve_to_original_cards(line):
    out = reader.parse_direct(line, TASK, CTX, "contract")
    assert not out["invalid"]
    assert out["drafts"][0]["evidence_ids"] == ["a1", "b2"]
    assert out["drafts"][0]["text"].rstrip(".") == "The studies differ"
    assert out["drafts"][0]["status"] == "insufficient"


@pytest.mark.parametrize(
    "line",
    [
        "[E1] Conflicting records [E2].",
        "One part [E1] and another [E2].",
        "Unknown record [E9].",
        "GAP: unavailable [ E1 ]",
    ],
)
def test_ambiguous_or_unknown_citations_do_not_create_claims_or_gaps(line):
    out = reader.parse_direct(line, TASK, CTX, "contract")
    assert out["invalid"] and not out["drafts"] and not out["gaps"]


def test_structured_duplicate_suffix_must_agree_with_field():
    valid = submit(element("E1, [E2]", "Different corpora [E2, E1]."))
    assert valid["drafts"][0]["evidence_ids"] == ["a1", "b2"]
    assert not submit(element("E1", "Different corpora [E2]."))["drafts"]
