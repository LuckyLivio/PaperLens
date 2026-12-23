"""Writing plan updates are checkpointed, scoped and optional."""

from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from research import engine, review, synthesis

QUESTION = "How do models for sparse training differ in method and measured accuracy?"
SOURCES = [
    (
        "We propose a mask architecture to support sparse training in a dense network. "
        "The results show improved accuracy in our sparse training setting."
    ),
    (
        "We introduce a method using iterative sparse training with smaller batches. "
        "We evaluated the accuracy of the smaller model on the test data."
    ),
]


def state():
    papers = [
        {"title": "Sparse training " + name, "version": 1, "id": name, "access": "abstract", "abstract": text}
        for name, text in zip(["first", "second"], SOURCES)
    ]
    settings = {
        "online": False,
        "generative": True,
        "review": True,
        "ranker": "bm25",
        "adaptive": False,
        "model": False,
    }
    return engine.initial({"topic": QUESTION, "papers": papers}, settings)


def test_writing_resume(monkeypatch):
    cfg = {"configurable": {"thread_id": uuid4().hex}}
    app = engine.workflow(InMemorySaver())
    result = app.invoke(state(), cfg, interrupt_after=["analysis_agent"])
    assert app.get_state(cfg).next == ("writing",)
    assert review.prepare(result, "analysis_agent") is None
    command = review.prepare(result, "writing")
    assert command
    planned = command.update["analysis"]["synthesis_plan"]["tasks"]
    sources = [t for t in planned if t["slot"].startswith("source-")]
    assert len(sources) == 2 and all(len(t["evidence_ids"]) == 1 for t in sources)
    joint = [t for t in planned if t["slot"].startswith("review-")]
    assert joint and all(len(set(t["evidence_ids"])) >= 2 for t in joint)

    def unavailable(*_):
        raise OSError("No model in this checkpoint test")

    monkeypatch.setattr(synthesis, "write", unavailable)
    updated = app.invoke(command, cfg, interrupt_after="*")
    assert app.get_state(cfg).next == ("verification",)
    assert updated["analysis"]["synthesis_plan"]["tasks"] == planned
    assert len(updated["insights"]) == len(planned)
    assert updated["warnings"] and not updated["budget"]["tokens"]
    final = app.invoke(None, cfg)
    assert all(i["status"] == "insufficient" for i in final["insights"] if i["origin"] == "gap")


def test_review_respects_budget_gap_and_opt_in():
    s = state()
    for name in ("plan", "retrieval", "evidence", "analysis"):
        fn = getattr(engine, name)
        s.update(fn(s, None) if name == "evidence" else fn(s))
    assert review.prepare(s, "writing")
    s["settings"]["review"] = False
    assert review.prepare(s, "writing") is None
    s["settings"]["review"] = True
    s["budget"]["tokens"] = 11000
    assert review.prepare(s, "writing") is None
    s["budget"]["tokens"] = 0
    s["analysis"]["synthesis_plan"]["missing"] = "insufficient conditions"
    assert review.prepare(s, "writing") is None
    s["analysis"]["synthesis_plan"].update(missing="", measurements=[{"axis": "speed"}])
    assert review.prepare(s, "writing") is None


def test_attribution_of_repeated_object():
    row = {
        "text": "AAA outputs motor commands, while BBB generates motor commands from visual goals.",
        "evidence_ids": ["a", "b"],
        "passages": ["AAA computes motor actions.", "BBB assigns rewards from visual goals."],
    }
    owners = {"a": "first", "b": "second"}
    assert review.cross_assigned(row, owners)
    row["text"] = "AAA outputs motor commands, while BBB predicts rewards from visual goals."
    assert not review.cross_assigned(row, owners)
    row["text"] = "AAA outputs motor commands, while BBB generates motor commands from visual goals."
    row["passages"] = ["AAA computes motor commands.", "BBB generates motor commands."]
    assert not review.cross_assigned(row, owners)


def test_malformed_extract_is_not_a_finding():
    assert not review.complete_excerpt("Previous work has focused on the same network architec-")
    assert not review.complete_excerpt("One approach to learning from data")
    assert not review.complete_excerpt("Figure 4. Model training conditions.")
    assert review.complete_excerpt("We report retrieval performance across four datasets.")
