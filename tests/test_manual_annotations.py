import pymupdf
import pytest
from pydantic import ValidationError

from paperlens.manual_annotations import (
    AnnotationDraft,
    AnnotationError,
    AnnotationStore,
    EvidenceRegion,
    evaluate_annotation,
    preview,
)
from paperlens.parsing import COORDINATE_SPACE


@pytest.fixture
def source_pdf(tmp_path):
    path = tmp_path / "source.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=400)
        page.insert_text((55, 71), "Short translations receive a penalty.")
        page.insert_text((54, 150), "A separate paragraph is outside the rectangle.")
        page.set_cropbox(pymupdf.Rect(16, 30, 294, 362))
        page.set_rotation(90)
        second = pdf.new_page(width=300, height=400)
        second.insert_text((50, 70), "Each translation is a candidate.")
        pdf.save(path)
    with pymupdf.open(path) as pdf:
        page = pdf[0]
        word_boxes = page.get_text("words")
        text_bounds = pymupdf.Rect(word_boxes[0][:4])
        for word in word_boxes[1:5]:
            text_bounds.include_rect(pymupdf.Rect(word[:4]))
        visible = (text_bounds + (-1, -1, 1, 1)) * page.rotation_matrix
        box = (visible.x0 / page.rect.width, visible.y0 / page.rect.height,
               visible.x1 / page.rect.width, visible.y1 / page.rect.height)
    return path, box


def make_draft(box, quote="Short translations receive a penalty.", **fields):
    return AnnotationDraft(**({
        "question": "How are short translations scored?",
        "evidence": [{"page_index": 0, "bbox": box, "quote": quote}],
    } | fields))


def test_pdf_preview_extracts_only_the_rotated_cropbox_selection(source_pdf):
    path, bbox = source_pdf
    selected = preview(path, EvidenceRegion(page_index=0, bbox=bbox))
    assert selected == {"page_index": 0, "bbox": list(bbox), "coordinate_space": COORDINATE_SPACE,
                        "quote": "Short translations receive a penalty."}
    other = preview(path, EvidenceRegion(page_index=1, bbox=(.12, .10, .88, .22)))
    assert other["quote"] == "Each translation is a candidate."


def test_region_failures_are_explicit(source_pdf):
    path, _ = source_pdf
    with pytest.raises(ValidationError, match="nonempty rectangle"):
        EvidenceRegion(page_index=0, bbox=(.5, .5, .2, .2))
    with pytest.raises(AnnotationError, match="no embedded text"):
        preview(path, EvidenceRegion(page_index=0, bbox=(.0, .0, .02, .05)))
    with pytest.raises(AnnotationError, match="page no longer exists"):
        preview(path, EvidenceRegion(page_index=2, bbox=(.0, .0, .02, .05)))


def test_verified_notes_reload_update_and_delete_in_their_own_library(source_pdf, tmp_path):
    path, bbox = source_pdf
    store = AnnotationStore(tmp_path / "library")
    with pytest.raises(AnnotationError, match="does not contain this quote"):
        store.save("pdf-a", path, make_draft(bbox, "A separate paragraph"))
    assert store.list("pdf-a") == []
    created = store.save("pdf-a", path, make_draft(bbox))
    assert created["revision"] == 1
    restarted = AnnotationStore(tmp_path / "library")
    assert restarted.list("pdf-a") == [created]
    assert restarted.list("pdf-b") == []
    with pytest.raises(AnnotationError, match="does not exist"):
        restarted.get("pdf-b", created["id"])

    edited = make_draft(bbox, "receive a penalty", annotation_id=created["id"], revision=1,
                        question="What happens to short translations?")
    saved = restarted.save("pdf-a", path, edited)
    assert saved["revision"] == 2
    assert saved["created_at"] == created["created_at"]
    assert saved["evidence"][0]["quote"] == "receive a penalty"
    with pytest.raises(AnnotationError, match="edited in another window"):
        restarted.save("pdf-a", path, edited)
    restarted.delete("pdf-a", created["id"])
    assert store.list("pdf-a") == []


def test_annotation_evaluation_requires_same_page_text_and_location_and_counts_misses():
    anchor = {"page_index": 0, "bbox": [.15, .2, .5, .3], "coordinate_space": COORDINATE_SPACE}
    annotation = {"id": "test", "revision": 1, "question": "What matters?", "evidence": [
        anchor | {"quote": "clip-count precision"}, anchor | {"quote": "final cost"},
    ]}
    rows = [
        {"paragraph_id": "off_page", "text": "Clipped Precision: Clip-count precision.",
         "sources": [anchor | {"page_index": 1}]},
        {"paragraph_id": "different_box", "text": "Clip-count precision.",
         "sources": [anchor | {"bbox": [.15, .71, .5, .85]}]},
        {"paragraph_id": "genuine", "text": "Use clip-count precision before multiplying.", "sources": [anchor]},
        {"paragraph_id": "substring", "text": "prefinal cost is discounted.", "sources": [anchor]},
        {"paragraph_id": "outside_top", "text": "Final cost increases afterwards.", "sources": [anchor]},
        {"paragraph_id": "split", "text": "The final cost is", "sources": [anchor]},
    ]
    hits = [rows[0], rows[2], rows[4]]
    graded = evaluate_annotation(annotation, rows, hits, limit=2)
    assert graded["evidence"][0]["candidate_ids"] == ["genuine"]
    assert graded["evidence"][1]["candidate_ids"] == ["outside_top", "split"]
    assert graded["evidence"][1]["rank"] is None
    assert graded["hit_at_k"] and graded["first_hit_rank"] == 2
    assert graded["matched_evidence_count"] == 2
    assert graded["rr_at_k"] == graded["recall_at_k"] == .5

    absent = evaluate_annotation(annotation, rows[:3], hits[:1], limit=1)
    assert absent["matched_evidence_count"] == 1 and absent["evidence_count"] == 2
    assert not absent["hit_at_k"] and absent["first_hit_rank"] is None
    assert absent["rr_at_k"] == absent["recall_at_k"] == 0
