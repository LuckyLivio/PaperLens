"""Local human annotations verified against the selected region of the source PDF."""

from contextlib import closing
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import sqlite3
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator
import pymupdf

from .parsing import COORDINATE_SPACE
from .pdf_domain.reconstruct import normalized_text
from .ranking.features import words


class AnnotationError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


class EvidenceRegion(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    page_index: int = Field(ge=0)
    bbox: tuple[float, float, float, float]

    @field_validator("bbox")
    @classmethod
    def valid_box(cls, value):
        l, t, r, b = value
        if not (all(isfinite(x) and 0 <= x <= 1 for x in value) and l < r and t < b):
            raise ValueError("Evidence must have a nonempty rectangle within the selected PDF page.")
        return value


class EvidenceDraft(EvidenceRegion):
    quote: str = Field(min_length=1, max_length=16000)


class AnnotationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    annotation_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    revision: int | None = Field(default=None, ge=1)
    question: str = Field(min_length=1, max_length=512)
    evidence: list[EvidenceDraft] = Field(min_length=1, max_length=12)


def _strip_space(text):
    return " ".join(text.split())


def _excerpt(pdf, region):
    if pdf.needs_pass:
        raise AnnotationError(422, "The PDF is locked. Import an unlocked copy to annotate it.")
    if region.page_index >= len(pdf):
        raise AnnotationError(422, "The selected page no longer exists in this PDF.")
    page = pdf[region.page_index]
    l, t, r, b = region.bbox
    width, height = page.rect.width, page.rect.height
    visual = pymupdf.Rect(l * width, t * height, r * width, b * height)
    clip = visual * page.derotation_matrix
    quote = page.get_text("text", clip=clip, sort=True).strip()
    if not _strip_space(quote):
        raise AnnotationError(422, "This selection contains no embedded text. Draw around visible PDF text and try again.")
    if len(quote) > 16000:
        raise AnnotationError(422, "Select a smaller evidence region.")
    return {"page_index": region.page_index, "bbox": list(region.bbox),
            "coordinate_space": COORDINATE_SPACE, "quote": quote}


def _open(pdf_path):
    try:
        return pymupdf.open(pdf_path, filetype="pdf")
    except (RuntimeError, ValueError, OSError) as error:
        raise AnnotationError(409, "The source PDF could not be opened. Reimport it to verify the evidence.") from error


def preview(pdf_path, region):
    """Return text actually extracted from the currently selected source rectangle."""
    with _open(pdf_path) as pdf:
        return _excerpt(pdf, region)


class AnnotationStore:
    """Store per-document notes beside the ignored local document library."""

    def __init__(self, directory):
        self.path = Path(directory) / "manual-annotations.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS human_annotations (
                doc_id TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
                question TEXT NOT NULL, evidence TEXT NOT NULL, created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, PRIMARY KEY (doc_id, id)
            )""")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _decode(row):
        values = dict(row)
        values["evidence"] = json.loads(values["evidence"])
        return values

    def list(self, doc_id):
        with closing(self.connect()) as db:
            return [self._decode(row) for row in db.execute(
                """SELECT * FROM human_annotations WHERE doc_id=?
                   ORDER BY updated_at DESC, id""", (doc_id,),
            )]

    def get(self, doc_id, annotation_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM human_annotations WHERE doc_id=? AND id=?",
                             (doc_id, annotation_id)).fetchone()
        if row is None:
            raise AnnotationError(404, "This saved annotation does not exist for the open PDF.")
        return self._decode(row)

    def save(self, doc_id, pdf_path, draft):
        seen, evidence = set(), []
        with _open(pdf_path) as pdf:
            for region in draft.evidence:
                excerpt = _excerpt(pdf, region)
                wanted = _strip_space(region.quote)
                if not wanted or wanted not in _strip_space(excerpt["quote"]):
                    raise AnnotationError(422, f"Page {region.page_index + 1} does not contain this quote inside the selected region.")
                key = region.page_index, region.bbox, wanted
                if key in seen:
                    raise AnnotationError(422, "The same source region and quote cannot be added twice.")
                seen.add(key)
                evidence.append(excerpt | {"quote": region.quote.strip()})
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        encoded = json.dumps(evidence, ensure_ascii=False)
        annotation_id = draft.annotation_id or uuid4().hex
        with closing(self.connect()) as db, db:
            if draft.annotation_id is None:
                db.execute("INSERT INTO human_annotations VALUES (?, ?, 1, ?, ?, ?, ?)",
                           (doc_id, annotation_id, draft.question, encoded, now, now))
            else:
                updated = db.execute("""UPDATE human_annotations
                    SET revision=revision+1, question=?, evidence=?, updated_at=?
                    WHERE doc_id=? AND id=? AND revision=?""",
                    (draft.question, encoded, now, doc_id, annotation_id, draft.revision))
                if not updated.rowcount:
                    existing = db.execute("SELECT 1 FROM human_annotations WHERE doc_id=? AND id=?",
                                          (doc_id, annotation_id)).fetchone()
                    if existing is None:
                        raise AnnotationError(404, "This saved annotation does not exist for the open PDF.")
                    raise AnnotationError(409, "This annotation was edited in another window. Reload it before saving.")
            row = db.execute("SELECT * FROM human_annotations WHERE doc_id=? AND id=?",
                             (doc_id, annotation_id)).fetchone()
        return self._decode(row)

    def delete(self, doc_id, annotation_id):
        with closing(self.connect()) as db, db:
            removed = db.execute("DELETE FROM human_annotations WHERE doc_id=? AND id=?",
                                 (doc_id, annotation_id))
            if not removed.rowcount:
                raise AnnotationError(404, "This saved annotation does not exist for the open PDF.")


def _text_key(text):
    return " " + " ".join(words(normalized_text(text))) + " "


def _source_covers(region, source):
    if (source.get("page_index") != region["page_index"]
            or source.get("coordinate_space") != COORDINATE_SPACE or not source.get("bbox")):
        return False
    l, t, r, b = region["bbox"]
    sl, st, sr, sb = source["bbox"]
    overlap = max(0, min(r, sr) - max(l, sl)) * max(0, min(b, sb) - max(t, st))
    return overlap >= .15 * (r - l) * (b - t)


def evaluate_annotation(annotation, candidate_rows, hits, *, limit):
    """Grade real ranked hits against independently selected text and source geometry."""
    ranks = {hit["paragraph_id"]: rank for rank, hit in enumerate(hits[:limit], 1)}
    candidates = [(row, _text_key(row["text"])) for row in candidate_rows]
    evidence = []
    for region in annotation["evidence"]:
        phrase = _text_key(region["quote"])
        # Word delimiters avoid matching a quote inside an unrelated word.
        matching = [
            row["paragraph_id"] for row, text in candidates
            if phrase != "  " and phrase in text and any(_source_covers(region, src) for src in row["sources"])
        ]
        found = min((ranks[key] for key in matching if key in ranks), default=None)
        evidence.append(region | {"candidate_ids": matching, "rank": found})
    observed = [region["rank"] for region in evidence if region["rank"] is not None]
    first = min(observed, default=None)
    return {
        "annotation_id": annotation["id"], "revision": annotation["revision"],
        "question": annotation["question"], "limit": limit, "evidence": evidence,
        "evidence_count": len(evidence), "matched_evidence_count": sum(bool(row["candidate_ids"]) for row in evidence),
        "retrieved_evidence_count": len(observed), "hit_at_k": bool(observed),
        "recall_at_k": len(observed) / len(evidence), "rr_at_k": 1 / first if first else 0.0,
        "first_hit_rank": first,
    }
