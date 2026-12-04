"""Release regression checks for source-backed list recovery and the bounded ablation."""

from copy import deepcopy
import json

import pymupdf
import pytest

from paperlens.pdf_domain.list_markers import restore_list_markers
from paperlens.ranking.answer_coverage import coverage_bonus
from paperlens.app import Library, ROOT, file_hash


@pytest.mark.parametrize("rotation", [0, 90])
def test_real_pdf_glyph_restoration_preserves_original_block_and_rotated_box(tmp_path, rotation):
    path = tmp_path / "marker.pdf"
    text = "Measure signal amplitude."
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=600)
        page.insert_htmlbox((40, 50, 350, 120), f"<p>• {text}</p>", css="p { margin: 0 }")
        words = page.get_text("words")
        assert words[0][4] == "•"
        page.set_rotation(rotation)
        area = pymupdf.Rect(words[0][:4])
        for word in words[1:]:
            area |= pymupdf.Rect(word[:4])
        def normalized(rect):
            box = rect * page.rotation_matrix
            return [box.x0/page.rect.width, box.y0/page.rect.height, box.x1/page.rect.width, box.y1/page.rect.height]
        # Rotation transforms both the source box and marker. In a 90-degree viewport
        # the original first line reads down the page.
        source = {"block_id": "b", "page_index": 0, "bbox": normalized(area),
                  "coordinate_space": "pdf-rotated-normalized-top-left"}
        glyph_box = normalized(pymupdf.Rect(words[0][:4]))
        pdf.save(path)
    doc = {"blocks": [{"block_id": "b", "type": "text", "text": text}]}
    original = [{"paragraph_id": "p", "section_path": ["Method"], "section_id": "s", "text": text,
                 "sources": [source]}]
    snapshot = deepcopy(original)
    rows, observed = restore_list_markers(doc, original, path)
    assert rows[0]["text"] == "• " + text
    assert observed[0]["bbox"] == pytest.approx(glyph_box)
    assert rows[0]["original_parts"][0]["text"] == text and original == snapshot
    assert (observed[0]["origin"], observed[0]["block_id"]) == ("pdf_text_layer", "b")
    other = original[0] | {"text": "Estimate signal amplitude."}
    other_doc = {"blocks": [doc["blocks"][0] | {"text": other["text"]}]}
    assert restore_list_markers(other_doc, [other], path) == ([other], [])


def test_evidence_coverage_is_bounded_and_requires_topic_and_evidence():
    query = "How many sensors were installed?"
    assert coverage_bonus(query, "We installed 12 sensors.") == .75
    assert coverage_bonus(query, "The authors describe their sensors in Figure 12.") == 0
    assert coverage_bonus(query, "We recorded 12 specimens. The sensors are discussed elsewhere.") == 0
    assert coverage_bonus("Why are sensors unreliable?", "Sensors are unreliable because moisture corrodes contacts.") == .75
    assert coverage_bonus("Explain the result.", "Table 3 reports a number.") == 0


def test_release_assembly_refuses_a_different_source_recovery_implementation(tmp_path):
    lib = Library(tmp_path / "library", "native", tmp_path / "python.exe", tmp_path, None, tmp_path, tmp_path)
    lib.final_selection = tmp_path / "release.json"
    marker = "paperlens/pdf_domain/list_markers.py"
    policy = {"stage": "before_rerank", "frozen_files": {
        marker: file_hash(ROOT / marker), "artifacts/v5/selection.json": file_hash(lib.assembly_selection)}}
    lib.final_selection.write_text(json.dumps(policy))
    assert lib.selected_assembly_stage(30) == "before_rerank"
    policy["frozen_files"][marker] = "different code"
    lib.final_selection.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="evaluated release"):
        lib.selected_assembly_stage(30)
