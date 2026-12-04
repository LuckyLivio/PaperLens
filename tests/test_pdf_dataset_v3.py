import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from scripts.pdf_dataset_v3 import PDFWords, labeled_questions


class PhysicalMappingTests(unittest.TestCase):
    def test_across_pages_and_rotation_keeps_separate_boxes(self):
        before = "First the agreement uses uncommon orthogonal rules"
        after = "for each independent candidate in the diagram."
        with TemporaryDirectory() as directory:
            path = Path(directory) / "two-pages.pdf"
            with pymupdf.open() as doc:
                doc.new_page(width=595, height=842).insert_text((48, 710), before)
                second = doc.new_page(width=595, height=842)
                second.insert_text((53, 65), after)
                second.set_rotation(90)
                doc.save(path)
            result = PDFWords(path).align(f"{before} {after}")
        self.assertEqual(result["mapping_status"], "matched")
        self.assertEqual(result["coverage"], 1)
        self.assertEqual([loc["page_index"] for loc in result["locations"]], [0, 1])
        self.assertGreater(result["locations"][0]["bbox"][1], .8)
        self.assertGreater(result["locations"][1]["bbox"][0], .8)
        for row in result["locations"]:
            left, top, right, bottom = row["bbox"]
            self.assertTrue(0 <= left < right <= 1 and 0 <= top < bottom <= 1)

    def test_two_disjoint_equal_matches_are_not_arbitrarily_selected(self):
        text = "There are seven distinct response patterns in this report."
        with TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.pdf"
            with pymupdf.open() as doc:
                for _ in range(2):
                    doc.new_page().insert_text((60, 100), text)
                doc.save(path)
            result = PDFWords(path).align(text)
        self.assertEqual(result["mapping_status"], "ambiguous")
        self.assertEqual(result["locations"], [])

    def test_union_keeps_unknown_text_and_distinguishes_unanswerable(self):
        value = {"full_text": [{"section_name": "Topic", "paragraphs": ["Known evidence"]}], "qas": [
            {"question_id": "q1", "question": "One", "answers": [
                {"answer": {"evidence": ["Known evidence", "Unknown evidence"]}},
                {"answer": {"evidence": ["Known evidence", "FLOAT SELECTED: Image"]}},
            ]},
            {"question_id": "q2", "question": "Two", "answers": [
                {"answer": {"unanswerable": True, "evidence": ["Ignored"]}},
            ]},
        ]}
        answer, none = labeled_questions("42", value)
        self.assertEqual(answer["status"], "answerable")
        self.assertEqual(len(answer["evidence"]), 2)
        self.assertEqual({e["qas_alignment"] for e in answer["evidence"]}, {"unique", "unmatched"})
        self.assertEqual(answer["visual_evidence_count"], 1)
        self.assertEqual(none["status"], "unanswerable")
        self.assertEqual(none["evidence"], [])
