"""Deterministic adapter and geometry tests. Fixtures here are synthetic."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from paperlens.parsing import COORDINATE_SPACE
from paperlens.parsing.__main__ import mineru_environment, page_selection, run
from paperlens.parsing.document import bbox_in_view, normalize_middle, table_data


class DocumentParserTests(unittest.TestCase):
    def test_absolute_source_locations_and_cross_page_continuation(self):
        first = {
            "type": "paragraph_title", "index": 0, "level": 2, "bbox": [0.05, 0.1, 0.5, 0.15],
            "content": [{"type": "text", "content": "Experiments"}],
        }
        body = {
            "type": "text", "index": 1, "bbox": [0.05, 0.8, 0.6, 0.95],
            "content": [{"type": "text", "content": "The experiment uses"}],
        }
        continuation = {
            "type": "text", "index": 0, "bbox": [0.05, 0.04, 0.4, 0.2],
            "continues_prev": True,
            "content": [{"type": "text", "content": "a single model."}],
        }
        display_formula = {
            "type": "equation", "index": 5, "content": r"x^2 + y^2",
        }
        raw = {
            "schema": "docvortex.middle", "schema_version": "2.0",
            "pages": [
                {"page_idx": 1, "blocks": [first, body]},
                {"page_idx": 2, "blocks": [continuation, display_formula]},
            ],
        }
        source_pages = [
            {"page_index": index, "width": 800, "height": 600, "rotation": 0}
            for index in range(3)
        ]
        document = normalize_middle(raw, "test", "fixture.pdf", source_pages, {})
        paragraph, = document["paragraphs"]
        self.assertEqual(paragraph["text"], "The experiment uses a single model.")
        self.assertEqual(paragraph["section_path"], ["Experiments"])
        self.assertEqual([source["page_index"] for source in paragraph["sources"]], [1, 2])
        self.assertEqual(paragraph["sources"][0]["bbox"], body["bbox"])
        self.assertEqual(paragraph["sources"][0]["coordinate_space"], COORDINATE_SPACE)
        self.assertEqual(document["blocks"][-1]["latex"], r"x^2 + y^2")
        self.assertIsNone(document["blocks"][-1]["location"]["bbox"])
        self.assertEqual(document["parser"]["pages"], [1, 2])

    def test_schema_and_coordinate_validation(self):
        with self.assertRaisesRegex(ValueError, "2.0"):
            normalize_middle({"schema": "example", "schema_version": "2.0"}, "x", "fixture.pdf", [], {})
        self.assertIsNone(bbox_in_view([10, 10, 2, 2]))
        self.assertIsNone(bbox_in_view([0, 0, float("nan"), 1]))
        self.assertIsNone(bbox_in_view([0, 0, 4, 1]))
        self.assertEqual(bbox_in_view([50, 50, 250, 450], 500, 500), [0.1, 0.1, 0.5, 0.9])
        self.assertEqual(page_selection("3,1-2,2", 5), [0, 1, 2])
        with self.assertRaises(ValueError):
            page_selection("4-6", 5)

    def test_table_preserves_cells_and_strips_active_content(self):
        html = (
            '<table><tr><th colspan="2" style="display:none">Accuracy</th></tr>'
            '<tr><td>81.4%</td><td>—<img src="https://example.com/test"></td></tr>'
            '<tr><td>3.5 ms</td><td><script>hidden()</script></td></tr></table>'
        )
        result = table_data(html)
        self.assertEqual(result["table_rows"][0][0], {
            "text": "Accuracy", "rowspan": 1, "colspan": 2, "header": True,
        })
        self.assertEqual([cell["text"] for cell in result["table_rows"][1]], ["81.4%", "—"])
        self.assertEqual([cell["text"] for cell in result["table_rows"][2]], ["3.5 ms", ""])
        for discarded in ("<img", "https:", "script", "style=", "hidden"):
            self.assertNotIn(discarded, result["table_html"])

    def test_native_rotation_and_crop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / "geometry-fixture.pdf"
            anchor = "An original geometry anchor"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=400, height=700)
                page.insert_text((130, 140), anchor)
                page.set_cropbox(pymupdf.Rect(40, 30, 330, 620))
                page.set_rotation(90)
                pdf.save(fixture)
            document = run(fixture, root / "artifact", "all", "native", "cpu")
            self.assertEqual(document["parser"]["source_schema"], "pymupdf-text-blocks")
            self.assertEqual(document["pages"][0], {
                "page_index": 0, "width": 590.0, "height": 290.0, "rotation": 90,
            })
            paragraph, = document["paragraphs"]
            self.assertEqual(paragraph["text"], anchor)
            locator, = paragraph["sources"]
            with pymupdf.open(fixture) as pdf:
                page = pdf[0]
                x0, y0, x1, y1 = locator["bbox"]
                visible = pymupdf.Rect(x0 * 590, y0 * 290, x1 * 590, y1 * 290)
                actual = visible * page.derotation_matrix
                self.assertEqual(page.get_textbox(actual + (-0.3, -0.3, 0.3, 0.3)).strip(), anchor)

    def test_local_environment(self):
        with TemporaryDirectory() as directory:
            environment = mineru_environment(Path(directory), "cpu")
            self.assertEqual(environment["MINERU_MODEL_SOURCE"], "local")
            self.assertEqual(environment["MINERU_UPDATE_CHECK_ENABLED"], "false")
            self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("MINERU_API_URL", environment)


if __name__ == "__main__":
    unittest.main()
