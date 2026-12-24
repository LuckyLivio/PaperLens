"""Geometry, caption scope and immutable numeric citations."""

import unittest
from copy import deepcopy

from research.accuracy import sources
from research.accuracy import table_scope40 as scope


def fixture():
    """Geometry for unit tests only. No stored papers, prompts or model results."""
    cells = []
    for r, n in enumerate(("12", "24", "36")):
        row = "Group-" + n
        y = 0.32 + r * 0.1
        rb = [0.08, y, 0.21, y + 0.04]
        for c, (name, value) in enumerate(
            (("Samples", n), ("A", "12.3"), ("B", "2.5" if r else "7"))
        ):
            x = 0.26 + c * 0.2
            cb = [x, 0.22, x + 0.16, 0.26]
            cells.append(
                {
                    "r": r,
                    "c": c,
                    "value": value,
                    "number_text": value,
                    "unit": "h",
                    "unit_source": "caption",
                    "row": row,
                    "column": name,
                    "bbox": [x + 0.04, y, x + 0.13, y + 0.04],
                    "row_bbox": rb,
                    "column_bbox": cb,
                    "row_headers": [{"text": row, "bbox": rb}],
                    "column_headers": [{"text": name, "bbox": cb}],
                }
            )
    return {
        "paper_id": "fixture",
        "page": 1,
        "number": "2",
        "caption": "Table 2. Distribution in hours",
        "bbox": [0.05, 0.2, 0.95, 0.75],
        "cells": cells,
    }


class ScopeTests(unittest.TestCase):
    def test_scope_preserves_physical_identity_and_integral_times(self):
        t = fixture()
        old = deepcopy(t)
        view = next(sources.cell_views(t))
        self.assertIs(scope.normalize(t), t)
        for a, b in zip(old["cells"], t["cells"], strict=True):
            self.assertEqual(
                b, a | {"unit": "", "unit_source": "ambiguous"} if a["c"] == 0 else a
            )
        after = next(sources.cell_views(t))
        self.assertEqual(
            [c["cell_id"] for c in view["observations"]],
            [c["cell_id"] for c in after["observations"]],
        )
        once = deepcopy(t)
        self.assertEqual(scope.normalize(t), once)

    def test_same_number_on_other_pages_and_papers(self):
        t = fixture()
        other = t | {"page": 4}
        foreign = t | {"paper_id": "other"}
        prior = deepcopy(other["cells"])
        scope.normalize(t)
        self.assertEqual(other["cells"], prior)
        self.assertEqual(foreign["cells"], prior)
        self.assertNotEqual(other["cells"], t["cells"])

    def test_reject_ambiguous_geometry_and_foreign_cells(self):
        for patch in (
            {"page": 2},
            {"paper_id": "other"},
            {"r": 1},
            {"bbox": [0, 0, 1, 0]},
            {"column_bbox": [0.55, 0.21, 0.60, 0.26]},
            {"row_headers": []},
            {"column": "Something else"},
            {"number_text": "1"},
            {"bbox": [0.27, 0.65, 0.29, 0.68]},
            {"bbox": [0.27, 0.32, 0.61, 0.36]},
            {"bbox": [0.27, 0.32, 0.30, 0.51]},
        ):
            with self.subTest(patch=patch):
                t = fixture()
                t["cells"][0].update(patch)
                old = deepcopy(t)
                self.assertEqual(scope.normalize(t), old)

    def test_never_override_explicit_units_or_scope(self):
        for patch in (
            {"unit_source": "value"},
            {"unit_source": "column"},
            {"unit_source": "row"},
            {"unit_source": "panel"},
            {"value": "12 h"},
            {"value": "12 ± 2"},
        ):
            t = fixture()
            t["cells"][0].update(patch)
            old = deepcopy(t)
            self.assertEqual(scope.normalize(t), old)
        for patch in (
            {"caption": "All fields in hours"},
            {"caption": "Samples in hours"},
            {"caption": "Distribution"},
            {"panel": "Subgroup"},
        ):
            t = fixture() | patch
            old = deepcopy(t)
            self.assertEqual(scope.normalize(t), old)

    def test_integer_column_alone_never_implies_count(self):
        for test in ("insufficient IDs", "integral siblings", "no plural"):
            t = fixture()
            for c in t["cells"]:
                if test == "insufficient IDs" and not c["c"] and c["r"]:
                    c["number_text"] = c["value"] = "8"
                if test == "integral siblings" and c["c"] == 2:
                    c["number_text"] = c["value"] = "9"
                if test == "no plural" and not c["c"]:
                    c["column_headers"][0]["text"] = c["column"] = "A"
            old = deepcopy(t)
            self.assertEqual(scope.normalize(t), old)

    def test_grouped_mantissa_preserves_raw_unit_uncertainty_and_marks(self):
        c = fixture()["cells"][0]
        for raw, number, expected in (
            ("1, 234", "1,234", "1,234"),
            ("3, 012, 909.1", "3,012,909.1", "3,012,909.1"),
            ("12, 345.6 ± 7, 890.0 ms†", "12,345.6", "12,345.6 ± 7,890.0 ms†"),
            ("1, 23", "1,23", "1, 23"),
            ("1, 234", "1", "1, 234"),
            ("1, 234, 56", "1,234", "1, 234, 56"),
            ("1, 234 and 5", "1,234", "1, 234 and 5"),
        ):
            x = c | {"value": raw, "number_text": number}
            before = deepcopy(x)
            self.assertEqual(scope.display(x), expected)
            self.assertEqual(x, before)
        raw = {"value": "1, 234", "number_text": "1,234"}
        self.assertEqual(scope.display(raw), raw["value"])
        self.assertEqual(scope.display(c | raw | {"column_headers": []}), raw["value"])


def test_physical_cards_and_arithmetic_use_the_same_column():
    from research.accuracy import claims, compute, values

    table = fixture()
    table["cells"][1].update(value="1, 234", number_text="1,234")
    original = deepcopy(table)
    old = next(sources.cell_views(table))
    view = next(scope.scoped_views(table))
    assert table == original
    assert sources.physical(view) == sources.physical(old)
    assert view["cells"] == old["cells"]
    assert "12 | 1,234 h" in view["text"]
    assert "12 h | 1, 234 h" in old["text"]
    book = {
        code: values.Entry(view, view["observations"][i], 1, [])
        for code, i in (("V1", 1), ("V2", 4))
    }
    choice = {
        "values": [
            {"code": code, "metric": "duration", "setting": "A"} for code in book
        ],
        "calculations": [
            {"codes": list(book), "comparable": True, "op": "subtract", "unit": "h"}
        ],
    }
    papers = [{"id": "fixture", "title": "Example"}]
    run = compute.execute("Difference in A?", papers, book, choice, "test")
    assert not run["issues"]
    first, _, result = run["insights"]
    assert result["calculation"]["result"] == "1221.7"
    assert first["coordinate"]["raw"] == ["1, 234"]
    assert first["supporting_quote"] == result["supporting_quote"] == "1,234"
    lookup = {r["id"]: r for r in run["evidence"]}
    assert all(claims.intact(i, lookup, papers) for i in run["insights"])
    assert next(scope.scoped_views(table)) == view
