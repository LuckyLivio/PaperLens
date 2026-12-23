"""Additional probes selected after 26-LAY02. These are regression cases only."""

import json
import sys

import pymupdf

from .evaluate import contains_ordered, norm, unit
from .labels import CACHE, files

# Each anchor is (source x, y, literal token, row path, column path,
# explicit unit, forbidden fragments in the same axis). No learned thresholds.
PROBES = {
    ("yu24b", 5, "1"): [
        (169, 106, "3", "Webkb / IMSC-AGL", "NoHp", "", ["20%", "ACC"]),
        (198, 106, "50.18±0.05", "Webkb / IMSC-AGL", "20% / ACC", "", ["NoHp", "40%"]),
        (345, 113, "0.46±0.00", "Webkb / AWP", "40% / NMI", "", ["20%", "ACC"]),
        (198, 253, "86.20±0.00", "Webkb / Ours-1", "20% / ACC", "", ["Wikifea"]),
        (198, 271, "16.73±0.57", "Wikifea / IMSC-AGL", "20% / ACC", "", ["Webkb"]),
    ],
    ("lin24t", 18, "5"): [
        (189, 123, "2.443(4.9e-02)", "KR / Random", "HOUSING", "", ["NN"]),
        (266, 159, "388.952(1.7e+01)", "KR / Influence", "UBER", "", ["NN"]),
        (189, 207, "2.349(1.3e-02)", "KR / Deviation", "HOUSING", "", ["NN"]),
        (189, 224, "3.646(3.4e-02)", "NN / Random", "HOUSING", "", ["KR"]),
        (486, 308, "0.119(3.9e-04)", "NN / Deviation", "CIFAR-10", "", ["KR"]),
    ],
    ("gu24b", 20, "5"): [
        (233, 139, "0.632", "EAD / ✓", "NGs / ACC", "", ["HLR", "RE"]),
        (233, 159, "0.500", "RE / ✓", "NGs / ACC", "", ["EAD", "HLR"]),
        (401, 178, "0.991", "HLR / ✓", "BBCSport / ACC", "", ["EAD", "RE"]),
        (233, 198, "0.978", "RE / ✓ / HLR / ✓", "NGs / ACC", "", ["EAD"]),
        (401, 218, "0.619", "EAD / ✓ / HLR / ✓", "BBCSport / ACC", "", ["RE"]),
        (457, 237, "0.739", "EAD / ✓ / RE / ✓", "BBCSport / NMI", "", ["HLR"]),
        (513, 257, "1.000", "EAD / ✓ / RE / ✓ / HLR / ✓", "BBCSport / PUR", "", []),
    ],
    ("fuchsgruber24a", 15, "3"): [
        (180, 169, "0.001", "GCN", "Learning Rate", "", ["Steps", "APPNP"]),
        (403, 169, "0.0", "GCN", "Dropout", "", ["Probability", "APPNP"]),
        (309, 181, "0.2", "APPNP", "Teleport Probability", "", ["GCN", "Power"]),
        (403, 192, "0.5", "GPN", "Dropout", "", ["GCN", "Power"]),
        (451, 192, "16", "GPN", "Flow Dimension", "", ["GCN", "Power"]),
    ],
    ("fuchsgruber24a", 6, "1"): [
        (
            152,
            144,
            "62.51",
            "CoraML / GCN",
            "Baselines / Random",
            "",
            ["Coreset", "PPR", "A & X"],
        ),
        (
            353,
            153,
            "71.04",
            "CoraML / APPNP",
            "Non-Uncertainty / A / Coreset / PPR",
            "",
            ["Random", "Energy"],
        ),
        (
            385,
            144,
            "61.26",
            "CoraML / GCN",
            "Non-Uncertainty / X / Coreset / Inputs",
            "",
            ["PPR", "Energy"],
        ),
        (
            514,
            144,
            "64.33",
            "CoraML / GCN",
            "Uncertainty / X / Alea.",
            "",
            ["Energy", "PPR"],
        ),
        (
            152,
            208,
            "61.56",
            "Pubmed / GCN",
            "Baselines / Random",
            "",
            ["CoraML", "PPR"],
        ),
        (
            152,
            272,
            "79.06",
            "AmazonPhotos / GCN",
            "Baselines / Random",
            "",
            ["Pubmed", "CoraML"],
        ),
    ],
    ("moon24a", 7, "2"): [
        (269, 370, "2.87", "U-ViT", "CelebA / FID", "", ["Accel."]),
        (228, 420, "23.39%", "ASE", "CelebA / Accel.", "%", ["FID"]),
        (269, 420, "1.92", "ASE", "CelebA / FID", "", ["Accel."]),
    ],
    ("moon24a", 11, "5"): [
        (135, 311, "23.43%", "D2-DiT", "Acceleration", "%", ["Sampling", "[0,"]),
        (
            175,
            311,
            "28",
            "D2-DiT",
            "Sampling timestep / [0, 0.1]",
            "",
            ["Acceleration"],
        ),
        (
            210,
            321,
            "28",
            "D3-DiT",
            "Sampling timestep / [0.1, 0.2]",
            "",
            ["Acceleration"],
        ),
        (
            511,
            342,
            "8",
            "D7-DiT",
            "Sampling timestep / [0.9, 1.0]",
            "",
            ["Acceleration"],
        ),
    ],
    ("gu24b", 8, "3"): [
        (92, 302, "0.21", "HW", "BSV", "s", []),
        (177, 308, "576.86", "Scene15", "DSIMVC", "s", []),
        (250, 314, "1169.70", "ALOI-100", "HCLS CGL", "s", []),
    ],
}


def check(trial):
    pdfs = files()
    good = total = 0
    outputs = [
        json.loads(l)
        for l in (CACHE / trial / "tables.jsonl").read_bytes().splitlines()
    ]
    for (pid, n, num), probes in PROBES.items():
        with pymupdf.open(pdfs[pid]) as doc:
            page = doc[n - 1]
            w, h = page.rect.width, page.rect.height
            words = page.get_text("words")
        for x, y, value, row, column, u, bad in probes:
            total += 1
            assert any(
                a <= x <= c and b <= y <= d and norm(t) == norm(value)
                for a, b, c, d, t, *_ in words
            ), (pid, n, x, y, value)
            cells = [
                cell
                for t in outputs
                if (t["paper_id"], t["page"], t["number"]) == (pid, n, num)
                for cell in t["cells"]
                if cell["bbox"] and pymupdf.Rect(cell["bbox"]).contains((x / w, y / h))
            ]
            if len(cells) == 1:
                cell = cells[0]
                if (
                    norm(cell["value"]) == norm(value)
                    and unit(cell["unit"]) == unit(u)
                    and contains_ordered(cell["row"], row)
                    and contains_ordered(cell["column"], column)
                    and not any(
                        norm(v) in norm(cell["row"] + " / " + cell["column"])
                        for v in bad
                    )
                ):
                    good += 1
                    continue
            print(
                pid, n, x, y, value, [(c["row"], c["column"], c["unit"]) for c in cells]
            )
    print(trial, good, total)
    return good, total


if __name__ == "__main__":
    check(sys.argv[1])
