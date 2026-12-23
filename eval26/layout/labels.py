"""Developer annotations, never imported by the parser.

Each panel is a manually marked lattice of value centers on rendered dev PDFs.
Titles, row / column conditions and units were assigned before running either
parser. Read values at their physical positions, independent of candidate grids.
"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf

HOME = Path(__file__).parent
CACHE = Path(".local/agent26/layout")
EMPTY = {"-", "\\", "N/A"}


@dataclass(frozen=True)
class Panel:
    paper: str
    page: int
    number: str
    rows: tuple[str, ...]
    ys: tuple[float, ...]
    columns: tuple[str, ...]
    xs: tuple[float, ...]
    units: tuple[str, ...]
    context: str = ""
    complete: bool = True
    radius: float = 8
    caption: str = ""


def panel(
    paper,
    page,
    number,
    rows,
    ys,
    columns,
    xs,
    units="",
    context="",
    complete=True,
    radius=8,
    caption="",
):
    def split(names):
        return tuple(names.split("|")) if isinstance(names, str) else tuple(names)

    columns = split(columns)
    units = [units] * len(xs) if isinstance(units, str) else units
    return Panel(
        paper,
        page,
        str(number),
        split(rows),
        tuple(ys),
        columns,
        tuple(xs),
        tuple(units),
        context,
        complete,
        radius,
        caption,
    )


def panels():
    # Details include a vector-valued feature dimension. Only the scalar columns
    # are marked here, so this table is excluded from output-precision scoring.
    yield panel(
        "yu24b",
        6,
        3,
        "Webkb|Wikifea|AWA10|SUNRGB-D|AwAfea|EMNIST",
        [552, 561, 569, 578, 586, 595],
        "Samples|Clusters|Views",
        [116, 149, 178],
        complete=False,
        caption="Dataset Details",
    )
    yield panel(
        "gu24b",
        6,
        1,
        "NGs|BBCSport|HW|Scene15|MSRCV1|ALOI-100",
        [346, 358, 370, 383, 395, 407],
        "Samples|Clusters|Views",
        [431, 476, 517],
        caption="Six Datasets",
    )
    yield panel(
        "wen24c",
        7,
        1,
        [f"{v} / {m}" for v in ("3*RGB", "3*SKETCH") for m in ("DCP", "VIGAN", "DMVG")],
        [351, 361, 371, 381, 391, 401],
        "RMSE|NMSE|PSNR",
        [430, 473, 515],
        caption="CelebA-HQ",
    )
    yield panel(
        "wen24c",
        8,
        2,
        [
            f"3*{v} / {m}"
            for v in ("CLASSIC", "INFRARED", "THERMAL")
            for m in ("DCP", "CRA", "DMVG")
        ],
        [126, 136, 146, 156, 166, 176, 186, 196, 206],
        [f"{d} / {r}" for d in ("RMSE", "NMSE", "PSNR") for r in ("0.1", "0.3", "0.5")],
        [225, 255, 284, 314, 343, 373, 405, 439, 473],
        caption="Carl",
    )
    yield panel(
        "hu24i",
        7,
        7,
        "No Calib.|TempScal-src|Ensemble|PseudoCal (ours)|Oracle",
        [574, 584, 595, 605, 619],
        "GTA5|SYNTHIA|AVG",
        [171, 214, 245],
        "%",
        caption="segmentation",
    )
    yield panel(
        "joo24a",
        8,
        4,
        "Vanilla|CPCS|TransCal|Grouping by IW|W/O CI|IW-Mid|IW-GAE",
        [122, 132, 142, 153, 163, 173, 184],
        "Ar-Pr|Pr-Cl|Rw-Cl|Rw-Pr|Avg",
        [138, 168, 200, 234, 263],
        caption="ResNet-50",
    )
    yield panel(
        "barbulescu24a",
        5,
        1,
        "GPT-NEO (125M)|GPT-NEO (1.3B)|GPT-NEO (2.7B)",
        [138, 148, 158],
        "MEMORIZATION THRESHOLD",
        [483],
        "%",
        caption="Pile",
    )
    for i, unit in enumerate(["GB", "s"]):
        yield panel(
            "pawelczyk24a",
            15,
            2,
            "1|5|10|20",
            [93, 105, 117, 129],
            "GA|ICUL",
            [[218, 253], [401, 436]][i],
            unit,
            ["GPU RAM", "update wall clock"][i],
            caption="Computational resources",
        )
    yield panel(
        "pawelczyk24a",
        15,
        3,
        "1|5|10|20",
        [235, 247, 259, 270],
        "GA|ICUL (1 Deletion)|ICUL (5 Deletions)|ICUL (10 Deletions)|ICUL (20 Deletions)",
        [154, 212, 301, 394, 490],
        "s",
        caption="Inference run times",
    )
    yield panel(
        "fuchsgruber24a",
        15,
        4,
        "CoraML|Citeseer|PubMed|AmazonComputers|AmazonPhotos",
        [365, 374, 383, 392, 401],
        "Nodes|Edges|Input Features|Classes|Edge Density|Homophily|Intra-Class Edge Density|Inter-Class Edge Density|SNR",
        [145, 185, 228, 270, 315, 363, 418, 476, 521],
        radius=10,
        caption="Dataset statistics",
    )
    yield panel(
        "ma24r",
        5,
        4,
        "EDM / HEUN|EDM(ρ: 0.78 TO 1.0) / HEUN|EDM / UNIPC|EDM(ρ: 0.82 TO 1.0) / UNIPC|EDM / UNIPC|EDM(ρ: 0.83 TO 1.0) / UNIPC",
        [135, 145, 155, 165, 175, 185],
        "STEPS|NFE|FID",
        [217, 250, 280],
        caption="ODE sampling",
    )
    for i, context in enumerate(("ImageNet / DiT", "CelebA / U-ViT")):
        rows = [
            "Baseline|D2-DiT|D3-DiT|D4-DiT|D7-DiT",
            "Baseline|D1-U-ViT|D2-U-ViT|D3-U-ViT|D6-U-ViT",
        ][i]
        prefix = ["DDPM-250", "EM-1000"][i] + " / "
        yield panel(
            "moon24a",
            6,
            1,
            rows,
            [366, 383, 395, 407, 419],
            [prefix + "FID", prefix + "Accel."],
            [[198, 253], [394, 448]][i],
            context=context,
            caption="sampling speed",
        )
        yield panel(
            "moon24a",
            12,
            7,
            rows,
            [654, 667, 677, 687, 696],
            [prefix + "FID", prefix + "Wall-clock time"],
            [[182, 242], [377, 438]][i],
            ["", "s"],
            context,
            caption="Wall-clock time",
        )
    for i, group in enumerate(
        [
            ["DiT DDIM-25", "DiT DDIM-50", "SD DDIM-25", "SD DDIM-50"],
            ["DiT DDIM-100", "DiT DDPM-100", "SD DDIM-100", "SD DDPM-100"],
        ]
    ):
        yield panel(
            "tang24f",
            8,
            1,
            "Sequential|FP|FP+|ParaTAA",
            [[95, 105, 115, 125], [150, 160, 170, 180]][i],
            [
                f"{name} / {metric}"
                for name in group
                for metric in (
                    ["Steps", "Time", "FID", "IS"]
                    if name.startswith("DiT")
                    else ["Steps", "Time", "CS"]
                )
            ],
            [121, 152, 184, 217, 249, 280, 312, 345, 377, 408, 437, 467, 498, 528],
            caption="stopping criterion",
        )
    yield panel(
        "lin24t",
        16,
        4,
        "HOUSING|UBER|DIABETES|MNIST|CIFAR-10",
        [112, 125, 137, 150, 162],
        "Running time",
        [329],
        "min",
        radius=15,
        caption="Running time",
    )
    yield panel(
        "yu24b",
        8,
        4,
        "IMSC-AGL|AWP|APMC|IMG|TMBSD|IKMKC|IMVTSC-MVI|LSIMVC|GSRIMC|TCIMC|LRGR-IMVC|BGIMVSC|NGSP-CGL|PIMVC|HCP-IMSC|HCLS-CGL|Ours",
        [
            473,
            480,
            488,
            495,
            503,
            510,
            517,
            525,
            532,
            540,
            547,
            555,
            562,
            570,
            577,
            585,
            592,
        ],
        "Webkb|Wikifea|AWA10|SUNRGB-D|AwAfea|EMNIST",
        [371, 397, 424, 457, 491, 520],
        "GB",
        caption="Memory Overhead",
    )
    yield panel(
        "moon24a",
        8,
        3,
        "Schedule-1|Schedule-2|Schedule-3|Schedule-4",
        [275, 285, 295, 305],
        "DPM-25|DPM-50",
        [176, 215],
        caption="ablated",
    )
    yield panel(
        "moon24a",
        8,
        4,
        "Baseline|Further-trained|Multi-Experts|Mixed-1|Mixed-3|Mixed-5|Mixed-7|Mixed-9",
        [303, 313, 323, 337, 347, 357, 367, 377],
        "DPM-25|DPM-50",
        [434, 473],
        caption="NTR-inspired",
    )
    for g, ys in (
        ("KR", [133, 143, 153, 163, 173, 183, 193, 203]),
        ("NN", [229, 239, 249, 259, 268, 278, 288, 298]),
    ):
        yield panel(
            "lin24t",
            7,
            1,
            [
                g + " / " + v
                for v in [
                    "Random",
                    "LOO",
                    "TracIn",
                    "Influence",
                    "DAVINZ",
                    "CG",
                    "LAVA",
                    "Deviation",
                ]
            ],
            ys,
            "HOUSING|UBER|DIABETES|MNIST|CIFAR-10",
            [195, 259, 324, 383, 442],
            caption="standard error",
        )
    yield panel(
        "barbulescu24a",
        6,
        2,
        [
            f"GPT-NEO({g}) / {v}"
            for g in ["125M", "1.3B", "2.7B"]
            for v in ["DEFAULT", "DPD", "GA", "SGA", "TA", "TAU"]
        ],
        [
            141,
            151,
            161,
            170,
            181,
            190,
            205,
            215,
            225,
            235,
            245,
            255,
            270,
            280,
            290,
            300,
            310,
            320,
        ],
        "F1|CE|ACC|EXTRACTABLE|RUNTIME|∆MEM",
        [230, 263, 298, 360, 435, 491],
        ["", "", "", "", "min", ""],
        caption="16 samples",
    )
    # First two dataset columns of the small-font, three-tier table.
    yield panel(
        "gu24b",
        7,
        2,
        "BSV|Concat|DAIMC|OPIMC|CDIMC|IMSR|DSIMVC|HCLS CGL|ours",
        [104.5, 109.6, 114.7, 119.8, 124.9, 130, 135.1, 140.3, 145.4],
        [
            f"{d} / {metric} / {rate}%"
            for d in ["NGs", "BBCSport"]
            for metric in ["ACC", "NMI", "PUR"]
            for rate in [10, 30, 50]
        ],
        [
            100,
            126,
            150,
            176,
            201,
            226,
            252,
            277,
            302,
            327,
            353,
            378,
            403,
            429,
            453,
            479,
            505,
            529,
        ],
        "%",
        complete=False,
        caption="Standard Deviation",
    )
    for i, group in enumerate([["ATDOC", "BNM", "MCC"], ["CDAN", "SAFN", "MCD"]]):
        yield panel(
            "hu24i",
            6,
            3,
            "No Calib.|TempScal-src|CPCS|TransCal|Ensemble|PseudoCal (ours)|Oracle|Accuracy (%)",
            [
                [336, 345, 353, 361, 369, 378, 389, 398],
                [432, 440, 449, 457, 465, 473, 485, 493],
            ][i],
            [
                f"{model} / {metric}"
                for model in group
                for metric in ["→A", "→D", "→W", "avg", "T→V"]
            ]
            + (["Office / AVG", "VisDA / AVG"] if i else []),
            [134, 159, 182, 206, 230, 254, 278, 302, 326, 350, 374, 398, 422, 446, 470]
            + ([495, 521] if i else []),
            "%",
            caption="Office-31",
        )


def files():
    result = {}
    for series in (24, 25):
        source = Path(f"eval{series}/dev/papers.jsonl")
        manifest = json.loads(source.with_name("manifest.json").read_bytes())
        raw = source.read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == manifest["papers_sha256"]
        for line in raw.splitlines():
            paper = json.loads(line)
            pid = paper["id"]
            path = Path(f".local/agent{series}/dev/{pid}.pdf")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == paper["sha256"]
            result[pid] = path
    assert len(result) == 14
    return result


def select(words, p, x, y):
    items = sorted(
        w
        for w in words
        if abs((w[0] + w[2]) / 2 - x) <= p.radius and abs((w[1] + w[3]) / 2 - y) <= 1.5
    )
    assert items, (p.paper, p.number, x, y)
    value = unicodedata.normalize("NFKC", "".join(w[4] for w in items))
    if value in EMPTY:
        return None
    assert re.fullmatch(
        r"\d+(?:,\d{3})*(?:\.\d+)?(?:%|mins|s|±\d+\.\d+|\(\d\.\de[+-]\d\d\))?", value
    ), (value, p.paper, p.number, x, y)
    box = [
        min(w[0] for w in items),
        min(w[1] for w in items),
        max(w[2] for w in items),
        max(w[3] for w in items),
    ]
    return value, box


def gold():
    pdfs = files()
    out = []
    for p in panels():
        with pymupdf.open(pdfs[p.paper]) as doc:
            page = doc[p.page - 1]
            words = page.get_text("words")
            assert not page.rotation
            width, height = page.rect.width, page.rect.height
        for row, y in zip(p.rows, p.ys, strict=True):
            for name, x, unit in zip(p.columns, p.xs, p.units, strict=True):
                pair = select(words, p, x, y)
                if not pair:
                    continue
                value, box = pair
                if value.endswith("%"):
                    unit = "%"
                elif value.endswith("s") and not value.endswith("mins"):
                    unit = "s"
                out.append(
                    {
                        "paper": p.paper,
                        "page": p.page,
                        "number": p.number,
                        "caption": p.caption,
                        "context": p.context,
                        "row": row,
                        "column": name,
                        "unit": unit,
                        "value": value,
                        "box": [
                            round(v / d, 6)
                            for v, d in zip(box, (width, height) * 2, strict=True)
                        ],
                        "complete": p.complete,
                    }
                )
    return out


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    data = gold()
    print(len(data), digest(data))
