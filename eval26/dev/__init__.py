"""Fixed public development groups. The inference side needs no annotation imports."""

from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]

# Four disjoint groups, each with a fixed, mixed source order.
GROUPS = {
    "incomplete_views": ("gu24b", "wen24c", "yu24b"),
    "confidence_under_shift": ("fuchsgruber24a", "hu24i", "joo24a"),
    "selection_and_removal": ("pawelczyk24a", "bu24a", "barbulescu24a"),
    "diffusion_inference": ("moon24a", "tang24f", "ma24r"),
}
POOLS = {
    24: (
        "gu24b",
        "wen24c",
        "yu24b",
        "hu24i",
        "joo24a",
        "pawelczyk24a",
        "barbulescu24a",
    ),
    25: ("fuchsgruber24a", "bu24a", "moon24a", "tang24f", "ma24r"),
}


def pdf_path(paper_id: str) -> Path:
    """Resolve only IDs in the two previously archived public development pools."""
    for pool, ids in POOLS.items():
        if paper_id in ids:
            return ROOT / ".local" / f"agent{pool}" / "dev" / f"{paper_id}.pdf"
    raise ValueError("Unknown public development paper")
