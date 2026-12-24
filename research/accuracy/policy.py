"""Versioned model and budget choices shared between development and the workbench."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from research import ROOT

from .runtime import GEMMA, GPT, available

NAME = "accuracy-31a"
PROGRAM_V2 = "accuracy-31b"
PROGRAM_V3 = "accuracy-31c"
PROGRAM_V4 = "accuracy-31d"
PARAGRAPHS = "accuracy-40p"
COVERAGE = "accuracy-40r"
MATRIX = "accuracy-40a"
FOCUSED = "accuracy-40b"
TARGETED = "accuracy-40c"
RECHECK = "accuracy-40d"
SCOPED = "accuracy-40e"
PREMISE = "accuracy-40f"
QUOTED = "accuracy-40g"
PAIRED = "accuracy-40h"
BANDS = "accuracy-40i"
BYLINE = "accuracy-40j"
GRID = "accuracy-40k"
ATTRIBUTION = "accuracy-40l"
WITNESS = "accuracy-40m"
CONTRAST = "accuracy-40n"
COMBINED = "accuracy-40o"
WITH_BANDS = (BANDS, BYLINE, GRID, ATTRIBUTION, WITNESS, CONTRAST, COMBINED)
WITH_PAIRS = (PAIRED, *WITH_BANDS)
WITH_QUOTES = (QUOTED, *WITH_PAIRS)
WITH_RECHECK = (RECHECK, SCOPED, PREMISE, *WITH_QUOTES)
WITH_TARGETS = (TARGETED, *WITH_RECHECK)
WITH_PARENTS = (FOCUSED, *WITH_TARGETS)
MODERN = (PARAGRAPHS, COVERAGE, MATRIX, *WITH_PARENTS)
PREVIOUS = "accuracy-30a"
LEGACY = "accuracy-26a"
RANK_HOME = ROOT / ".local/agent26/rank/full"


@dataclass(frozen=True)
class Policy:
    revision: str = PREVIOUS
    model: str = GEMMA
    effort: str = "off"
    context: int = 16384
    plan: str = "model"
    ranker: str = "rank26"
    cross: bool = True
    semantic: bool = True
    table_layout: bool = True
    top: int = 32
    neighbors: int = 6
    budget: int = 9800
    measures: bool = True
    cell_limit: int = 96
    cell_review: bool = False
    repair: bool = True
    batch: int = 5
    nli: bool = True
    supplement: bool = False

    def payload(self):
        return asdict(self)

    def __post_init__(self):
        if self.revision not in (
            NAME,
            PROGRAM_V2,
            PROGRAM_V3,
            PROGRAM_V4,
            *MODERN,
            PREVIOUS,
            LEGACY,
        ):
            raise ValueError("Incompatible run profile")
        if not (
            self.model == GEMMA
            and self.effort in ("off", "on")
            or self.model == GPT
            and self.effort in ("low", "medium", "high")
        ):
            raise ValueError("Unknown local reader")
        if self.plan not in ("plain", "split", "model") or self.ranker not in (
            "rank26",
            "v2b",
            "dense",
            "bm25",
        ):
            raise ValueError("Invalid search policy")
        if self.context not in (16384, 24576, 32768) or not (
            0 < self.top <= 80
            and 0 <= self.neighbors <= 24
            and 1024 <= self.budget <= self.context - 4500
            and 12 <= self.cell_limit <= 180
            and 1 <= self.batch <= 8
        ):
            raise ValueError("Invalid runtime budget")


def selected(settings):
    if settings.get("profile26"):
        return Policy(**settings["profile26"])
    revision = settings.get("accuracy_profile") or PREVIOUS
    choice = settings.get("ranker", "paperrank")
    if choice == "bm25":
        return Policy(revision=revision, ranker="bm25", cross=False)
    if choice == "v2b":
        return Policy(revision=revision, ranker="v2b")
    return Policy(revision=revision)


def fitted():
    return all(
        (RANK_HOME / name).is_file()
        for name in (
            "manifest.json",
            "2601.safetensors",
            "2602.safetensors",
            "2603.safetensors",
        )
    )


def capability():
    p = Policy()
    ready = available(p.model) and fitted()
    detail = (
        f"{p.context // 1024}K 上下文 · PaperRank 2.6 · 分项取证、原表复算与逐项核验"
        if ready
        else "已关闭本地增强"
        if os.getenv("PAPERLENS_STRONG") == "off"
        else "缺少 2.6 本地阅读器或训练权重，请按安装指南准备"
    )
    return {
        "model": p.model,
        "available": ready,
        "default": ready,
        "composer": "2.6",
        "reading": p.revision,
        "info": detail,
    }


def composer():
    name = os.getenv("PAPERLENS_COMPOSER", "auto")
    if name not in ("auto", "2.4", "2.5", "2.6"):
        raise ValueError("Invalid PAPERLENS_COMPOSER")
    if name != "auto":
        return name
    return "2.6" if capability()["available"] else "2.5"
