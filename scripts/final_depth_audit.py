"""Reproduce the three user queries on the Phase 11 workbench and enumerate its retrieval pool."""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from zipfile import ZipFile

from paperlens.pdf_domain.assembly import assemble_document
from paperlens.pdf_domain.ranking import local_tokenizer, token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.ranking import Paragraph
from paperlens.ranking.cross_encoder import PAIR_FORMAT, PREFIX, SUFFIX, MODEL_DIR
from paperlens.ranking.hybrid import fuse_ranks
from paperlens.ranking.qasper import file_digest, load_json
from paperlens.ranking.runtime import Ranker
from scripts.depth_points_v5 import DEPTH

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final/audit"
QUERIES = {
    "combined": "What is the size of DA-2K, and what is annotated?",
    "counts": "How many images and pixel pairs are in DA-2K?",
    "annotation": "What type of depth annotations does DA-2K provide?",
}


def dump(path, obj):
    with (gzip.open(path, "wt", encoding="utf8") if path.suffix == ".gz"
          else path.open("w", encoding="utf8", newline="\n")) as dest:
        json.dump(obj, dest, ensure_ascii=False, indent=None if path.suffix == ".gz" else 2, allow_nan=False)
        dest.write("\n")


def post(query, method="paperrank-hybrid", assembly=True):
    url = f"http://127.0.0.1:8765/api/documents/{DEPTH}/search"
    payload = {"query": query, "method": method, "assembly": assembly, "limit": 30, "reconstruction": True}
    req = Request(url, json.dumps(payload).encode("utf8"), {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as result:
        return json.load(result)


def source_audit(out):
    """Check the reported bullet and answer spans against the publicly identified source PDF."""
    import pymupdf

    stored = next((ROOT / ".local/library/parsed").glob(DEPTH + "-*"))
    pdf = ROOT / ".local/library/pdf" / (DEPTH + ".pdf")
    if file_digest(pdf) != DEPTH:
        raise ValueError("Source PDF differs from the diagnostic case")
    with ZipFile(stored / "raw.zip") as z:
        middle = json.loads(z.read("middle_json.json"))
    targets = {(6,13), (7,4), (15,16), (15,17), (15,18), (16,0), (16,1), (16,7)}
    checked = []
    with pymupdf.open(pdf) as source:
        for parsed_page in middle["pages"]:
            number = parsed_page["page_idx"]
            for block in parsed_page["blocks"]:
                if (number,block["index"]) not in targets:
                    continue
                page = source[number]
                a,b,c,d = block["bbox"]
                w,h=page.rect.width,page.rect.height
                bounds = pymupdf.Rect(a*w-1,b*h-1,c*w+1,d*h+1)
                bullets = [[round(x0/w,6),round(y0/h,6),round(x1/w,6),round(y1/h,6)]
                           for x0,y0,x1,y1,word,*_ in page.get_text("words",clip=bounds) if word=="•"]
                checked.append({"block_id":f"b{number:04d}-{block['index']:04d}", "pdf_page":number+1,
                                "source_type":block["type"], "bbox":block["bbox"],
                                "mineru":block["content"], "pdf_text":page.get_text(clip=bounds),
                                "pdf_text_layer_bullet_boxes":bullets})
    dump(out / "depth_source.json", {"pdf_sha256":DEPTH,"raw_zip_sha256":file_digest(stored/"raw.zip"),
                                      "one_point_clip_margin":True,"checked":checked})


def all_unit_ce(out):
    """Score only the previously unscored units; preserve all original in-product logits."""
    from paperlens.ranking.cross_encoder import QwenReranker
    import torch

    target = out / "depth_full_ce_diagnostic.json.gz"
    if target.exists():
        raise FileExistsError(target)
    with gzip.open(out / "depth_rankings.json.gz", "rt", encoding="utf8") as f:
        ranks = json.load(f)["queries"]
    with gzip.open(out / "depth_candidates.json.gz", "rt", encoding="utf8") as f:
        texts = {r["paragraph_id"]:r["text"] for r in json.load(f)["assembled"]}
    config = load_json(ROOT/"artifacts/v4/selection.json")
    model = QwenReranker(device="cuda", max_length=config["max_length"], batch_size=config["batch_size"])
    model.load()
    scores = {}
    for name, test in ranks.items():
        rows = {r["paragraph_id"]:r for r in test["units"]}
        missing = [pid for pid,r in rows.items() if not r["production_retrieval"]]
        assert all(rows[pid]["full_pair_tokens"] <= model.max_length for pid in missing)
        t=perf_counter()
        extra = dict(zip(missing,model.score(test["query"], [texts[pid] for pid in missing],
                                             instruction=config["instruction"]),strict=True))
        elapsed_ms = (perf_counter()-t)*1000
        checked = []
        for pid,r in rows.items():
            served=r["production_retrieval"]
            checked.append({"id":pid,"score":served["reranker_score"] if served else extra[pid],
                            "product_rank":served["final_rank"] if served else None})
        checked.sort(key=lambda v:(-v["score"],v["id"]))
        scores[name]={"question":test["query"],"extra_joint_pairs":len(missing),"extra_joint_ms":elapsed_ms,
                      "ranked_all":[v | {"diagnostic_rank":i} for i,v in enumerate(checked,1)]}
    dump(target, {"scope":"Counterfactual full CE on all 153 Phase 11 assembled units. Reused product logits for the 30 actual candidates; scored the remainder. Ties by unit ID. Not a product result or independent test.",
                  "gpu":torch.cuda.get_device_name(),"peak_mib":torch.cuda.max_memory_allocated()/1048576,
                  "scorer":model.fingerprint(),"queries":scores})


def release_check(out):
    target = out / "depth_release_live.json.gz"
    if target.exists():
        raise FileExistsError(target)
    results = {}
    for name, query in QUERIES.items():
        results[name] = {}
        for key, enabled in (("assembly_off",False),("assembly_on",True)):
            response = post(query, assembly=enabled)
            if not response["serving"].get("release_selection_sha256"):
                raise ValueError("The local service does not run the final release configuration")
            repeated = post(query, assembly=enabled)
            assert repeated["cache_hit"] and repeated["results"] == response["results"]
            if enabled:
                assert response["serving"]["list_marker_source"] == "pdf_text_layer_if_verified"
            results[name][key] = response
    dump(target, results)


def main(out):
    import torch

    out.mkdir(exist_ok=True, parents=True)
    if (out / "depth_rankings.json.gz").exists():
        raise FileExistsError("Use a new output directory for a replay")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.setdefault("PAPERLENS_CACHE", "E:/PaperLensCache")
    torch.set_num_threads(2)
    source_audit(out)
    live, cache = {}, []
    for name, query in QUERIES.items():
        live[name] = post(query)
        repeat = post(query)
        assert repeat["cache_hit"] and repeat["results"] == live[name]["results"]
        assert live[name]["serving"]["assembly"] == "before_rerank"
        cache.append({"name": name, "first_hit": live[name]["cache_hit"], "repeat_hit": repeat["cache_hit"],
                      "first_ms": live[name]["timing_ms"], "repeat_ms": repeat["timing_ms"]})
    disabled = post(QUERIES["combined"], assembly=False)
    control = post(QUERIES["combined"], method="qwen-hybrid")
    for label, response in (("off", disabled), ("open_control", control)):
        cache.append({"name": label, "method": response["method"], "stage": response["serving"].get("assembly","off"),
                      "first_id": response["results"][0]["paragraph_id"], "first_hit": response["cache_hit"],
                      "configuration": response["serving"]})
    dump(out / "depth_live.json.gz", live)
    dump(out / "depth_cache.json", cache)
    stored = next((ROOT / ".local/library/parsed").glob(DEPTH+"-*"))
    doc = load_json(stored / "document.json")
    ranker = Ranker(ROOT / "artifacts/model")
    count = token_counter(ranker)
    base = reconstruct_document(doc, count_tokens=count)["paragraphs"]
    units = assemble_document(doc, base, raw_archives=[stored / "raw.zip"], count_tokens=count)
    dump(out / "depth_candidates.json.gz", {"raw": doc["paragraphs"], "reconstructed": base, "assembled": units})
    uniform = ExperimentalRanker(ROOT / "artifacts/v2/models", "challenger.json")
    tokenizer = local_tokenizer(str(MODEL_DIR))
    spec = load_json(ROOT/"artifacts/v4/selection.json")
    if any(response["serving"]["instruction"] != spec["instruction"] for response in live.values()):
        raise ValueError("The service must use the frozen Phase 11 instruction")
    prefix_suffix = sum(len(tokenizer.encode(s, add_special_tokens=False)) for s in (PREFIX, SUFFIX))
    pars = [Paragraph(p["paragraph_id"], p["text"], tuple(p["section_path"]), p["section_id"]) for p in base]
    experiment = {}
    for name, query in QUERIES.items():
        results = live[name]["results"]
        actual = {r["paragraph_id"]: r for r in results}
        assert len(actual) == 30
        bm25 = ranker.rank(query, pars, "bm25", len(pars))
        compared = uniform.compare(ranker, query, pars, len(pars))["results"]
        qwen = ranker.rank(query, pars, "qwen", len(pars))
        positions = {}
        for model, rows in (("bm25", bm25), ("qwen", qwen),
                           ("paperrank", [(r["paragraph_id"],r["score"]) for r in compared])):
            for pos, (pid, score) in enumerate(rows, 1):
                positions.setdefault(pid, {})[model] = {"rank": pos, "score": float(score)}
        fused = fuse_ranks([p for p,_ in bm25], [r["paragraph_id"] for r in compared], len(pars))
        for r in fused:
            positions[r["paragraph_id"]]["rrf"] = {"rank": r["fusion_rank"], "score": r["rrf_score"]}
        for r in compared:
            positions[r["paragraph_id"]]["residual"] = r["comparison"]["residual"]
        rows = []
        for unit in units:
            uid = unit["paragraph_id"]
            joint = PAIR_FORMAT.format(query=query, instruction=spec["instruction"], document=unit["text"])
            joint_tokens = len(tokenizer(joint, truncation=False, verbose=False)["input_ids"]) + prefix_suffix
            hit = actual.get(uid)
            if hit:
                trace = hit["retrieval"]
                first = positions[trace["anchor_id"]]
                assert first["bm25"]["rank"] == trace["bm25_rank"]
                assert first["paperrank"]["rank"] == trace["semantic_rank"]
                assert first["rrf"]["rank"] == trace["anchor_fusion_rank"]
                assert joint_tokens <= spec["max_length"] and unit["token_count"] <= 512
            rows.append({"paragraph_id": uid, "anchor_ids": unit["assembly_anchor_ids"],
                         "full_pair_tokens": joint_tokens, "passage_tokens":unit["token_count"],
                         "production_retrieval": hit["retrieval"] if hit else None})
        experiment[name] = {"query":query, "base_rankings":positions, "units":rows}
        print(name, [(r["paragraph_id"],r["score"]) for r in results[:3]], flush=True)
    dump(out/"depth_rankings.json.gz", {"document_sha256":file_digest(stored/"document.json"),
         "candidate_counts":[len(doc["paragraphs"]), len(base), len(units)], "queries":experiment})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--source-only", action="store_true")
    cli.add_argument("--full-ce", action="store_true", help="Diagnostic-only score for units outside production K")
    cli.add_argument("--release", action="store_true", help="Recheck the three queries on the final release")
    settings=cli.parse_args()
    if settings.release:
        release_check(settings.out)
    elif settings.full_ce:
        all_unit_ce(settings.out)
    elif settings.source_only:
        source_audit(settings.out)
    else:
        main(settings.out)
