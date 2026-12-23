"""Optional, explicitly requested reread of one disputed assertion. Never invoked by an experiment or graph."""

import asyncio
import subprocess
from time import perf_counter

from fastapi import HTTPException

from . import (
    compose25,
    inquiry,
    live_sources,
    project_matrix,
    ranking,
    referee25,
    strong_read,
)
from . import strong_runtime as rt
from .jobs import event


def eligible(p, cid):
    strong = p.get("strong", {})
    if (
        p["status"] != "completed"
        or p.get("settings", {}).get("composer") not in {"2.5", "2.6"}
        or strong.get("status") != "ready"
    ):
        raise HTTPException(409, "仅已完成的 2.5 或 2.6 本地增强回答支持单句复核")
    row = next((r for r in p["insights"] if r["id"] == cid), None)
    if not row:
        raise HTTPException(404, "找不到该陈述")
    if row.get("second_opinion") or strong.get("rereads", 0) >= 3:
        raise HTTPException(409, "该句已经复核或本次运行已用完三次复核")
    if (
        row["origin"] != "model"
        or row.get("edited")
        or row.get("editor") is not False
        or row["status"] != "insufficient"
        or (row.get("nli") or 0) < 0.8
        or row.get("contradiction") is None
        or row["contradiction"] >= 0.10
        or not row.get("locator")
        or len(row["dependencies"]) != 1
        or len(row["evidence_ids"]) != 1
    ):
        raise HTTPException(409, "仅接受原始复读否决、独立核验高度支持的单来源陈述")
    source = next((e for e in p["evidence"] if e["id"] == row["evidence_ids"][0]), None)
    if (
        not source
        or row["dependencies"] != [source["paper_id"]]
        or not row["passages"]
        or not row["passages"][0]
        or row["passages"][0] not in source["text"]
        or not any(b["id"] == source["paper_id"] for b in p["papers"])
    ):
        raise HTTPException(409, "当前引文已失效，请先更新研究")
    return row, source


def reread(project, row, source):
    started = perf_counter()
    with ranking.gpu:
        rt.release()
        with rt.server() as client:
            meter = compose25.Meter(client)
            meter.name = "单句复核"
            meter.cap = rt.OUTPUT
            # One original source and question, no previous verdict, generated report or other claims.
            original = {
                k: row[k] for k in ("id", "text", "origin", "dependencies", "evidence_ids", "locator")
            }
            original.update(
                scope=next(p["title"] for p in project["papers"] if p["id"] == source["paper_id"])[:130],
                passages=[source["text"]],
                question=project["topic"],
                status="insufficient",
            )
            try:
                votes, _ = strong_read.review(
                    meter, project["topic"], [original], project["papers"], [source]
                )
            except ValueError:
                votes = {}
            if not meter.stages:
                raise ValueError("Citation too long")
            stage = meter.stages[0]
        yes = votes.get(row["id"]) is True
        result = row.copy()
        if yes:
            checked = referee25.verify([original], [source], project["papers"], votes, extract=False)
            candidate = live_sources.guard(checked, project["papers"], [source])[0]
            if (
                candidate["status"] == "supported"
                and candidate.get("editor") is True
                and candidate.get("locator")
                and all(
                    candidate[k] == row[k] for k in ("id", "text", "origin", "dependencies", "evidence_ids")
                )
                and candidate.get("passages")
                and candidate["passages"][0]
                and candidate["passages"][0] in source["text"]
                and (candidate.get("nli") or 0) >= 0.8
                and candidate.get("contradiction") is not None
                and candidate["contradiction"] < 0.10
            ):
                result = {
                    k: v
                    for k, v in row.items()
                    if k
                    not in {
                        "first_verdict",
                        "local_nli",
                        "local_contradiction",
                        "recheck",
                        "term_overlap",
                        "cell_match",
                    }
                } | candidate
        if row["id"] not in votes:
            reason = "单句复核没有返回有效投票，保留原判"
        elif not yes:
            reason = "单句复核仍未确认原文切题且完整支持该句"
        elif result["status"] == "supported":
            reason = "独立语义核验与本次单句复核通过。原批次复读曾否决，请核对原文"
        else:
            reason = "单句复读同意，独立核验或来源条件未通过"
        result.update(
            version=row["version"] + 1,
            reason=reason,
            second_opinion=dict(
                run_id=project["run_id"],
                seconds=round(perf_counter() - started, 3),
                vote=yes,
                valid=row["id"] in votes,
                previous={
                    k: row[k] for k in ("reason", "status", "version", "editor", "nli", "contradiction")
                },
                tokens=stage["input"] + stage["output"],
                stage=stage,
            ),
        )
        return result


def apply(p, checked, rebuild):
    cost = checked["second_opinion"]
    cid = checked["id"]
    strong = p["strong"]
    strong["rereads"] = strong.get("rereads", 0) + 1
    strong.setdefault("reread_log", []).append(
        dict(
            claim=cid,
            version=checked["version"],
            status=checked["status"],
            evidence_ids=checked["evidence_ids"],
            reason=checked["reason"],
            usage=cost,
        )
    )
    strong["reread_tokens"] = strong.get("reread_tokens", 0) + cost["tokens"]
    p["insights"] = [checked if r["id"] == cid else r for r in p["insights"]]
    plan = p["slot_plan"]
    if p["settings"].get("composer") != "2.6":
        p["coverage"] = inquiry.report(plan, p["insights"], p["papers"], [])
        p["gaps"] = list(dict.fromkeys(i["reason"] for i in p["insights"] if i["status"] != "supported"))
        p["matrix"]["alerts"] = project_matrix.assess(plan, p["insights"])
    rebuild(p)
    if p["coverage"]["supported"]:
        p["warnings"] = [w for w in p["warnings"] if not w.startswith("没有陈述通过核验。")]
    event(
        p,
        "verification",
        f"单句复核 {cid} · {checked['reason']} · 额外调用",
        cost["seconds"] * 1000,
        cost["tokens"],
    )


def register(router, jobs, get, save, rebuild):
    @router.post("/projects/{pid}/insights/{cid}/reread")
    async def one(pid: str, cid: str):
        initial = await asyncio.to_thread(get, pid, True)
        eligible(initial, cid)
        async with jobs().device:
            original = await asyncio.to_thread(get, pid, True)
            if initial["run_id"] != original["run_id"] or initial["updated_at"] != original["updated_at"]:
                raise HTTPException(409, "等待期间项目已变化，请刷新后再复核")
            row, source = eligible(original, cid)
            try:
                if original["settings"].get("composer") == "2.6":
                    from .accuracy import edits

                    checked = await asyncio.to_thread(edits.reread, original, row)
                else:
                    if not rt.capability()["available"]:
                        raise HTTPException(503, "本地增强不可用")
                    checked = await asyncio.to_thread(reread, original, row, source)
            except (OSError, RuntimeError, ValueError, MemoryError, subprocess.SubprocessError):
                raise HTTPException(503, "未完成单句复核，请检查本地模型与显存") from None

            def commit():
                with jobs().guard:
                    p = get(pid, True)
                    if p["updated_at"] != original["updated_at"] or p["run_id"] != original["run_id"]:
                        raise HTTPException(409, "项目已更新，未覆盖新版本")
                    eligible(p, cid)
                    apply(p, checked, rebuild)
                    return save(p)

            return await asyncio.to_thread(commit)
