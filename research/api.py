"""Loopback FastAPI endpoints for persistent research projects."""

import asyncio
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .checks import adjudicate, contradictions, figures
from .documents import MAX_PAPERS, PDF_LIMIT, PDF_LOCK, ingest, pdf_path
from .engine import initial, section_id, summarize
from .jobs import ACTIVE, event, status
from .reader_bridge import imported, list_ready
from .store import now, public


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_pattern=r"^[^\x00]*$")


class Create(Body):
    topic: str = Field(min_length=1, max_length=512)
    title: str | None = Field(default=None, min_length=1, max_length=240)


class Run(Body):
    topic: str | None = Field(default=None, min_length=1, max_length=512)
    section: str | None = None
    full: bool = False
    generative: bool = False
    quality: bool = False
    matrix: bool = False
    strong: bool = False
    review: bool = False
    model: bool = False
    online: bool = False
    adaptive: bool = False
    ranker: Literal["paperrank", "v2b", "bm25"] = "paperrank"
    accuracy_profile: Literal["accuracy-26a", "accuracy-30a", "accuracy-31a", "accuracy-31b", "accuracy-31c", "accuracy-31d", "accuracy-40p", "accuracy-40r", "accuracy-40a", "accuracy-40b", "accuracy-40c", "accuracy-40d", "accuracy-40e", "accuracy-40f", "accuracy-40g", "accuracy-40h", "accuracy-40i", "accuracy-40j", "accuracy-40k", "accuracy-40l", "accuracy-40m", "accuracy-40n", "accuracy-40o"] | None = None
    sources: list[Literal["arxiv", "crossref", "pubmed"]] = Field(
        default=["arxiv", "crossref", "pubmed"], max_length=3
    )


class Edit(Body):
    text: str = Field(min_length=1, max_length=12000)


def rebuild(p):
    p["charts"] = figures(p["papers"], p["evidence"], p["claims"], p["charts"])
    if p.get("settings", {}).get("composer") == "2.6":
        from .accuracy import report

        if p.get("strong") and p.get("slot_plan", {}).get("requirements"):
            report.update(p)
        else:
            p["synthesis"] = report.render(p.get("insights", []), p["papers"], {e["id"]: e for e in p["evidence"]})
        return
    from .measures import charts

    p["charts"] = list(charts(p.get("insights", []))) + p["charts"]
    if p.get("matrix"):
        from .matrix_report import materialize

        p.update(
            materialize(
                p["slot_plan"],
                p["papers"],
                p["insights"],
                p["evidence"],
                p["matrix"],
                p["matrix"].get("alerts", []),
            )
        )
        if p.get("strong", {}).get("status") == "ready":
            from .strong_project import render

            p["synthesis"] = render(p)
            if p.get("settings", {}).get("composer") == "2.5":
                from .desk25 import coverage

                p["strong"]["coverage"] = coverage(p["strong"].get("aspects", []), p["insights"])
    else:
        p["synthesis"] = summarize(p)


def detach(p, paper):
    p["papers"] = [x for x in p["papers"] if x["id"] != paper]
    for k in ("comparison", "claims", "evidence"):
        p[k] = [x for x in p[k] if x["paper_id"] != paper]
    p["insights"] = [r for r in p.get("insights", []) if paper not in r.get("dependencies", [])]
    p["measurements"] = [r for r in p.get("measurements", []) if paper != r["paper_id"]]
    p["gaps"] = []
    p.pop("rounds", None)
    p.pop("matrix", None)
    p.pop("strong", None)
    p.pop("accuracy26", None)
    p["chosen_pointers"] = [row for row in p.get("chosen_pointers", []) if row["paper_id"] != paper]
    if p.get("slot_plan"):
        p["insights"] = [i for i in p["insights"] if i["origin"] != "gap"]
        p.pop("coverage", None)
    p["sections"] = [x for x in p["sections"] if x["id"] != section_id(paper)]
    p.get("fingerprints", {}).pop(paper, None)
    rebuild(p)


def install(app):
    router = APIRouter(prefix="/api/research")

    def jobs():
        return app.state.research

    def get(pid, editable=False):
        p = jobs().store.get(pid)
        if not p:
            raise HTTPException(404, "研究项目不存在")
        if editable and p["status"] in ACTIVE | {"paused"}:
            raise HTTPException(409, "请先结束或取消当前研究")
        return p

    def save(p):
        jobs().store.save(p)
        return public(p)

    @router.get("/strong")
    def strong():
        from .accuracy import policy
        from .strong_runtime import capability

        composer = policy.composer()
        if composer == "2.6":
            return policy.capability()
        if composer == "2.4":
            return capability() | dict(composer="2.4")
        from .desk25 import MODES, policy_name

        info = capability()
        reading = policy_name()
        if info["available"]:
            info["info"] = f"16K 上下文 · 低推理强度 · {MODES[reading]} · 逐句复读"
        return info | dict(composer="2.5", reading=reading)

    @router.get("/projects")
    def projects():
        return jobs().store.summaries()

    @router.get("/library")
    def library():
        return [
            row | dict(project_id=p["id"], project_title=p["title"])
            for p in jobs().store.all()
            for row in public(p)["papers"]
        ]

    @router.post("/projects")
    def create(body: Create):
        return save(
            dict(
                id=uuid4().hex,
                title=body.title or body.topic[:100],
                topic=body.topic,
                status="idle",
                run_id="",
                error="",
                trace=[],
                plan=[],
                papers=[],
                history=[],
                claims=[],
                sections=[],
                comparison=[],
                evidence=[],
                charts=[],
                warnings=[],
                settings=Run().model_dump(exclude={"accuracy_profile"}),
                budget=dict(calls=0, max_calls=64, tokens=0, max_tokens=2048, retries=0),
            )
        )

    @router.get("/projects/{pid}")
    def read(pid: str):
        return public(get(pid))

    @router.get("/projects/{pid}/revisions/{rid}")
    def revision(pid: str, rid: str):
        return jobs().store.revision(pid, rid) or missing()

    def missing():
        raise HTTPException(404, "资料或版本不存在")

    @router.post("/projects/{pid}/run")
    def run(pid: str, opts: Run):
        with jobs().guard:
            p = get(pid, True)
            if opts.strong and not opts.matrix:
                raise HTTPException(422, "本地增强需要证据矩阵和逐事实核验")
            if opts.matrix and not opts.quality:
                raise HTTPException(422, "证据矩阵需要启用逐事实核验")
            if opts.quality and (opts.review or not opts.generative):
                raise HTTPException(422, "逐事实核验需要综合写作，请先取消 2.1 分项综述")
            if opts.online and not opts.sources:
                raise HTTPException(422, "请至少选择一个公开文献来源")
            if opts.section and not any(s["id"] == opts.section for s in p["sections"]):
                missing()
            previous = p.get("settings", {})
            p.update(
                run_id=uuid4().hex,
                topic=opts.topic or p["topic"],
                settings=opts.model_dump(exclude={"topic", "accuracy_profile"} if opts.accuracy_profile is None else {"topic"}),
                error="",
                warnings=[],
                plan=[],
                status="queued",
                attempts=0,
                active_node="planner",
            )
            if opts.strong:
                from .accuracy import policy

                composer = policy.composer()
                if composer == "2.6":
                    if not policy.capability()["available"]:
                        raise HTTPException(503, policy.capability()["info"])
                    profile = policy.selected(p["settings"])
                    p["settings"].update(composer="2.6", reading=profile.revision, profile26=profile.payload())
                elif composer == "2.5":
                    from .desk25 import policy_name

                    p["settings"].update(composer="2.5", reading=policy_name())
            if opts.accuracy_profile and p["settings"].get("composer") != "2.6":
                raise HTTPException(422, "仅 2.6 工作台支持指定复现配置")
            if opts.ranker == "v2b" and p["settings"].get("composer") != "2.6":
                raise HTTPException(422, "单独选择 V2-B 仅用于 2.6 本地增强")
            if (
                previous.get("strong")
                and opts.strong
                and any(previous.get(k) != p["settings"].get(k) for k in ("composer", "reading"))
            ):
                # Keep manual revisions. Do not carry automatic drafts across composers.
                p["settings"]["reset_composer"] = True
                p["warnings"].append("综合策略已切换，自动陈述将按新版本重写。")
            p.pop("strong", None)
            p["budget"] = initial(p, p["settings"])["budget"]
            p["history"].append(dict(run_id=p["run_id"], at=now(), topic=p["topic"], status="queued"))
            result = save(p)
            jobs().schedule(p)
            return result

    @router.get("/reader")
    def reader():
        return list_ready(app.state.library)

    @router.post("/projects/{pid}/reader/{digest}")
    def from_reader(pid: str, digest: str):
        project = get(pid, True)
        if len(project["papers"]) >= MAX_PAPERS:
            raise HTTPException(409, "单项目最多 24 篇文献")
        try:
            row = imported(app.state.library, pid, digest)
        except (OSError, KeyError, ValueError, RuntimeError, TypeError) as exc:
            raise HTTPException(422, "单篇原件与解析结果不匹配或缺少完整页框，请重新解析") from exc
        return attach(pid, row)

    @router.post("/projects/{pid}/papers")
    @router.put("/projects/{pid}/papers/{paper}")
    def upload(pid: str, file: UploadFile, paper: str | None = None):
        project = get(pid, True)
        if not paper and len(project["papers"]) >= MAX_PAPERS:
            raise HTTPException(409, "单项目最多 24 篇文献")
        old = next((p for p in project["papers"] if p["id"] == paper), None)
        if paper and not old:
            missing()
        try:
            data = file.file.read(PDF_LIMIT + 1)
            meta = dict(id=paper, version=old["version"] + 1) if old else None
            try:
                row = ingest(pid, data, file.filename or "", meta)
            except ValueError as exc:
                if "没有可提取的文本" not in str(exc):
                    raise
                from hashlib import sha256

                row = imported(app.state.library, pid, sha256(data).hexdigest(), meta)
        except Exception:
            raise HTTPException(
                422, "需要可提取文本的未加密 PDF，最多 150 页、48 MiB。扫描件请使用单篇 MinerU。"
            )
        return attach(pid, row, paper, old)

    def attach(pid, row, paper=None, old=None):
        with jobs().guard:
            p = get(pid, True)
            if any(r.get("digest") == row["digest"] for r in p["papers"]):
                return public(p)
            if paper:
                if old != next((r for r in p["papers"] if r["id"] == paper), None):
                    raise HTTPException(409, "文献已被其他操作更新，请刷新")
                detach(p, paper)
                jobs().store.forget(pid, paper)
            if len(p["papers"]) >= MAX_PAPERS:
                raise HTTPException(409, "单项目最多 24 篇文献")
            p["papers"].append(row)
            p["warnings"] = ["资料有更新，请运行研究以核验相关章节"]
            p["status"] = "idle"
            return save(p)

    @router.get("/projects/{pid}/papers/{paper}/pdf")
    @router.get("/projects/{pid}/revisions/{rid}/papers/{paper}/pdf")
    def pdf(pid: str, paper: str, rid: str | None = None):
        version = revision(pid, rid) if rid else get(pid)
        source = next((r for r in version["papers"] if r["id"] == paper and r["has_pdf"]), None)
        if not source:
            missing()
        return FileResponse(pdf_path(pid, source["digest"]), media_type="application/pdf")

    @router.delete("/projects/{pid}/papers/{paper}")
    def delete(pid: str, paper: str):
        with jobs().guard:
            p = get(pid, True)
            if not any(x["id"] == paper for x in p["papers"]):
                missing()
            detach(p, paper)
            jobs().store.forget(pid, paper)
            p["status"] = "idle"
            p["warnings"] = ["已移出文献及其引用。再次运行可核验其他来源是否仍有冲突。"]
            return save(p)

    @router.patch("/projects/{pid}/claims/{cid}")
    def edit(pid: str, cid: str, body: Edit):
        with jobs().guard:
            p = get(pid, True)
            item = next((c for c in p["claims"] if c["id"] == cid), None)
            if not item:
                missing()
            subject = next(
                (h["topic"] for h in reversed(p["history"]) if h["status"] == "completed"), p["topic"]
            )
            verdict, reason = adjudicate(
                subject,
                body.text,
                item["evidence_ids"],
                {e["id"]: e for e in p["evidence"]},
                contradictions(p["evidence"]),
            )
            item.update(text=body.text, version=item["version"] + 1, status=verdict, reason=reason)
            for section in p["sections"]:
                if cid in section["claim_ids"]:
                    section["version"] += 1
            rebuild(p)
            event(p, "verification", f"编辑后核验 {cid} · {reason}")
            return save(p)

    @router.patch("/projects/{pid}/insights/{cid}")
    async def edit_insight(pid: str, cid: str, body: Edit):
        """Review a new human revision without changing an archived machine answer."""
        from time import perf_counter

        from .synthesis import verify

        if len(body.text) > 650:
            raise HTTPException(422, "请把修订拆为不超过 650 字符的陈述")
        old = await asyncio.to_thread(get, pid, True)
        if old["status"] != "completed":
            raise HTTPException(409, "请先完成当前运行")
        current = next((i for i in old.get("insights", []) if i["id"] == cid), None)
        if not current:
            missing()
        if current["origin"] != "model" or current["scope"] == "同表对照":
            raise HTTPException(409, "原文摘录与表格复算不可改写")
        # The allowed citations and premises come only from the stored version.
        revised = current | dict(
            edited=True,
            text=body.text,
            changed=True,
            nli=None,
            version=current["version"] + 1,
            status="insufficient",
            missing="",
        )
        revised.pop("usage", None)
        revised.pop("second_opinion", None)
        state = old | dict(insights=[revised], analysis={"synthesis_plan": {"missing": ""}})
        started = perf_counter()
        async with jobs().device:
            if old["settings"].get("composer") == "2.6":
                from .accuracy import edits

                try:
                    replacement, usage = await asyncio.to_thread(edits.review, old, revised)
                except (KeyError, TypeError, ValueError):
                    raise HTTPException(422, "修订内容、原文绑定或本次核验无效，原版本未修改") from None
                except (OSError, RuntimeError, MemoryError):
                    raise HTTPException(503, "本地核验不可用，原版本未修改") from None
                result = {"insights": [replacement], "warnings": old.get("warnings", []), "usage26": usage}
            elif current.get("atom_id"):
                if current.get("writer"):
                    if old["settings"].get("composer") == "2.5":
                        from .desk25 import validate
                    else:
                        from .live_sources import validate
                elif old.get("matrix"):
                    from .matrix_write import validate
                else:
                    from .inquiry import validate

                checked_items = await asyncio.to_thread(
                    validate, old["slot_plan"], [revised], old["evidence"], old["papers"]
                )
                result = {"insights": checked_items, "warnings": old.get("warnings", [])}
                if old.get("matrix"):
                    from .project_matrix import assess

                    result["alerts"] = await asyncio.to_thread(
                        assess,
                        old["slot_plan"],
                        [checked_items[0] if i["id"] == cid else i for i in old["insights"]],
                    )
            else:
                result = await asyncio.to_thread(verify, state)
        if not current.get("atom_id") and state.get("settings", {}).get("review"):
            from .review import attribution

            result.update(attribution(state, result))
        checked = result["insights"][0]

        def commit():
            with jobs().guard:
                p = get(pid, True)
                if old["updated_at"] != p["updated_at"]:
                    raise HTTPException(409, "项目已变更，请刷新后再编辑")
                p["insights"] = [checked if i["id"] == cid else i for i in p["insights"]]
                p["gaps"] = list(
                    dict.fromkeys(
                        i["reason"]
                        for i in p["insights"]
                        if i["status"] != "supported" and i["title"] != "独立方法背景"
                    )
                )
                if "usage26" in result:
                    p["strong"].setdefault("edits", []).append({"claim": cid, **result["usage26"]})
                    rebuild(p)
                elif current.get("atom_id"):
                    from .inquiry import explain, report

                    plan = p["slot_plan"]
                    p["coverage"] = report(plan, p["insights"], p["papers"], [])
                    p["synthesis"] = (
                        explain(plan, p["insights"], p["coverage"]) + " " + summarize(p)
                    ).strip()
                if "alerts" in result:
                    p["matrix"]["alerts"] = result["alerts"]
                    rebuild(p)
                p["warnings"] = result["warnings"]
                event(
                    p,
                    "verification",
                    f"人工修订 {cid} · {checked['reason']}",
                    (perf_counter() - started) * 1000,
                    result.get("usage26", {}).get("tokens", 0),
                )
                return save(p)

        return await asyncio.to_thread(commit)

    from .second_opinion import register

    register(router, jobs, get, save, rebuild)

    @router.get("/projects/{pid}/events")
    async def events(pid: str, request: Request):
        await asyncio.to_thread(get, pid)

        async def stream():
            seen = ""
            while not await request.is_disconnected():
                updated, state = await asyncio.to_thread(jobs().store.signal, pid)
                if seen != updated:
                    seen = updated
                    yield f"data: {seen}\n\n"
                else:
                    yield ": ping\n\n"
                await asyncio.sleep(0.55 if state in ACTIVE else 2)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @router.get("/projects/{pid}/export/{fmt}")
    def export(pid: str, fmt: Literal["md", "csv", "pdf", "docx"]):
        from .exports import render

        mime = dict(
            md="text/markdown",
            csv="text/csv",
            pdf="application/pdf",
            docx="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        project = get(pid)
        if project["status"] != "completed":
            raise HTTPException(409, "当前运行尚无已完成报告。请更新研究后再导出。")
        with PDF_LOCK:
            return Response(
                render(public(project), fmt),
                media_type=mime[fmt],
                headers={"Content-Disposition": f'attachment; filename="PaperLens.{fmt}"'},
            )

    @router.post("/projects/{pid}/{action}")
    def control(pid: str, action: Literal["pause", "resume", "retry", "cancel"]):
        with jobs().guard:
            p = get(pid)
            allowed = dict(
                pause={"queued", "running"},
                cancel=ACTIVE | {"paused", "failed"},
                retry={"failed"},
                resume={"paused"},
            )
            if p["status"] not in allowed[action]:
                raise HTTPException(409, "当前状态不允许执行此操作")
            if action == "retry":
                if p["attempts"] >= 2:
                    raise HTTPException(409, "已重试两次，请调整配置后重新运行")
                p["attempts"] += 1
            status(p, dict(pause="pausing", cancel="cancelled", resume="queued", retry="queued")[action])
            p["error"] = ""
            event(p, action, p["status"])
            result = save(p)
            if action in ("retry", "resume"):
                jobs().schedule(p)
            return result

    app.include_router(router)
