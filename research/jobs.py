"""Single local worker. A checkpoint is the authority at every node boundary."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Event, RLock
from time import perf_counter

from langgraph.checkpoint.postgres import PostgresSaver

from . import project_matrix, quality
from .engine import initial, workflow
from .observability import emit
from .review import prepare
from .store import Store, now

ACTIVE = {"queued", "running", "pausing"}


def status(p, value):
    p["status"] = value
    if p["history"] and p["history"][-1]["run_id"] == p["run_id"]:
        p["history"][-1]["status"] = value


def event(p, node, detail, ms=0, tokens=0):
    p["trace"].append(
        dict(
            node=node,
            run_id=p["run_id"],
            at=now(),
            detail=detail,
            ms=round(ms, 2),
            tokens=tokens,
            cost=0
            if not tokens or p.get("provider") in {"Qwen3-1.7B", "Qwen3-8B-NF4", "gpt-oss-20b-MXFP4", "gemma-4-12B-it-Q4_0"}
            else None,
        )
    )
    emit(p, p["trace"][-1])


class Jobs:
    def __init__(self, loop=None, device=None):
        self.loop = loop
        self.device = device
        self.store = Store()
        try:
            self.lease = self.store.acquire_worker()
            with PostgresSaver.from_conn_string(self.store.url) as saver:
                saver.setup()
        except Exception:
            if hasattr(self, "lease"):
                self.lease.close()
            self.store.pool.close()
            raise
        self.guard = RLock()
        self.closing = Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paperlens")
        for p in self.store.all():
            if p["status"] in ACTIVE:
                event(p, "recovery", "服务重启，读取最近的已提交节点")
                self.store.save(p)
                self.schedule(p)

    def close(self):
        self.closing.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.store.pool.close()
        self.lease.close()

    def schedule(self, p):
        self.executor.submit(self.work, p["id"], p["run_id"])

    def work(self, pid, rid):
        node = "checkpoint"
        cfg = {"configurable": {"thread_id": pid + ":" + rid}, "recursion_limit": 22}
        try:
            with PostgresSaver.from_conn_string(self.store.url) as saver:
                options = self.store.get(pid)["settings"]
                enhanced = options.get("generative") and options.get("quality")
                agent = project_matrix if options.get("matrix") else quality
                if options.get("strong"):
                    if options.get("composer") == "2.6":
                        from . import desk26 as agent
                    elif options.get("composer") == "2.5":
                        from . import desk25 as agent
                    else:
                        from . import live_sources as agent
                build = agent.workflow if enhanced else workflow
                app = build(saver, partial(self.store.index, pid))
                while not self.closing.is_set():
                    # A broken session releases the database lock. Do not resume its work.
                    self.lease.execute("SELECT 1")
                    snapshot = app.get_state(cfg)
                    with self.guard:
                        p = self.store.get(pid)
                        if p["run_id"] != rid or p["status"] not in ACTIVE:
                            return
                        if p["status"] == "pausing":
                            status(p, "paused")
                            event(p, "pause", "任务暂停，已保存检查点")
                            self.store.save(p)
                            return
                        if snapshot.values and not snapshot.next:
                            self.publish(p, snapshot.values)
                            return
                        node = snapshot.next[0] if snapshot.next else "planner"
                        status(p, "running")
                        p["active_node"] = node
                        self.store.save(p)
                    start = perf_counter()
                    if enhanced:
                        inputs = p
                        if options.get("reset_composer") and not snapshot.values:
                            inputs = p | dict(
                                insights=[r for r in p.get("insights", []) if r.get("edited")], matrix={}
                            )
                        payload = None if snapshot.values else agent.initial(inputs, p["settings"])
                    else:
                        payload = (
                            prepare(snapshot.values, node) if snapshot.values else initial(p, p["settings"])
                        )
                    locked = self.device is not None and node in (
                        "planner",
                        "evidence_agent",
                        "analysis_agent",
                        "writing",
                        "verification",
                    )
                    if locked:
                        asyncio.run_coroutine_threadsafe(self.device.acquire(), self.loop).result()
                    try:
                        result = app.invoke(payload, cfg, interrupt_after="*", durability="sync")
                    finally:
                        if locked:
                            self.loop.call_soon_threadsafe(self.device.release)
                    with self.guard:
                        p = self.store.get(pid)
                        if p["run_id"] != rid or p["status"] not in ACTIVE:
                            return
                        p["provider"] = result.get("provider", "")
                        if "strong" in result:
                            p["strong"] = result["strong"]
                        event(
                            p,
                            node,
                            result["detail"],
                            (perf_counter() - start) * 1000,
                            result["budget"]["tokens"] - p["budget"]["tokens"],
                        )
                        for k in ("plan", "budget", "warnings", "attempted"):
                            if k in result:
                                p[k] = result[k]
                        self.store.save(p)
        except Exception as exc:
            with self.guard:
                p = self.store.get(pid)
                if p["run_id"] != rid or p["status"] not in ACTIVE:
                    return
                hints = {
                    "planner": "检查本地规划模型或关闭模型规划后重新运行",
                    "retrieval": "检查网络或改用本地 PDF",
                    "evidence_agent": "检查 Qwen 权重与显存，或以 BM25 重新运行",
                    "checkpoint": "检查项目数据库连接",
                }
                p["error"] = f"{node} · {type(exc).__name__} · " + hints.get(node, "请检查项目资料并重试")
                status(p, "failed")
                event(p, node, p["error"])
                self.store.save(p)

    def publish(self, p, result):
        for k in ("chosen_pointers", "slot_plan", "coverage", "rounds", "matrix", "strong", "accuracy26"):
            if k not in result:
                p.pop(k, None)
        for k in (
            "papers",
            "insights",
            "gaps",
            "objectives",
            "measurements",
            "plan",
            "claims",
            "sections",
            "evidence",
            "comparison",
            "charts",
            "warnings",
            "budget",
            "saved_plan",
            "chosen_pointers",
            "slot_plan",
            "coverage",
            "rounds",
            "fingerprints",
            "synthesis",
            "matrix",
            "strong",
            "accuracy26",
            "attempted",
            "provider",
        ):
            if k in result:
                p[k] = result[k]
        p["active_node"] = ""
        status(p, "completed")
        self.store.save(p, archive=True)
