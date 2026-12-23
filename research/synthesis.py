"""Build bounded, versioned claim sets from distinct evidence scopes."""

from collections import defaultdict
import re
from . import intent, measures, semantics
from .documents import key
from .checks import words
from .writer import write


def sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if 30 <= len(x.strip()) <= 580]


def extract(topic, e, method=False):
    if e["kind"] == "table":
        return ""
    candidates = [
        t
        for t in sentences(e["text"])
        if len(re.findall(r"\b\d+\.\d+", t)) <= 6
        and not re.match(r"^(?:Figure|Table) [0-9]+[:.]", t)
        and len(words(t)) > 3
    ]
    if not candidates:
        return ""

    def merit(t):
        measure = bool(intent.NUMBER.search(topic)) or ("%" in topic)
        return (
            intent.similarity(topic, t)
            + 3 * bool(semantics.numbers(t) and measure)
            + 3 * bool(method and re.search("propos|introduc|approach|framework|train", t, re.I))
            + 1.5 * bool(re.search(r"\b(?:our|we)\b", t, re.I))
            - 4 * bool(re.search(r"\b(?:Proceedings of|arXiv|et al\.,|References)\b", t))
            - 1.5 * bool(re.match(r"^(It|They|This|These|However)\b", t))
        )

    top = max(candidates, key=merit)
    if intent.METHOD.search(topic) and e.get("page") == 1:
        start = candidates.index(top)
        context = " ".join(candidates[start : start + 2])
        if len(context) <= 550 and context in e["text"]:
            return context
    return top


def has_locator(e):
    if not e:
        return False
    if e["kind"] == "abstract":
        return bool(e.get("text"))
    return bool(e.get("page") and (len(e.get("bbox", [])) == 4 or e.get("publisher_excerpt")))


def requirement(topic, rows, comparisons=()):
    corpus = " ".join(e["text"] for e in rows)
    conditions = intent.objective(topic)
    if not rows:
        return "当前检索范围没有可用原文。"
    if conditions["devices"]:
        missing = semantics.devices(topic) - semantics.devices(corpus)
        if missing or (
            intent.SPEED.search(topic)
            and not any(c["axis"] == "speed" for c in comparisons)
            and len(conditions["entities"]) >= 2
        ):
            return (
                "缺少 "
                + "、".join(conditions["devices"])
                + " 上相同条件的实测值，其他设备或单个组件的耗时不能替代。"
            )
    requests = set(
        re.findall(
            r"\b(?:\d+(?:\.\d+)?\s+[\w-]+|watt[- ]hours?|kilowatt[- ]hours?|joules?|watts?|kwh|hours?|milliseconds?|gigabytes?|dollars?)\b",
            topic,
            re.I,
        )
    )
    compact = semantics.canonical(corpus)
    unmet = [
        t
        for t in sorted(requests)
        if not re.match(r"^(\d+\s+)(?:and|on|or|for|at|to|using)$", t, re.I)
        and semantics.canonical(t) not in compact
        and not re.match(r"^\d+\s+", t)
        or (
            re.match(
                r"^\d+\s+(?:clients?|nodes?|devices?|GPUs?|seeds?|cores?|workers?|participants?|servers?)$",
                t,
                re.I,
            )
            and not re.search(r"(?<!\w)" + re.escape(t.lower()) + r"(?!\w)", compact)
        )
    ]
    if unmet:
        return "未找到满足条件的直接测量值 · " + " / ".join(unmet)
    metrics = set(semantics.METRICS.findall(semantics.canonical(topic)))
    if metrics and not metrics.issubset(semantics.METRICS.findall(compact)) and not comparisons:
        return "缺少所问指标 · " + ", ".join(sorted(metrics))
    return ""


def cluster(topic, papers, rows, retry=False, single=False):
    """Select facts with per-document quotas and a penalty for repetitive wording."""
    candidates = defaultdict(list)
    for i, e in enumerate(rows):
        t = extract(topic, e)
        if t and not re.search("arXiv preprint|Proceedings of", t):
            score = intent.similarity(topic, t) + 4 * e.get("cosine", 0) + 1 / (i + 1)
            if e.get("page") == 1 and intent.METHOD.search(topic) and re.search(r"\b(?:our|we)\b", t, re.I):
                score += 12
            if e["kind"] == "abstract":
                score += 0.65
            if re.search(r"\b(?:how|what|which)\b", topic, re.I) and re.search(
                r"\b(?:uses?|via|propos\w+|by|perform\w*|based|method|achieve\w*|reduc\w*)\b", t, re.I
            ):
                score += 1.8
            if re.search(
                r"figures?|quantit|amount|percent|increase|reduction|ratio|gain|多少|降低", topic, re.I
            ) and re.search(r"\d[%\.]", t):
                score += 3.2
            if intent.NUMBER.search(topic) and semantics.numbers(t):
                score += 3
            if intent.METHOD.search(topic) and intent.METHOD.search(t):
                score += 1
            if intent.ALWAYS.search(topic) and (semantics.NEG.search(t) or semantics.HEDGE.search(t)):
                score += 2
            candidates[e["paper_id"]].append((score, e, t))
    groups = []
    for p in papers:
        pool = candidates[p["id"]]
        if not pool:
            continue
        pool.sort(key=lambda r: -r[0])
        title = p["title"]
        weight = pool[0][0] + intent.similarity(topic, title) * 0.65
        used = set()
        chosen = []
        for score, e, t in pool:
            tokens = words(t)
            if len(tokens & used) > max(2, len(tokens) * 0.8):
                continue
            if len(chosen) >= (1 if single else 3 if retry else 2):
                break
            if len(chosen) > 0 and score < 1.5:
                continue
            if (
                chosen
                and intent.METHOD.search(topic)
                and chosen[0].get("intro")
                and score < pool[0][0] * 0.70
            ):
                continue
            chosen.append(
                dict(id=e["id"], text=t, paper=p["id"], title=title[:120], intro=e.get("page") == 1)
            )
            used.update(tokens)
        if chosen:
            groups.append((weight, chosen))
    groups.sort(key=lambda item: -item[0])
    size = 3 if re.search(r"three|survey|outline|synthes|,.*(?:and|,)|三|综述", topic, re.I) else 2
    return [item for score, item in groups[:size] if score >= 1.3 or len(groups) <= 2]


def source_material(selected):
    return "\n".join(
        f"Paper {chr(65 + i)} ({g[0]['title']}) " + " ".join(x["text"] for x in g)
        for i, g in enumerate(selected)
    )


def unit(slot, title, selected, question, scope):
    return dict(
        slot=slot,
        title=title,
        scope=scope,
        origin="model",
        evidence_ids=[x["id"] for g in selected for x in g],
        passages=[x["text"] for g in selected for x in g],
        request="Question: " + question + "\nQuoted evidence:\n" + source_material(selected),
    )


def analyze(s):
    topic = s["topic"]
    calc, values = measures.statements(topic, s["evidence"])
    gap = requirement(topic, s["evidence"], values)
    groups = cluster(topic, s["papers"], s["evidence"], s["budget"]["retries"] > 0, s["method"] == "single")
    tasks = []
    if not gap and (groups or calc):
        scope = " / ".join(g[0]["title"][:50] for g in groups)
        query = topic
        if re.search(r"[\u3400-\u9fff]", topic) and s["settings"].get("model") and s.get("queries"):
            query = "Compare these research aspects: " + " / ".join(s["queries"])
        if calc:
            # A verbal comparison must be grounded in the same aligned observations.
            text = " ".join(
                f"Under {v['scope']}, {v['names'][0]} scores {v['raw'][0]} and {v['names'][1]} scores {v['raw'][1]}."
                for v in [c["coordinate"] for c in calc]
            )
            observations = []
            for item in calc:
                v = item["coordinate"]
                action = "is faster" if v["axis"] == "speed" else "has the higher score"
                result = (v["names"][v["winner"]] + " " + action) if v["winner"] >= 0 else "the methods tie"
                observations.append(f"On {v['scope']}, {result}.")
            text += " " + " ".join(observations)
            ids = list(dict.fromkeys(i for c in calc for i in c["evidence_ids"]))
            tasks.append(
                dict(
                    slot="joint",
                    title="跨条件综合",
                    scope="同表对照",
                    origin="model",
                    evidence_ids=ids,
                    passages=[text],
                    request="Explain the contrast in the supplied measurements. "
                    "In one English sentence summarize which method leads under which conditions. Use the supplied ranking statements and omit numerical scores. Do not generalize."
                    + "\nVerified observations: "
                    + text,
                )
            )
        else:
            tasks.append(unit("joint", "跨文献综合" if len(groups) > 1 else "来源结论", groups, query, scope))
    elif not gap and not calc:
        gap = "未找到相关的完整语句。"
    if gap:
        tasks.append(
            dict(slot="joint", origin="gap", title="待补证", scope="当前资料", text=gap, evidence_ids=[])
        )
    tasks.extend(calc)
    if s["method"] != "single" and not gap and not calc:
        for g in groups:
            selected = [
                x
                for x in g
                if intent.similarity(topic, x["text"]) >= 1 or intent.similarity(topic, x["title"]) >= 2
            ]
            if selected:
                # Retain the evidence for a finding even if an unsupported joint draft is rejected.
                for idx, t in enumerate(selected[:2]):
                    if idx and (len(t["text"]) > 430 or intent.similarity(topic, t["text"]) < 1.5):
                        continue
                    tasks.append(
                        dict(
                            slot="finding-" + t["paper"] + "-" + str(idx),
                            title="来源依据",
                            origin="extract",
                            scope=t["title"][:100],
                            evidence_ids=[t["id"]],
                            text=t["text"],
                        )
                    )
    # A standalone method statement is a separate dependency from any hardware comparison.
    if s["method"] != "single" and (gap or calc) and s["settings"].get("background", True):
        first = next((p for p in s["papers"] if p.get("blocks")), None)
        if first:
            method = next(
                (
                    b
                    for b in first["blocks"]
                    if b.get("kind") == "text"
                    and b.get("page") == 1
                    and re.search(r"\b(?:we|our)\b", b["text"], re.I)
                    and extract(first["title"], b, True)
                ),
                None,
            )
            if method:
                t = extract(first["title"], method, True)
                tasks.append(
                    unit(
                        "background-" + first["id"],
                        "独立方法背景",
                        [[dict(id=method["id"], text=t, paper=first["id"], title=first["title"][:100])]],
                        "State the method contribution only. Keep the author's qualification.",
                        first["title"][:100],
                    )
                )
    return dict(tasks=tasks, measurements=values, missing=gap)


def compose(s):
    plan = s["analysis"]["synthesis_plan"]
    lookup = {e["id"]: e for e in s["evidence"]}
    previous = {r["id"]: r for r in s.get("insights", [])}
    outputs = []
    todo = []
    budget = dict(s["budget"])
    warnings = list(s["warnings"])
    for task in plan["tasks"]:
        cid = key("insight", task["slot"])
        old = previous.get(cid, {})
        ids = task["evidence_ids"]
        deps = list(dict.fromkeys(lookup[i]["paper_id"] for i in ids if i in lookup))
        rev = [(i, lookup[i].get("version"), lookup[i].get("text")) for i in ids if i in lookup]
        fingerprint = key("synthesis-2.1", s["method"], task, rev)
        if (
            old.get("fingerprint") == fingerprint
            and not s["settings"].get("full")
            and all(i in lookup for i in ids)
        ):
            outputs.append(old | dict(changed=False))
            continue
        row = dict(
            id=cid,
            title=task["title"],
            scope=task["scope"],
            version=old.get("version", 0) + 1,
            changed=True,
            origin=task["origin"],
            dependencies=deps,
            evidence_ids=ids,
            text=task.get("text", ""),
            nli=None,
            locator=False,
            status="insufficient",
            reason="尚无证据",
            fingerprint=fingerprint,
            missing="",
            passages=task.get("passages", []),
        )
        if "coordinate" in task:
            row["coordinate"] = task["coordinate"]
        if task["origin"] == "model":
            todo.append((row, task["request"]))
        outputs.append(row)
    used = 0
    if todo:
        try:
            answers = write([p for r, p in todo], budget["max_tokens"] - budget["tokens"])
            used = sum(a["input"] + a["output"] for a in answers)
            budget["tokens"] += used
            budget["completion_tokens"] = budget.get("completion_tokens", 0) + sum(
                a["output"] for a in answers
            )
            budget["calls"] += 1
            for (row, _), ans in zip(todo, answers):
                row["text"] = ans["text"]
                row["usage"] = dict(input=ans["input"], output=ans["output"])
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            warnings.append("本地综合生成不可用，已回退到逐篇原文 · " + type(exc).__name__)
        for row, _ in todo:
            if not row["text"]:
                row.update(origin="gap", text="当前材料未支持生成可核验的回答。")
    return dict(
        insights=outputs,
        budget=budget,
        warnings=warnings,
        provider="Qwen3-1.7B" if used else s.get("provider", "deterministic"),
        detail=f"模型写作 {len(todo)} 条 · 复用 {sum(not x['changed'] for x in outputs)} 条 · {used} tokens",
    )


def verify(s, skip=False):
    lookup = {e["id"]: e for e in s["evidence"]}
    rows = [r.copy() for r in s["insights"]]
    needed = []
    for r in rows:
        if not r["changed"] and r["status"] == "supported":
            continue
        ids = r["evidence_ids"]
        located = bool(ids) and all(has_locator(lookup.get(i)) for i in ids)
        r["locator"] = located
        if r["origin"] == "gap":
            r.update(status="insufficient", reason=r["text"], missing=r["text"])
        elif not located:
            r.update(status="insufficient", reason="缺少来源定位")
        elif r["origin"] == "extract":
            text = r["text"]
            if text in lookup[ids[0]]["text"] and intent.similarity(s["topic"], text) > 0:
                r.update(
                    status="supported", reason="原文摘录，仅确认来源与主题词，需结合综合结论判断适用范围"
                )
            else:
                r.update(status="insufficient", reason="摘录未通过原文或主题匹配")
        elif r["origin"] == "calculation":
            v = r["coordinate"]
            matched = any(x == v for x in measures.columns(s["topic"], lookup[v["eid"]]))
            r.update(
                status="supported" if matched else "insufficient",
                reason="按相同列名、行名、单位和原始单元格复算" if matched else "表格坐标变化",
            )
        elif skip:
            r.update(status="supported", reason="实验条件只检查引用定位，未进行语义验证")
        else:
            # English NLI gets raw English evidence, including headers for numeric summaries.
            premise = " ".join(r["passages"])
            if r["scope"] == "同表对照":
                premise = r["passages"][0]
            elif not all(
                t in " ".join(lookup[eid]["text"].split()) or t in lookup[eid]["text"]
                for t, eid in zip(r["passages"], ids)
            ):
                r.update(status="insufficient", reason="引用与原文片段不匹配", locator=False)
                continue
            needed.append((r, premise))
    warnings = list(s["warnings"])
    try:
        scores = semantics.predict([(p, r["text"]) for r, p in needed])
    except (RuntimeError, OSError, ValueError, ImportError) as exc:
        scores = [None] * len(needed)
        warnings.append("语义核验不可用，保留未核实状态 · " + type(exc).__name__)
    for (r, p), score in zip(needed, scores):
        if score is None:
            r.update(status="insufficient", reason="缺少独立语义核验")
            continue
        status, reason = semantics.verdict(p, r["text"], score)
        unsupported = scope_error(r, lookup)
        if unsupported:
            status, reason = "insufficient", unsupported
        r.update(nli=round(score[1], 5), status=status, reason=reason)
    gaps = list(
        dict.fromkeys(
            r["reason"] for r in rows if r["status"] != "supported" and r["title"] != "独立方法背景"
        )
    )
    if any(r.get("coordinate") for r in rows) and not s["analysis"]["synthesis_plan"]["missing"]:
        gaps = [g for g in gaps if any(r["origin"] == "calculation" and r["reason"] == g for r in rows)]
        # Publish only verified numeric comparisons when joint prose cannot be supported.
        for r in rows:
            if r["scope"] == "同表对照" and r["status"] != "supported":
                r["draft"] = r["text"]
                r.update(text="跨条件改写未通过核验，请以下方同列复算结果为准。", status="insufficient")
    feedback = sorted({i for r in rows if r["status"] != "supported" for i in r["dependencies"]})
    if gaps and not feedback and not s.get("settings", {}).get("online"):
        feedback = [p["id"] for p in s["papers"]]
    return dict(
        insights=rows,
        gaps=gaps,
        feedback=feedback if gaps else [],
        warnings=warnings,
        detail=f"已定位 {sum(r['locator'] for r in rows)} 条 · 语义核验 {len(needed)} 条 · 缺口 {len(gaps)} 项",
    )


def scope_error(row, lookup):
    """Reject a joint statement attaching a quantity or condition to the wrong named study."""
    text = row["text"]
    if re.search(r"[\u3400-\u9fff]", text):
        return "中文生成内容尚无对应的英文语义核验，需人工确认"
    if row["scope"] == "同表对照":
        # A language model may copy the right digits into the wrong row.
        premise = row["passages"][0]
        for source in re.findall(r"(?:Under |, | and )([A-Za-z][\w-]*) scores ([0-9.]+)", premise):
            name, value = source[0], source[1].rstrip(".")
            for found in re.finditer(r"\b" + re.escape(value) + r"(?!\d)", text):
                before = text[: found.start()]
                names = re.findall(r"(?:, | and )([A-Za-z][\w-]*) scores ", premise)
                positions = [(before.lower().rfind(n.lower()), n) for n in names]
                if positions and max(positions)[0] >= 0 and max(positions)[1] != name:
                    return "表格数值与生成句中的主体不能逐一对应"
        return ""
    by_paper = defaultdict(list)
    for i, t in zip(row["evidence_ids"], row["passages"]):
        by_paper[lookup[i]["paper_id"]].append(t)
    sources = [" ".join(parts) for parts in by_paper.values()]
    for clause in re.split(r"(?i)\b(?:while|whereas|but|and|however)\b|[.;]\s+", text):
        anchors = [a for a in intent.names(clause) if len(a) > 2]
        condition = set(re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z]+\b", clause))
        values = set(semantics.numbers(clause))
        if len(anchors) >= 2 or (anchors and values) or (condition and values):
            if not any(
                all(a.lower() in t.lower() for a in anchors) and values <= set(semantics.numbers(t))
                for t in sources
            ):
                return "逐篇检查无法确认方法与数据集或数值的归属"
    return ""
