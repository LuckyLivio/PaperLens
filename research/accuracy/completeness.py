"""31E obligations and source-bound answer accounting."""

import re

from . import arithmetic, claims, requests as req


def grounded(topic, proposal):
    tasks, issues = [], []
    raw = proposal.get("tasks", []) if isinstance(proposal, dict) else []
    if not isinstance(raw, list):
        raw = []
    for t in raw[:24]:
        if not isinstance(t, dict):
            issues.append("Invalid answer obligation")
            continue
        span, kind = t.get("span", ""), t.get("kind")
        keys = ("entities", "metrics", "conditions")
        if not isinstance(span, str) or not isinstance(kind, str):
            issues.append("Invalid answer obligation")
            continue
        if (
            not span
            or span not in topic
            or kind not in ("fact", "comparison", "calculation")
            or any(
                not isinstance(t.get(k), list)
                or any(not isinstance(s, str) or not s or s not in topic for s in t[k])
                for k in keys
            )
        ):
            issues.append("Ungrounded answer obligation")
            continue
        start = topic.index(span)
        tasks.append(
            t | {"id": f"T{len(tasks) + 1}", "start": start, "end": start + len(span)}
        )
    if not tasks or len(raw) > 24:
        issues.append("Answer-obligation extraction incomplete")
    return tasks, issues


def norm(s):
    return " ".join(claims.norm(s).casefold().split())


def observation(item, lookup):
    if item.get("origin") != "extract" or not item.get("coordinate"):
        return None
    card = lookup.get(item["coordinate"].get("eid"), {})
    cells = [
        x
        for x in card.get("observations", [])
        if x.get("bbox") == item.get("source_coordinates")
    ]
    if len(cells) != 1 or not card.get("table_id"):
        return None
    cell = cells[0]

    def path(axis):
        raw = cell.get(axis, "")
        return (
            tuple(raw)
            if isinstance(raw, list)
            else tuple(s.strip() for s in raw.split(" / ") if s.strip())
        )

    row, column, stub = path("row"), path("column"), path("stub")
    if not row or not column:
        return None
    try:
        value = arithmetic.decimal(cell["number_text"])
    except (KeyError, ValueError, ArithmeticError):
        return None
    return {
        "item": item,
        "card": card,
        "row": row,
        "column": column,
        "value": value,
        "unit": cell.get("unit", ""),
        "metric": item.get("metric", ""),
        "scope": (card["paper_id"], card["table_id"], card.get("panel", ""), stub),
    }


def calculation(item, request):
    calc = item.get("calculation") or {}
    binding = calc.get("binding") or {}
    operands = binding.get("operand_roles") or []
    roles = request.get("roles") or []
    return (
        item.get("origin") == "calculation"
        and binding.get("version") == "structured-coordinates-v5"
        and binding.get("intent_id") == request["id"]
        and binding.get("contract_operation") == request["operation"]
        and len(operands) == len(roles) == len(calc.get("inputs", []))
        and bool(roles)
        and all(o.get("role") == r["role"] for o, r in zip(operands, roles))
        and [o.get("code") for o in operands] == binding.get("codes")
        and all(inp.get("source") in item["evidence_ids"] for inp in calc["inputs"])
        and (
            not request.get("metric")
            or norm(request["metric"]) in norm(binding.get("metric", ""))
        )
    )


def find_cells(cells, task, entity, metric):
    def token(needle, hay):
        return (
            re.search(r"(?<![\w-])" + re.escape(norm(needle)) + r"(?![\w-])", norm(hay))
            is not None
        )

    return [
        c
        for c in cells
        if entity
        and metric
        and any(token(entity, s) for s in c["row"] + c["column"])
        and token(metric, c["metric"])
        and all(
            token(s, " / ".join((*c["row"], *c["column"], *c["scope"][-1])))
            for s in task.get("conditions", [])
        )
    ]


def compare(topic, task, cells, papers):
    entities, metrics = task["entities"], task["metrics"]
    if len(entities) != 2 or not 1 <= len(metrics) <= 2:
        return "missing", None
    selected = [find_cells(cells, task, e, m) for m in metrics for e in entities]
    if any(len(s) != 1 for s in selected):
        return "missing", None
    selected = [s[0] for s in selected]
    pairs = list(zip(selected[::2], selected[1::2], strict=True))
    # Do not infer comparable experiments from matching labels across tables, papers or panels.
    if len({c["scope"] for c in selected}) != 1:
        return "missing", None
    directions = []
    conflict = False
    for left, right in pairs:
        axes = [(left["row"], right["row"]), (left["column"], right["column"])]
        unequal = [(a, b) for a, b in axes if a != b]
        if not unequal:
            return "missing", None
        # Only the named entity may differ. An independently observed non-entity
        # header difference is a condition conflict, not a performance ordering.
        for a, b in unequal:
            if len(a) != len(b):
                return "missing", None
            for x, y in zip(a, b, strict=True):
                if x != y and (norm(x), norm(y)) != tuple(map(norm, entities)):
                    conflict = True
        try:
            rv = arithmetic.convert(right["value"], right["unit"], left["unit"])
        except arithmetic.Unavailable:
            a, b = map(arithmetic.unit, (left["unit"], right["unit"]))
            dimensions = arithmetic._UNITS
            if (
                a not in dimensions
                or b not in dimensions
                or dimensions[a][0] == dimensions[b][0]
            ):
                return "missing", None
            conflict = True
            rv = right["value"]
        directions.append((left["value"] > rv) - (left["value"] < rv))
    if len(metrics) == 2 and any(
        a["row"] != b["row"] for a, b in zip(selected[:2], selected[2:])
    ):
        return "missing", None
    zh = req.zh(topic)
    a, b = entities
    if conflict:
        text = (
            f"{a} 与 {b} 的已引用测量条件或量纲不同，不能直接比较。"
            if zh
            else f"The cited measurements for {a} and {b} differ in conditions or units and are not directly comparable."
        )
        status = "incomparable"
    else:
        clauses = []
        for metric, direction in zip(metrics, directions, strict=True):
            relation = (
                ("低于" if direction < 0 else "高于" if direction else "等于")
                if zh
                else (
                    "is lower than"
                    if direction < 0
                    else "is higher than"
                    if direction
                    else "equals"
                )
            )
            clauses.append(
                f"{a} 的 {metric} {relation} {b}"
                if zh
                else f"{a} has a {metric} value that {relation} {b}’s"
            )
        text = ("；" if zh else "; ").join(clauses) + ("。" if zh else ".")
        if len(directions) == 2:
            description = (
                (
                    "至少一项持平"
                    if not all(directions)
                    else "两项方向相同"
                    if directions[0] == directions[1]
                    else "两项方向相反"
                )
                if zh
                else (
                    "At least one metric is tied"
                    if not all(directions)
                    else "Both metrics move in the same direction"
                    if directions[0] == directions[1]
                    else "The two metrics move in opposite directions"
                )
            )
            text += (description + "。") if zh else (" " + description + ".")
        status = "tied" if not any(directions) else "answered"
    cards = list({c["card"]["id"]: c["card"] for c in selected}.values())
    result = claims.bind(
        topic,
        papers,
        text,
        cards,
        kind="incomparable" if conflict else "inference",
        status="SUPPORTED",
        reason="Compared verified source coordinates and their conditions.",
        origin="extract",
        writer="completeness-31e",
    )
    return status, result


def witnesses_for(task, valid, evidence, witnesses):
    lookup = {e["id"]: e for e in evidence}
    return [
        i
        for i in valid
        for w in witnesses
        if w.get("task_id") == task["id"]
        and w.get("span") == task["span"]
        and w.get("claim_id") == i["id"]
        and w.get("fingerprint") == i["fingerprint"]
        and not i.get("edited")
        and w.get("evidence_id") in i["evidence_ids"]
        and w.get("quote")
        and w["quote"] in lookup.get(w["evidence_id"], {}).get("text", "")
    ]


def assess(
    topic, tasks, items, evidence, papers, *, intent=None, issues=(), semantic=None
):
    lookup = {e["id"]: e for e in evidence}
    valid = [
        i
        for i in items
        if i["status"] == "supported"
        and not i.get("edited")
        and claims.intact(i, lookup, papers)
    ]
    cells = [o for i in valid if (o := observation(i, lookup))]
    intent = intent or {}
    requests = (
        intent.get("requests", [])
        if intent.get("version") == "number-intent-v1"
        else []
    )
    records, conclusions = [], []
    tasks = list(tasks)
    linked = set()
    for task in tasks:
        if task["kind"] != "calculation":
            continue
        candidates = [
            r
            for r in requests
            if r["span"] in task["span"] or task["span"] in r["span"]
        ]
        task["requests"] = [r["id"] for r in candidates]
        linked.update(task["requests"])
    tasks += [
        {
            "id": "N" + r["id"],
            "span": r["span"],
            "kind": "calculation",
            "requests": [r["id"]],
        }
        for r in requests
        if r["id"] not in linked
    ]
    for task in tasks:
        status, supporting = "missing", []
        if task["kind"] == "calculation":
            groups = [
                [i for i in valid if calculation(i, r)]
                for r in requests
                if r["id"] in task["requests"]
            ]
            if groups and all(groups):
                status, supporting = "answered", [i for g in groups for i in g]
        elif task["kind"] == "fact":
            if task["metrics"] and task["entities"]:
                groups = [
                    find_cells(cells, task, e, m)
                    for e in task["entities"]
                    for m in task["metrics"]
                ]
                if groups and all(len(g) == 1 for g in groups):
                    status, supporting = "answered", [g[0]["item"] for g in groups]
        elif task["kind"] == "comparison":
            status, conclusion = compare(topic, task, cells, papers)
            if conclusion:
                conclusions.append(conclusion)
                supporting = [conclusion]
        if status == "missing" and task["kind"] == "fact" and semantic:
            supporting = semantic(task, valid)
            if supporting:
                status = "evidence_reviewed"
        records.append(
            task
            | {
                "status": status,
                "claim_ids": list(dict.fromkeys(i["id"] for i in supporting)),
                "evidence_ids": list(
                    dict.fromkeys(e for i in supporting for e in i["evidence_ids"])
                ),
            }
        )
    return {
        "version": "answer-obligations-v1",
        "tasks": records,
        "conclusions": conclusions,
        "issues": list(issues),
        "complete": bool(records)
        and not issues
        and all(
            r["status"] in ("answered", "tied", "incomparable", "evidence_reviewed")
            for r in records
        ),
    }
