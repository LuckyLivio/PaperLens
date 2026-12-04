"""Read actual MinerU session and progress records from this invocation's log."""

from io import TextIOWrapper
from pathlib import Path, PureWindowsPath
import re


_SESSION = re.compile(r"ONNX session ready: kind=([\w-]+), providers=\[([^\]]*)\], gpu=(.*?), metacommands=.*?, init_s=([\d.]+)")
_TABLE = re.compile(r"Table ONNX ready: model=([^,]+), requested=(\w+), providers=\[([^\]]*)\], init_s=([\d.]+)")
_SELECTION = re.compile(r"Runtime device selected: backend=onnx, mode=(\w+), reason=([\w-]+)")
_FALLBACK = re.compile(r"ONNX ([\w-]+) \w+ initialization failed; using CPU: (.*)")
_POLICY = re.compile(r"llama\.cpp device policy: (\w+) \(([^)]+)\)")
_NATIVE_GPU = re.compile(r"mineru-llama-cpp: selected (\S+) \((.+?)\), backend=(\w+)")
_NATIVE_CPU = re.compile(r"mineru-llama-cpp: selected CPU \(requested=([^)]*)\); (.+)")
_LAYERS = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_PREDICT = re.compile(r"([A-Za-z][\w -]*? Predict):\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)")
_ACCELERATORS = {"DmlExecutionProvider": "DirectML", "CUDAExecutionProvider": "CUDA",
                 "WebGpuExecutionProvider": "WebGPU"}


def _session(kind, providers, adapter, seconds, reason):
    names = re.findall(r"""['"]([\w]+ExecutionProvider)['"]""", providers)
    primary = names[0] if names else None
    device = "gpu" if primary in _ACCELERATORS else "cpu" if primary == "CPUExecutionProvider" else "unreported"
    return {"kind": kind, "providers": names, "device": device, "adapter": adapter,
            "init_seconds": float(seconds), "reason": reason}


def _progress(records, match):
    stage, completed, total, elapsed = match.groups()
    seconds = 0
    for field in elapsed.split(":"):
        seconds = seconds * 60 + int(field)
    sample = {"stage": stage, "completed": int(completed), "total": int(total),
              "unit": "pages" if stage == "Layout Predict" else "items", "elapsed_seconds": seconds}
    # tqdm prints the completed line twice. Separate later VLM batches can have the same total.
    if (records and records[-1]["stage"] == stage and records[-1]["total"] == int(total)
            and records[-1]["completed"] <= int(completed)):
        records[-1] = sample
    else:
        records.append(sample)


def _vlm_line(line, vlm):
    if match := _POLICY.search(line):
        vlm["policy"], vlm["policy_reason"] = match.groups()
    elif match := _NATIVE_CPU.search(line):
        vlm.update(device="cpu", backend="CPU", reason=match[2])
    elif match := _NATIVE_GPU.search(line):
        vlm.update(device="gpu", native_device=match[1], adapter=match[2], backend=match[3])
    elif match := _LAYERS.search(line):
        layers, total = map(int, match.groups())
        vlm.update(offloaded_layers=layers, total_layers=total)
        if layers > 0:
            vlm["device"] = "gpu"
    elif match := re.search(r"mtmd_backends: using (\S+) backend", line):
        vlm["projector_backend"] = match[1]
    elif match := re.search(r"loaded multimodal model, ['\"](.+?)['\"]", line):
        vlm["projector_file"] = PureWindowsPath(match[1]).name
    elif match := re.search(r"get llama-cpp-engine predictor cost: ([\d.]+)s", line):
        vlm["init_seconds"] = float(match[1])


def _device_summary(sessions, vlm, requested):
    labels = []
    for session in sessions:
        providers = session["providers"]
        if session["device"] == "gpu":
            label = _ACCELERATORS[providers[0]]
            if session["adapter"]:
                label += f" ({session['adapter']})"
        elif session["device"] == "cpu":
            label = "CPU"
        else:
            label = "unreported"
        if label not in labels:
            labels.append(label)
    parts = ["ONNX " + (" + ".join(labels) if labels else "device unreported")]
    if requested in {"auto", "gpu"}:
        for session in sessions:
            if session["device"] == "cpu" and session["kind"] in {"layout", "ocr_rec", "mfr", "unet"}:
                note = f"{session['kind']} CPU ({session['reason'] or 'reason unreported'})"
                if note not in parts:
                    parts.append(note)
    if vlm["device"] != "not_applicable":
        native = vlm["native_device"] or vlm["backend"] or vlm["device"]
        label = "VLM " + native + (f" ({vlm['adapter']})" if vlm["adapter"] else "")
        if vlm["offloaded_layers"] is not None and vlm["offloaded_layers"] < vlm["total_layers"]:
            label += f" ({vlm['offloaded_layers']}/{vlm['total_layers']} layers on GPU)"
        parts.append(label)
        if requested in {"auto", "gpu"} and vlm["device"] == "cpu":
            parts.append(vlm["reason"] or "VLM CPU reason unreported")
    return " · ".join(parts)


def parser_device_report(log_path: Path, offset: int, tier: str, requested: str) -> dict:
    """Return a summary and the underlying observations. Offset counts bytes, not characters."""
    sessions = []
    progress = []
    selection = {"device": None, "reason": None}
    fallbacks = {}
    vlm = dict.fromkeys(("policy", "policy_reason", "backend", "native_device", "adapter", "reason",
                         "offloaded_layers", "total_layers", "projector_backend", "projector_file", "init_seconds"))
    vlm["device"] = "unreported" if tier in {"standard", "advanced"} else "not_applicable"

    with log_path.open("rb") as raw:
        raw.seek(offset)
        with TextIOWrapper(raw, encoding="utf-8", errors="replace") as log:
            for line in log:
                if match := _SELECTION.search(line):
                    selection.update(device=match[1], reason=match[2])
                elif match := _FALLBACK.search(line):
                    fallbacks[match[1]] = match[2].strip()
                elif match := _SESSION.search(line):
                    kind, providers, gpu, seconds = match.groups()
                    name = re.search(r"name='([^']+)'", gpu)
                    reason = fallbacks.pop(kind, None) or selection["reason"]
                    session = _session(kind, providers, name[1] if name else None, seconds, reason)
                    if session["device"] == "cpu" and selection["device"] == "gpu" and reason == selection["reason"]:
                        session["reason"] = "Windows OCR detection CPU path" if kind == "ocr_det" else None
                    sessions.append(session)
                elif match := _TABLE.search(line):
                    model, route, providers, seconds = match.groups()
                    sessions.append(_session("table/" + model, providers, None, seconds, "table route " + route))
                elif " Predict:" in line and (match := _PREDICT.search(line)):
                    _progress(progress, match)
                elif vlm["device"] != "not_applicable" and any(token in line for token in (
                    "llama.cpp device policy", "mineru-llama-cpp: selected", " layers to GPU",
                    "mtmd_backends:", "loaded multimodal model,", "get llama-cpp-engine predictor cost:",
                )):
                    _vlm_line(line, vlm)

    runtime = {"requested_device": requested, "onnx_selection": selection, "onnx_sessions": sessions,
               "vlm": vlm, "progress": progress}
    return {"device": _device_summary(sessions, vlm, requested), "runtime": runtime}
