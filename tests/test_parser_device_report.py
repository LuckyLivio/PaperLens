from paperlens.parsing.device_report import parser_device_report


def test_gpu_log_records_actual_sessions_and_separate_vlm_batches(tmp_path):
    file = tmp_path / "parser.log"
    previous = "earlier run 旧\nmineru-llama-cpp: selected CPU (requested=cpu); CPU forced\n".encode()
    current = (
        "Runtime device selected: backend=onnx, mode=gpu, reason=configured_gpu\n"
        "ONNX session ready: kind=ocr_det, providers=['CPUExecutionProvider'], gpu=None, metacommands=None, init_s=0.046\n"
        "ONNX session ready: kind=layout, providers=['DmlExecutionProvider', 'CPUExecutionProvider'], "
        "gpu=GpuAdapter(index=0, name='NVIDIA GeForce RTX 5080 Laptop GPU'), metacommands=True, init_s=0.95\n"
        "Table ONNX ready: model=table.onnx, requested=cpu, providers=['CPUExecutionProvider'], init_s=0.012, pid=123\n"
        "llama.cpp device policy: gpu (onnx_configured_gpu)\n"
        "mineru-llama-cpp: selected Vulkan0 (NVIDIA GeForce RTX 5080 Laptop GPU), backend=Vulkan\n"
        "load_tensors: offloaded 25/25 layers to GPU\n"
        "mtmd_backends: using Vulkan0 backend\n"
        "srv load_model: loaded multimodal model, 'E:\\models\\mmproj-test.gguf'\n"
        "get llama-cpp-engine predictor cost: 7.61s\n"
        "Layout Predict: 100%|##| 2/2 [00:01<00:00, 2it/s]\r"
        "VLM Predict: 0%|  | 0/9 [00:00<?, ?it/s]\r"
        "VLM Predict: 100%|##| 9/9 [06:46<00:00, 45.1s/it]\r"
        "VLM Predict: 100%|##| 9/9 [06:46<00:00, 45.1s/it]\r"
        "VLM Predict: 0%|  | 0/9 [00:00<?, ?it/s]\r"
        "VLM Predict: 22%|  | 2/9 [00:12<00:45, 6.2s/it]"
    )
    file.write_bytes(previous + current.encode())
    result = parser_device_report(file, len(previous), "standard", "gpu")
    assert "DirectML" in result["device"] and "Vulkan0" in result["device"]
    run = result["runtime"]
    det, layout, table = run["onnx_sessions"]
    assert det["reason"] == "Windows OCR detection CPU path"
    assert (layout["providers"][0], layout["adapter"], layout["device"], layout["init_seconds"]) == (
        "DmlExecutionProvider", "NVIDIA GeForce RTX 5080 Laptop GPU", "gpu", .95)
    assert table["kind"] == "table/table.onnx" and table["device"] == "cpu"
    vlm = run["vlm"]
    assert (vlm["device"], vlm["backend"], vlm["offloaded_layers"], vlm["total_layers"]) == ("gpu", "Vulkan", 25, 25)
    assert (vlm["init_seconds"], vlm["projector_backend"], vlm["projector_file"]) == (7.61, "Vulkan0", "mmproj-test.gguf")
    assert [(p["completed"], p["unit"], p["elapsed_seconds"]) for p in run["progress"]] == [
        (2, "pages", 1), (9, "items", 406), (2, "items", 12)]


def test_gpu_request_and_loaded_backend_library_are_not_execution_evidence(tmp_path):
    file = tmp_path / "parser.log"
    file.write_text("Runtime device selected: backend=onnx, mode=gpu, reason=configured_gpu\n"
                    "llama.cpp device policy: gpu (onnx_configured_gpu)\n"
                    "load_backend: loaded Vulkan backend from ggml-vulkan.dll\n", encoding="utf8")
    result = parser_device_report(file, 0, "standard", "gpu")
    assert result["runtime"]["vlm"]["device"] == "unreported"
    assert result["runtime"]["vlm"]["policy"] == "gpu"
    assert result["runtime"]["onnx_sessions"] == []
    assert "GPU" not in result["device"] and "Vulkan" not in result["device"]
    assert parser_device_report(file, 0, "basic", "gpu")["runtime"]["vlm"]["device"] == "not_applicable"


def test_partial_gpu_fallback_identifies_affected_model_and_cpu_vlm(tmp_path):
    file = tmp_path / "parser.log"
    file.write_text(
        "Runtime device selected: backend=onnx, mode=gpu, reason=configured_gpu\n"
        "ONNX layout dml initialization failed; using CPU: out of memory\n"
        "ONNX session ready: kind=layout, providers=['CPUExecutionProvider'], gpu=None, metacommands=None, init_s=0.91\n"
        "llama.cpp device policy: gpu (onnx_configured_gpu)\n"
        "mineru-llama-cpp: selected CPU (requested=vulkan); no eligible GPU backend or CPU forced\n"
        "load_tensors: offloaded 0/25 layers to GPU\n",
        encoding="utf8",
    )
    report = parser_device_report(file, 0, "standard", "gpu")
    run = report["runtime"]
    assert run["onnx_sessions"][0]["reason"] == "out of memory"
    assert run["vlm"]["device"] == "cpu" and run["vlm"]["offloaded_layers"] == 0
    assert "out of memory" in report["device"] and "no eligible GPU backend" in report["device"]
    assert "0/25 layers on GPU" in report["device"]
