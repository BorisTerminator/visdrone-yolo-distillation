"""Profile the 10-class YOLO11s architecture; no dataset/training/quality claims.

Example: python scripts/profile_model.py --output results
Raw forward includes box decoding, but excludes image I/O, preprocessing and NMS.
Random initialized weights deliberately make this an architecture experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import gc
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import ultralytics
from thop import profile as thop_profile
from torch.profiler import ProfilerActivity, profile, record_function
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import YAML

CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
           "tricycle", "awning-tricycle", "bus", "motor"]
MIB = 1024 ** 2


def tensor_shapes(value):
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, dict):
        return {str(k): tensor_shapes(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [tensor_shapes(v) for v in value]
    return str(type(value).__name__)


def new_model(config, fused=False, half=False, device="cpu"):
    torch.manual_seed(42)
    model = DetectionModel(copy.deepcopy(config), ch=3, nc=len(CLASSES), verbose=False).eval()
    model.requires_grad_(False)
    if fused:
        model.fuse(verbose=False)
    model.to(device)
    if half:
        model.half()
    return model


def device_snapshot():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,temperature.gpu,"
         "clocks.current.sm,clocks.current.memory,power.draw,pstate,utilization.gpu,driver_version",
         "--format=csv,noheader"], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def architecture(config, output_dir):
    model = new_model(config)
    rows, handles = [], []
    for index, block in enumerate(model.model):
        row = {"index": index, "type": block.__class__.__name__, "from": str(block.f),
               "parameters": sum(p.numel() for p in block.parameters())}
        rows.append(row)
        def hook(module, args, result, row=row):
            row["input_shapes"] = tensor_shapes(args)
            row["output_shapes"] = tensor_shapes(result)
        handles.append(block.register_forward_hook(hook))
        row["conv_macs"] = 0
        for conv in block.modules():
            if isinstance(conv, torch.nn.Conv2d):
                def conv_hook(module, args, result, row=row):
                    row["conv_macs"] += int(result.numel() * (module.in_channels // module.groups)
                                            * module.kernel_size[0] * module.kernel_size[1])
                handles.append(conv.register_forward_hook(conv_hook))
    with torch.inference_mode():
        predicted = model(torch.rand(1, 3, 640, 640))
    for handle in handles:
        handle.remove()
    assert list(predicted[0].shape) == [1, 14, 8400], tensor_shapes(predicted)
    assert model.model[-1].nc == 10
    model_copy = copy.deepcopy(model)
    with torch.inference_mode():
        macs, _ = thop_profile(model_copy, inputs=(torch.rand(1, 3, 640, 640),), verbose=False)
    params = sum(p.numel() for p in model.parameters())
    assert sum(r["parameters"] for r in rows) == params
    result = {"parameters": params, "weights_fp32_mib": params * 4 / MIB,
              "weights_fp16_mib": params * 2 / MIB,
              "thop_macs": macs, "estimated_flops_2_per_mac": 2 * macs,
              "flops_caveat": "THOP estimate, not a hardware counter; unsupported operations may be excluded",
              "strides": model.stride.tolist(), "reg_max": model.model[-1].reg_max,
              "prediction_shape_640": list(predicted[0].shape), "blocks": rows}
    (output_dir / "architecture.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


@torch.inference_mode()
def benchmark_case(config, label, size, fused, half, warmup, iterations, rounds):
    gc.collect()
    torch.cuda.empty_cache()
    before = device_snapshot()
    model = new_model(config, fused=fused, half=half, device="cuda:0")
    generator = torch.Generator(device="cpu").manual_seed(123)
    image = torch.rand((1, 3, size, size), generator=generator).to("cuda:0")
    if half:
        image = image.half()
    for _ in range(warmup):
        out = model(image)
        del out
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    steady_allocated = torch.cuda.memory_allocated()
    steady_reserved = torch.cuda.memory_reserved()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    records = []
    for repeat in range(rounds):
        for iteration in range(iterations):
            # One synchronous request at a time. The input is already on GPU.
            t0 = time.perf_counter()
            start.record()
            out = model(image)
            end.record()
            end.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000
            records.append({"case": label, "round": repeat, "iteration": iteration,
                            "gpu_event_ms": start.elapsed_time(end), "wall_ms": wall_ms})
            assert list(out[0].shape) == [1, 14, 21 * (size // 32) ** 2]
            del out
    wall = np.array([r["wall_ms"] for r in records])
    gpu = np.array([r["gpu_event_ms"] for r in records])
    result = {"case": label, "image_size": size, "precision": "FP16" if half else "FP32",
              "fused": fused, "warmup": warmup, "iterations_per_round": iterations,
              "rounds": rounds, "samples": len(records),
              "wall_p50_ms": float(np.percentile(wall, 50)),
              "wall_p95_ms": float(np.percentile(wall, 95)),
              "wall_mean_ms": float(wall.mean()), "wall_std_ms": float(wall.std()),
              "gpu_event_p50_ms": float(np.percentile(gpu, 50)),
              "gpu_event_p95_ms": float(np.percentile(gpu, 95)),
              "serial_forward_rate_per_s": float(1000 / wall.mean()),
              "steady_allocated_mib": steady_allocated / MIB,
              "steady_reserved_mib": steady_reserved / MIB,
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
              "peak_increment_over_steady_mib": (torch.cuda.max_memory_allocated() - steady_allocated) / MIB,
              "gpu_snapshot_before": before, "gpu_snapshot_after": device_snapshot()}
    assert result["wall_p95_ms"] >= result["wall_p50_ms"] > 0
    assert result["peak_reserved_mib"] >= result["peak_allocated_mib"] > 0
    del image, model
    gc.collect()
    torch.cuda.empty_cache()
    return result, records


@torch.inference_mode()
def operator_profile(config, output_dir):
    model = new_model(config, device="cuda:0")
    image = torch.rand(1, 3, 640, 640, device="cuda:0")
    for _ in range(30):
        out = model(image)
        del out
    torch.cuda.synchronize()
    active_scopes = {}
    handles = []
    for index, block in enumerate(model.model):
        def pre(module, args, index=index):
            scope = record_function(f"block_{index:02d}_{module.__class__.__name__}")
            scope.__enter__()
            active_scopes[index] = scope
        def post(module, args, output, index=index):
            active_scopes.pop(index).__exit__(None, None, None)
        handles.append(block.register_forward_pre_hook(pre))
        handles.append(block.register_forward_hook(post))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True, profile_memory=True) as prof:
        for _ in range(20):
            with record_function("yolo11s_forward"):
                out = model(image)
                del out
            prof.step()
        torch.cuda.synchronize()
    for handle in handles:
        handle.remove()
    events = []
    for event in prof.key_averages():
        events.append({"name": event.key, "count": event.count,
                       "self_cpu_us": event.self_cpu_time_total,
                       "cpu_total_us": event.cpu_time_total,
                       "self_device_us": event.self_device_time_total,
                       "device_total_us": event.device_time_total})
    (output_dir / "operator_profile.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
    (output_dir / "operator_profile.txt").write_text(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=35), encoding="utf-8")
    prof.export_chrome_trace(str(output_dir / "profile_trace.json"))
    trace = json.loads((output_dir / "profile_trace.json").read_text(encoding="utf-8"))
    categories = dict(Counter(event.get("cat", "") for event in trace["traceEvents"]))
    profiler_metadata = {
        "supported_activities": sorted(str(activity) for activity in torch.profiler.supported_activities()),
        "trace_categories": categories,
        "has_kernel_trace": bool(categories.get("kernel", 0)),
        "interpretation": "Operator table is instrumented; use clean CUDA Event benchmarks for latency. "
                          "When kernel trace is absent, CUDA columns are legacy fallback timings, not kernel durations.",
    }
    (output_dir / "profiler_metadata.json").write_text(json.dumps(profiler_metadata, indent=2), encoding="utf-8")
    del image, model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--skip-profiler", action="store_true")
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.rounds) < 1:
        parser.error("warmup, iterations, rounds must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; do not label CPU measurements as GPU results")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    yaml_file = Path(ultralytics.__file__).parent / "cfg/models/11/yolo11.yaml"
    config = YAML.load(yaml_file)
    config["scale"] = "s"
    config["nc"] = len(CLASSES)
    props = torch.cuda.get_device_properties(0)
    environment = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "os": platform.platform(), "python": platform.python_version(),
                   "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                   "numpy": np.__version__, "cuda_build": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "gpu_name": props.name,
                   "gpu_total_mib": props.total_memory / MIB,
                   "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
                   "torch_threads": torch.get_num_threads(), "batch_size": 1,
                   "seed_model": 42, "weights": "random initialization, no trained checkpoint",
                   "classes": CLASSES, "cudnn_benchmark": True, "tf32": False,
                   "config_sha256": hashlib.sha256(yaml_file.read_bytes()).hexdigest(),
                   "initial_gpu_snapshot": device_snapshot()}
    arch = architecture(config, args.output)
    all_records, summaries = [], []
    for label, size, fused, half in [
        ("fp32_640_unfused", 640, False, False),
        ("fp32_640_fused", 640, True, False),
        ("fp16_640_fused", 640, True, True),
        ("fp32_320_unfused", 320, False, False),
    ]:
        result, records = benchmark_case(config, label, size, fused, half,
                                         args.warmup, args.iterations, args.rounds)
        summaries.append(result)
        all_records.extend(records)
        print(json.dumps(result), flush=True)
    if not args.skip_profiler:
        operator_profile(config, args.output)
    report = {"environment": environment, "architecture": {k:v for k,v in arch.items() if k != "blocks"},
              "cases": summaries, "scope": "model forward only, synthetic input on GPU; no NMS, I/O or quality evaluation"}
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "latency_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_records[0]))
        writer.writeheader()
        writer.writerows(all_records)
    with (args.output / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = [k for k in summaries[0] if not k.startswith("gpu_snapshot")]
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    print("Saved benchmark, raw samples, architecture and profiler outputs to", args.output, flush=True)


if __name__ == "__main__":
    main()
