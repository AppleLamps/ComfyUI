import json
import os
import statistics
import time
from collections import defaultdict

try:
    import torch
except Exception:
    torch = None

from comfy.cli_args import args


SAMPLES = []
REUSE_COUNTS = defaultdict(int)
PROMPT_ID = None


def enabled():
    return getattr(args, "dynamic_vbar_residency_mode", "off") == "profile"


def start_prompt(prompt_id=None):
    global PROMPT_ID
    PROMPT_ID = prompt_id
    REUSE_COUNTS.clear()


def finish_prompt():
    if not enabled():
        return
    _write_plan()


def _module_name(module):
    return getattr(module, "seed_key", None) or getattr(module, "_vbar_residency_name", None) or module.__class__.__name__


def _tensor_shape(value):
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    return [int(x) for x in shape]


def _shape_bucket(module):
    shapes = []
    for key in ("weight", "bias"):
        value = getattr(module, key, None)
        shape = _tensor_shape(value)
        if shape is not None:
            shapes.append(shape)
    return shapes


def _dtype_name(value):
    dtype = getattr(value, "dtype", None)
    return str(dtype) if dtype is not None else None


def _module_bytes(module):
    total = 0
    for key in ("weight", "bias"):
        value = getattr(module, key, None)
        if value is None:
            continue
        try:
            total += int(value.numel()) * int(value.element_size())
        except Exception:
            pass
    return total


def _device_name(device):
    if torch is not None:
        try:
            if device is not None and getattr(device, "type", None) == "cuda":
                return torch.cuda.get_device_name(device)
        except Exception:
            pass
    return str(device)


def _torch_version():
    return getattr(torch, "__version__", None) if torch is not None else None


def _sample_key(sample):
    return "|".join([
        str(sample.get("gpu_name")),
        str(sample.get("torch_version")),
        str(sample.get("model_hint")),
        str(sample.get("module_name")),
        json.dumps(sample.get("shape_bucket"), sort_keys=True),
        str(sample.get("dtype")),
        str(sample.get("batch_size")),
        str(sample.get("sampler")),
    ])


def _profile_path():
    return getattr(args, "dynamic_vbar_residency_profile", None)


def _plan_path():
    return getattr(args, "dynamic_vbar_residency_plan", None)


def _budget_bytes():
    budget_mb = getattr(args, "dynamic_vbar_residency_budget_mb", None)
    if budget_mb is not None:
        return int(budget_mb * 1024 * 1024)
    try:
        import comfy.model_management
        return int(comfy.model_management.minimum_inference_memory())
    except Exception:
        return 0


def _append_jsonl(path, data):
    if not path:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, sort_keys=True) + "\n")


def record_cast(modules, device, elapsed_ms, offload_stream=None):
    if not enabled():
        return
    count = max(1, len(modules))
    transfer_ms = elapsed_ms / count
    for module in modules:
        prefetch = getattr(module, "_prefetch", {}) or {}
        module_id = id(module)
        REUSE_COUNTS[module_id] += 1
        sample = {
            "timestamp": time.time(),
            "prompt_id": PROMPT_ID,
            "event": "cast",
            "module_id": module_id,
            "module_name": _module_name(module),
            "module_class": module.__class__.__name__,
            "model_hint": getattr(module, "seed_key", None),
            "estimated_vram_bytes": _module_bytes(module),
            "resident": bool(prefetch.get("resident", False)),
            "transfer_ms": transfer_ms,
            "sync_wait_ms": None,
            "resolve_ms": None,
            "dtype": _dtype_name(getattr(module, "weight", None)),
            "device": str(device),
            "gpu_name": _device_name(device),
            "torch_version": _torch_version(),
            "shape_bucket": _shape_bucket(module),
            "batch_size": None,
            "sampler": None,
            "reuse_count": REUSE_COUNTS[module_id],
            "offload_stream": offload_stream is not None,
        }
        SAMPLES.append(sample)
        _append_jsonl(_profile_path(), sample)


def record_sync_wait(module, device, elapsed_ms):
    if not enabled() or module is None:
        return
    module_id = id(module)
    REUSE_COUNTS[module_id] += 0
    sample = {
        "timestamp": time.time(),
        "prompt_id": PROMPT_ID,
        "event": "sync_wait",
        "module_id": module_id,
        "module_name": _module_name(module),
        "module_class": module.__class__.__name__,
        "model_hint": getattr(module, "seed_key", None),
        "estimated_vram_bytes": _module_bytes(module),
        "resident": None,
        "transfer_ms": None,
        "sync_wait_ms": elapsed_ms,
        "resolve_ms": None,
        "dtype": _dtype_name(getattr(module, "weight", None)),
        "device": str(device),
        "gpu_name": _device_name(device),
        "torch_version": _torch_version(),
        "shape_bucket": _shape_bucket(module),
        "batch_size": None,
        "sampler": None,
        "reuse_count": REUSE_COUNTS[module_id],
        "offload_stream": True,
    }
    SAMPLES.append(sample)
    _append_jsonl(_profile_path(), sample)


def record_sync_wait_modules(modules, device, elapsed_ms):
    if not enabled():
        return
    count = max(1, len(modules))
    for module in modules:
        record_sync_wait(module, device, elapsed_ms / count)


def record_resolve(module, device, elapsed_ms, resident=None):
    if not enabled():
        return
    module_id = id(module)
    sample = {
        "timestamp": time.time(),
        "prompt_id": PROMPT_ID,
        "event": "resolve",
        "module_id": module_id,
        "module_name": _module_name(module),
        "module_class": module.__class__.__name__,
        "model_hint": getattr(module, "seed_key", None),
        "estimated_vram_bytes": _module_bytes(module),
        "resident": resident if resident is not None else bool((getattr(module, "_prefetch", {}) or {}).get("resident", False)),
        "transfer_ms": None,
        "sync_wait_ms": None,
        "resolve_ms": elapsed_ms,
        "dtype": _dtype_name(getattr(module, "weight", None)),
        "device": str(device),
        "gpu_name": _device_name(device),
        "torch_version": _torch_version(),
        "shape_bucket": _shape_bucket(module),
        "batch_size": None,
        "sampler": None,
        "reuse_count": REUSE_COUNTS[module_id],
        "offload_stream": None,
    }
    SAMPLES.append(sample)
    _append_jsonl(_profile_path(), sample)


def _median(values):
    values = [v for v in values if v is not None]
    if not values:
        return 0.0
    return float(statistics.median(values))


def _write_plan():
    path = _plan_path()
    if not path or not SAMPLES:
        return

    grouped = {}
    for sample in SAMPLES:
        key = _sample_key(sample)
        if key not in grouped:
            grouped[key] = {
                "key": key,
                "gpu_name": sample.get("gpu_name"),
                "torch_version": sample.get("torch_version"),
                "model_hint": sample.get("model_hint"),
                "module_name": sample.get("module_name"),
                "module_class": sample.get("module_class"),
                "shape_bucket": sample.get("shape_bucket"),
                "dtype": sample.get("dtype"),
                "batch_size": sample.get("batch_size"),
                "sampler": sample.get("sampler"),
                "estimated_vram_bytes": sample.get("estimated_vram_bytes", 0),
                "transfer_ms": [],
                "sync_wait_ms": [],
                "resolve_ms": [],
                "reuse_count": 0,
                "resident_hits": 0,
                "resident_misses": 0,
            }
        group = grouped[key]
        group["estimated_vram_bytes"] = max(group["estimated_vram_bytes"], sample.get("estimated_vram_bytes", 0) or 0)
        group["reuse_count"] = max(group["reuse_count"], sample.get("reuse_count", 0) or 0)
        group["transfer_ms"].append(sample.get("transfer_ms"))
        group["sync_wait_ms"].append(sample.get("sync_wait_ms"))
        group["resolve_ms"].append(sample.get("resolve_ms"))
        if sample.get("resident") is True:
            group["resident_hits"] += 1
        elif sample.get("resident") is False:
            group["resident_misses"] += 1

    candidates = []
    for group in grouped.values():
        median_transfer_ms = _median(group.pop("transfer_ms"))
        median_sync_wait_ms = _median(group.pop("sync_wait_ms"))
        median_resolve_ms = _median(group.pop("resolve_ms"))
        vram_cost_mb = group["estimated_vram_bytes"] / (1024 * 1024)
        score = (median_transfer_ms + median_sync_wait_ms) * max(1, group["reuse_count"]) - (vram_cost_mb * 0.01)
        group.update({
            "median_transfer_ms": median_transfer_ms,
            "median_sync_wait_ms": median_sync_wait_ms,
            "median_resolve_ms": median_resolve_ms,
            "score": score,
            "selected": False,
        })
        candidates.append(group)

    candidates.sort(key=lambda item: item["score"], reverse=True)
    budget = _budget_bytes()
    used = 0
    for candidate in candidates:
        cost = candidate["estimated_vram_bytes"]
        if budget <= 0 or used + cost <= budget:
            candidate["selected"] = True
            used += cost

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    plan = {
        "timestamp": time.time(),
        "mode": "profile",
        "budget_bytes": budget,
        "selected_bytes": used,
        "candidates": candidates,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, sort_keys=True)
