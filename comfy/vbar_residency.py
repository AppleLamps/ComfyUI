import json
import os
import re
import statistics
import time
from collections import defaultdict

try:
    import torch
except Exception:
    torch = None

from comfy.cli_args import args


SAMPLES = []
PENDING_SAMPLES = []
REUSE_COUNTS = defaultdict(int)
PROMPT_ID = None
ENFORCE_PLAN = None
ENFORCE_SELECTED = set()
ENFORCE_DISABLED = False
ENFORCED_BYTES = 0
ENFORCED_MODULES = {}
PIN_FAILURES_START = 0
PIN_STATS_START = {}


def enabled():
    return getattr(args, "dynamic_vbar_residency_mode", "off") == "profile"


def enforcing():
    return getattr(args, "dynamic_vbar_residency_mode", "off") == "enforce"


def start_prompt(prompt_id=None):
    global PROMPT_ID
    global ENFORCE_PLAN
    global ENFORCE_SELECTED
    global ENFORCE_DISABLED
    global ENFORCED_BYTES
    global PIN_FAILURES_START
    global PIN_STATS_START

    PROMPT_ID = prompt_id
    REUSE_COUNTS.clear()
    PENDING_SAMPLES.clear()
    ENFORCE_DISABLED = False
    ENFORCED_BYTES = 0
    ENFORCED_MODULES.clear()
    PIN_FAILURES_START = _pin_failures()
    PIN_STATS_START = _pin_stats()
    ENFORCE_PLAN = _load_enforce_plan() if enforcing() else None
    ENFORCE_SELECTED = _selected_plan_modules(ENFORCE_PLAN)


def finish_prompt():
    if enabled():
        _flush_profile()
        _write_plan()


def _module_name(module):
    return getattr(module, "seed_key", None) or getattr(module, "_vbar_residency_name", None) or module.__class__.__name__


def _phase(module_name):
    if module_name.startswith("diffusion_model."):
        return "diffusion"
    if module_name.startswith("qwen3_4b.") or module_name.startswith("cond_stage_model.") or "text_encoder" in module_name:
        return "text_encoder"
    if module_name.startswith(("decoder.", "encoder.", "quant_", "post_quant_")):
        return "vae"
    return "other"


def _module_group(module_name):
    match = re.search(r"(diffusion_model\.layers\.\d+|diffusion_model\.noise_refiner\.\d+|diffusion_model\.final_layer)", module_name)
    if match is not None:
        return match.group(1)
    if module_name.startswith("diffusion_model."):
        return module_name.rsplit(".", 1)[0]
    return _phase(module_name)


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


def _enforce_plan_path():
    return getattr(args, "dynamic_vbar_residency_enforce_plan", None) or _plan_path()


def _budget_bytes(plan=None):
    budget_mb = getattr(args, "dynamic_vbar_residency_budget_mb", None)
    if budget_mb is not None:
        return int(budget_mb * 1024 * 1024)
    if plan is not None:
        try:
            budget = int(plan.get("budget_bytes", 0))
            if budget > 0:
                return budget
        except Exception:
            pass
    try:
        import comfy.model_management
        return int(comfy.model_management.minimum_inference_memory())
    except Exception:
        return 0


def _vram_floor_bytes():
    floor_mb = getattr(args, "dynamic_vbar_residency_vram_floor_mb", None)
    if floor_mb is not None:
        return int(floor_mb * 1024 * 1024)
    try:
        import comfy.model_management
        return int(comfy.model_management.minimum_inference_memory())
    except Exception:
        return 0


def _append_sample(sample):
    SAMPLES.append(sample)
    PENDING_SAMPLES.append(sample)


def _flush_profile():
    path = _profile_path()
    if not path or not PENDING_SAMPLES:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for sample in PENDING_SAMPLES:
            f.write(json.dumps(sample, sort_keys=True) + "\n")
    PENDING_SAMPLES.clear()


def _base_sample(module, device, event):
    module_name = _module_name(module)
    module_id = id(module)
    return {
        "timestamp": time.time(),
        "prompt_id": PROMPT_ID,
        "event": event,
        "module_id": module_id,
        "module_name": module_name,
        "module_class": module.__class__.__name__,
        "model_hint": getattr(module, "seed_key", None),
        "phase": _phase(module_name),
        "module_group": _module_group(module_name),
        "estimated_vram_bytes": _module_bytes(module),
        "dtype": _dtype_name(getattr(module, "weight", None)),
        "device": str(device),
        "gpu_name": _device_name(device),
        "torch_version": _torch_version(),
        "shape_bucket": _shape_bucket(module),
        "batch_size": None,
        "sampler": None,
        "reuse_count": REUSE_COUNTS[module_id],
    }


def record_cast(modules, device, elapsed_ms, offload_stream=None):
    if not enabled():
        return
    count = max(1, len(modules))
    transfer_ms = elapsed_ms / count
    for module in modules:
        prefetch = getattr(module, "_prefetch", {}) or {}
        module_id = id(module)
        REUSE_COUNTS[module_id] += 1
        sample = _base_sample(module, device, "cast")
        sample.update({
            "resident": bool(prefetch.get("resident", False)),
            "transfer_ms": transfer_ms,
            "sync_wait_ms": None,
            "resolve_ms": None,
            "offload_stream": offload_stream is not None,
            "reuse_count": REUSE_COUNTS[module_id],
        })
        _append_sample(sample)


def record_sync_wait(module, device, elapsed_ms):
    if not enabled() or module is None:
        return
    sample = _base_sample(module, device, "sync_wait")
    sample.update({
        "resident": None,
        "transfer_ms": None,
        "sync_wait_ms": elapsed_ms,
        "resolve_ms": None,
        "offload_stream": True,
    })
    _append_sample(sample)


def record_sync_wait_modules(modules, device, elapsed_ms):
    if not enabled():
        return
    count = max(1, len(modules))
    for module in modules:
        record_sync_wait(module, device, elapsed_ms / count)


def record_resolve(module, device, elapsed_ms, resident=None):
    if not enabled():
        return
    sample = _base_sample(module, device, "resolve")
    sample.update({
        "resident": resident if resident is not None else bool((getattr(module, "_prefetch", {}) or {}).get("resident", False)),
        "transfer_ms": None,
        "sync_wait_ms": None,
        "resolve_ms": elapsed_ms,
        "offload_stream": None,
    })
    _append_sample(sample)


def _median(values):
    values = [v for v in values if v is not None]
    if not values:
        return 0.0
    return float(statistics.median(values))


def _exclusion_reason(group):
    if group["phase"] != "diffusion":
        return "non_diffusion_phase"
    if group["reuse_count"] < 2:
        return "single_use"
    if group["estimated_vram_bytes"] <= 0:
        return "unknown_size"
    return None


def _score_candidate(group, median_transfer_ms, median_sync_wait_ms):
    vram_cost_mb = group["estimated_vram_bytes"] / (1024 * 1024)
    wait_score = median_sync_wait_ms * max(1, group["reuse_count"])
    transfer_score = median_transfer_ms * max(1, group["reuse_count"]) * 0.25
    return wait_score + transfer_score - (vram_cost_mb * 0.01)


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
                "phase": sample.get("phase"),
                "module_group": sample.get("module_group"),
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
    group_summary = defaultdict(lambda: {"candidate_count": 0, "selected_count": 0, "selected_bytes": 0})
    for group in grouped.values():
        median_transfer_ms = _median(group.pop("transfer_ms"))
        median_sync_wait_ms = _median(group.pop("sync_wait_ms"))
        median_resolve_ms = _median(group.pop("resolve_ms"))
        exclusion_reason = _exclusion_reason(group)
        score = _score_candidate(group, median_transfer_ms, median_sync_wait_ms)
        group.update({
            "median_transfer_ms": median_transfer_ms,
            "median_sync_wait_ms": median_sync_wait_ms,
            "median_resolve_ms": median_resolve_ms,
            "score": score,
            "selected": False,
            "exclusion_reason": exclusion_reason,
        })
        candidates.append(group)
        group_summary[group["module_group"]]["candidate_count"] += 1

    candidates.sort(key=lambda item: item["score"], reverse=True)
    budget = _budget_bytes()
    used = 0
    for candidate in candidates:
        cost = candidate["estimated_vram_bytes"]
        if candidate["exclusion_reason"] is not None:
            continue
        if budget <= 0 or used + cost <= budget:
            candidate["selected"] = True
            used += cost
            summary = group_summary[candidate["module_group"]]
            summary["selected_count"] += 1
            summary["selected_bytes"] += cost

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    plan = {
        "timestamp": time.time(),
        "mode": "profile",
        "budget_bytes": budget,
        "selected_bytes": used,
        "candidate_count": len(candidates),
        "selected_count": sum(1 for candidate in candidates if candidate["selected"]),
        "module_groups": dict(sorted(group_summary.items())),
        "candidates": candidates,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, sort_keys=True)


def _load_enforce_plan():
    path = _enforce_plan_path()
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _selected_plan_modules(plan):
    if not plan:
        return set()
    selected = set()
    for candidate in plan.get("candidates", []):
        if candidate.get("selected") and candidate.get("phase") == "diffusion":
            module_name = candidate.get("module_name")
            if module_name:
                selected.add(module_name)
    return selected


def apply_module_plan(module, estimated_bytes=None):
    if not enforcing() or ENFORCE_DISABLED:
        _clear_keep_resident(module)
        return False
    module_name = _module_name(module)
    if module_name not in ENFORCE_SELECTED or _phase(module_name) != "diffusion":
        _clear_keep_resident(module)
        return False

    global ENFORCED_BYTES
    size = int(estimated_bytes if estimated_bytes is not None else _module_bytes(module))
    if size <= 0:
        _clear_keep_resident(module)
        return False
    if id(module) in ENFORCED_MODULES:
        return True
    budget = _budget_bytes(ENFORCE_PLAN)
    if budget > 0 and ENFORCED_BYTES + size > budget:
        _clear_keep_resident(module)
        return False

    module._vbar_keep_resident = True
    module._vbar_keep_resident_bytes = size
    ENFORCED_MODULES[id(module)] = module
    ENFORCED_BYTES += size
    return True


def _clear_keep_resident(module):
    if hasattr(module, "_vbar_keep_resident"):
        delattr(module, "_vbar_keep_resident")
    if hasattr(module, "_vbar_keep_resident_bytes"):
        delattr(module, "_vbar_keep_resident_bytes")
    ENFORCED_MODULES.pop(id(module), None)


def should_keep_resident(module, device=None):
    if not enforcing() or ENFORCE_DISABLED:
        return False
    if not getattr(module, "_vbar_keep_resident", False):
        return False
    if _pressure_detected(device):
        disable_enforcement(unpin=False)
    return False


def check_pressure(device=None):
    if enforcing() and not ENFORCE_DISABLED and _pressure_detected(device):
        disable_enforcement(unpin=False)
        return True
    return False


def apply_vbar_watermark(vbar):
    if not enforcing() or ENFORCE_DISABLED or ENFORCED_BYTES <= 0 or vbar is None:
        return False
    try:
        current = int(vbar.get_watermark())
    except Exception:
        return False
    if current < 1024 * 1024:
        return False
    target = current + ENFORCED_BYTES
    try:
        vbar.set_watermark_limit(target)
        return True
    except Exception:
        return False


def disable_enforcement(unpin=False):
    global ENFORCE_DISABLED
    ENFORCE_DISABLED = True
    if unpin:
        try:
            import comfy_aimdo.model_vbar
            for module in list(ENFORCED_MODULES.values()):
                if hasattr(module, "_v"):
                    comfy_aimdo.model_vbar.vbar_unpin(module._v)
                _clear_keep_resident(module)
        except Exception:
            pass


def _pressure_detected(device=None):
    floor = _vram_floor_bytes()
    if floor > 0 and device is not None:
        try:
            import comfy.model_management
            if comfy.model_management.get_free_memory(device) < floor:
                return True
        except Exception:
            pass
    if _pin_failures() > PIN_FAILURES_START:
        return True
    current = _pin_stats()
    for key in ("pin_stolen_from", "pin_stolen_to", "pin_suppressed", "suppressed"):
        if current.get(key, 0) > PIN_STATS_START.get(key, 0):
            return True
    return False


def _pin_failures():
    try:
        import comfy.model_management
        return comfy.model_management.get_dynamic_vbar_prefetch_pin_register_failed()
    except Exception:
        return 0


def _pin_stats():
    try:
        import comfy.pinned_memory
        return comfy.pinned_memory.get_pin_telemetry_snapshot()
    except Exception:
        return {}
