import json
import os
import time

from comfy.cli_args import args


CURRENT_PROMPT = None
VAE_AUTOTILE_FAILURES = set()


def enabled():
    return getattr(args, "experimental_pascal_autotune", False)


def _stats_path():
    return getattr(args, "pascal_autotune_stats", None)


def _safe_int(value):
    try:
        return int(value)
    except Exception:
        return None


def _safe_shape(shape):
    try:
        return tuple(int(x) for x in shape)
    except Exception:
        return tuple()


def _memory_snapshot(device=None):
    data = {}
    try:
        import torch
        import comfy.model_management

        if device is None:
            device = comfy.model_management.get_torch_device()
        data["device"] = str(device)
        if getattr(device, "type", None) == "cuda":
            data["gpu_name"] = torch.cuda.get_device_name(device)
            data["free_vram_bytes"] = _safe_int(comfy.model_management.get_free_memory(device))
            data["total_vram_bytes"] = _safe_int(comfy.model_management.get_total_memory(device))
            data["torch_peak_allocated_bytes"] = _safe_int(torch.cuda.max_memory_allocated(device))
            data["torch_peak_reserved_bytes"] = _safe_int(torch.cuda.max_memory_reserved(device))
            if data["free_vram_bytes"] is not None and data["total_vram_bytes"] is not None:
                data["estimated_peak_vram_used_bytes"] = data["total_vram_bytes"] - data["free_vram_bytes"]
    except Exception:
        pass
    return data


def _pin_snapshot():
    data = {}
    try:
        import comfy.model_management

        data["pinned_memory_bytes"] = _safe_int(comfy.model_management.TOTAL_PINNED_MEMORY)
        data["pinned_memory_max_bytes"] = _safe_int(comfy.model_management.MAX_PINNED_MEMORY)
        data["dynamic_vbar_prefetch_pin_register_failed"] = _safe_int(
            comfy.model_management.get_dynamic_vbar_prefetch_pin_register_failed()
        )
    except Exception:
        pass
    try:
        import comfy.pinned_memory

        data.update(comfy.pinned_memory.get_pin_telemetry_snapshot())
    except Exception:
        pass
    return data


def _update_prompt_memory(snapshot):
    if CURRENT_PROMPT is None:
        return
    free_vram = snapshot.get("free_vram_bytes")
    if free_vram is not None:
        floor = CURRENT_PROMPT.get("free_vram_floor_bytes")
        CURRENT_PROMPT["free_vram_floor_bytes"] = free_vram if floor is None else min(floor, free_vram)
    peak_allocated = snapshot.get("torch_peak_allocated_bytes")
    if peak_allocated is not None:
        CURRENT_PROMPT["peak_vram_allocated_bytes"] = max(CURRENT_PROMPT.get("peak_vram_allocated_bytes", 0), peak_allocated)
    estimated_used = snapshot.get("estimated_peak_vram_used_bytes")
    if estimated_used is not None:
        CURRENT_PROMPT["peak_vram_used_estimate_bytes"] = max(CURRENT_PROMPT.get("peak_vram_used_estimate_bytes", 0), estimated_used)


def sample_memory(device=None):
    if not enabled():
        return {}
    snapshot = _memory_snapshot(device)
    _update_prompt_memory(snapshot)
    return snapshot


def record_event(event, payload=None, include_memory=True):
    if not enabled():
        return
    payload = dict(payload or {})
    data = {
        "timestamp": time.time(),
        "event": event,
    }
    if CURRENT_PROMPT is not None:
        data["prompt_id"] = CURRENT_PROMPT.get("prompt_id")
    if include_memory:
        memory = _memory_snapshot()
        _update_prompt_memory(memory)
        data.update(memory)
    data.update(_pin_snapshot())
    data.update(payload)

    path = _stats_path()
    if not path:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, sort_keys=True) + "\n")


def prompt_start(prompt_id, cache_type=None):
    global CURRENT_PROMPT
    if not enabled():
        return
    CURRENT_PROMPT = {
        "prompt_id": prompt_id,
        "start_time": time.perf_counter(),
        "free_vram_floor_bytes": None,
        "peak_vram_allocated_bytes": 0,
        "peak_vram_used_estimate_bytes": 0,
    }
    try:
        import torch
        import comfy.model_management

        device = comfy.model_management.get_torch_device()
        if getattr(device, "type", None) == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        pass
    record_event("prompt_start", {"cache_type": str(cache_type)}, include_memory=True)


def prompt_end(success=None, cache_type=None):
    global CURRENT_PROMPT
    if not enabled() or CURRENT_PROMPT is None:
        return
    elapsed_ms = (time.perf_counter() - CURRENT_PROMPT["start_time"]) * 1000.0
    sample_memory()
    payload = {
        "cache_type": str(cache_type),
        "success": success,
        "prompt_execution_ms": elapsed_ms,
        "free_vram_floor_bytes": CURRENT_PROMPT.get("free_vram_floor_bytes"),
        "peak_vram_allocated_bytes": CURRENT_PROMPT.get("peak_vram_allocated_bytes"),
        "peak_vram_used_estimate_bytes": CURRENT_PROMPT.get("peak_vram_used_estimate_bytes"),
    }
    record_event("prompt_end", payload, include_memory=True)
    CURRENT_PROMPT = None


def record_model_load(model_name, elapsed_ms, success=True, **kwargs):
    payload = {
        "model_name": model_name,
        "model_load_ms": elapsed_ms,
        "success": success,
    }
    payload.update(kwargs)
    record_event("model_load", payload, include_memory=True)


def wrap_sampler_callback(callback, device=None):
    if not enabled() or callback is None:
        return callback

    def wrapped(step, x0, x, total_steps):
        callback(step, x0, x, total_steps)
        sample_memory(device)

    return wrapped


def record_sampler(elapsed_ms, **kwargs):
    payload = {
        "sampler_ms": elapsed_ms,
    }
    payload.update(kwargs)
    record_event("sampler", payload, include_memory=True)


def record_prefetch_stats(stats, mode=None, final_depth=None):
    record_event(
        "prefetch_stats",
        {
            "prefetch_mode": mode,
            "prefetch_final_depth": final_depth,
            "prefetch_stats": dict(stats or {}),
        },
        include_memory=True,
    )


def record_cache_demote_stats(stats):
    record_event(
        "cache_demote_stats",
        {
            "cache_demote_stats": dict(stats or {}),
        },
        include_memory=True,
    )


def vae_autotile_enabled():
    return enabled() and not getattr(args, "disable_pascal_vae_autotile", False)


def vae_decode_signature(vae_name, sample_shape, vae_dtype, device, memory_used=None):
    memory_bucket_mb = None
    if memory_used is not None:
        try:
            memory_bucket_mb = int(round((int(memory_used) / (1024 * 1024)) / 64.0) * 64)
        except Exception:
            memory_bucket_mb = None
    gpu_name = str(device)
    try:
        import torch

        if getattr(device, "type", None) == "cuda":
            gpu_name = torch.cuda.get_device_name(device)
    except Exception:
        pass
    return {
        "gpu_name": gpu_name,
        "device": str(device),
        "vae_name": str(vae_name),
        "sample_shape": _safe_shape(sample_shape),
        "vae_dtype": str(vae_dtype),
        "memory_bucket_mb": memory_bucket_mb,
    }


def _signature_key(signature):
    try:
        return json.dumps(signature, sort_keys=True, separators=(",", ":"))
    except Exception:
        return None


def vae_decode_should_tile(signature):
    if not vae_autotile_enabled():
        return False
    key = _signature_key(signature)
    return key is not None and key in VAE_AUTOTILE_FAILURES


def record_vae_decode_oom(signature, **kwargs):
    if not vae_autotile_enabled():
        return
    key = _signature_key(signature)
    if key is not None:
        VAE_AUTOTILE_FAILURES.add(key)
    payload = {
        "vae_decode_signature": signature,
        "learned_autotile": True,
    }
    payload.update(kwargs)
    record_event("vae_decode_oom_autotile_learned", payload, include_memory=True)


def record_vae_decode_autotile_skip(signature, **kwargs):
    if not vae_autotile_enabled():
        return
    payload = {
        "vae_decode_signature": signature,
        "learned_autotile": True,
    }
    payload.update(kwargs)
    record_event("vae_decode_autotile_skip_full", payload, include_memory=True)


def record_pre_vae_evacuation(elapsed_ms, **kwargs):
    payload = {
        "pre_vae_evacuation_ms": elapsed_ms,
    }
    payload.update(kwargs)
    record_event("pre_vae_evacuation", payload, include_memory=True)
