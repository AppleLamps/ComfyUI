import json
import os
import time

import torch

import comfy_aimdo.model_vbar
import comfy.memory_management
import comfy.model_management
import comfy.ops
import comfy.perf_telemetry
import comfy.pinned_memory
import comfy.vbar_residency

PREFETCH_QUEUES = []


def cleanup_prefetched_modules(comfy_modules):
    for s in comfy_modules:
        prefetch = getattr(s, "_prefetch", None)
        if prefetch is None:
            continue
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                lowvram_fn.clear_prepared()
        if prefetch["signature"] is not None:
            comfy.vbar_residency.check_pressure()
            comfy_aimdo.model_vbar.vbar_unpin(s._v)
        delattr(s, "_prefetch")


def _prefetch_modules_for(module):
    comfy_modules = []
    for s in module.modules():
        if hasattr(s, "_v"):
            comfy_modules.append(s)
    return comfy_modules


def _registerable_size(comfy_modules):
    registerable_size = 0
    for s in comfy_modules:
        registerable_size += comfy.memory_management.vram_aligned_size([s.weight, s.bias])
        for param_key in ("weight", "bias"):
            lowvram_fn = getattr(s, param_key + "_lowvram_function", None)
            if lowvram_fn is not None:
                registerable_size += lowvram_fn.memory_required()
    return registerable_size


def _legacy_prefetch_queue_pop(queue, device, module):
    consumed = queue.pop(0)
    if consumed is not None:
        offload_stream, prefetch_state = consumed
        if offload_stream is not None:
            offload_stream.wait_stream(comfy.model_management.current_stream(device))
        _, comfy_modules = prefetch_state
        if comfy_modules is not None:
            cleanup_prefetched_modules(comfy_modules)

    prefetch = queue[0]
    if prefetch is not None:
        comfy_modules = _prefetch_modules_for(prefetch)
        registerable_size = _registerable_size(comfy_modules)

        offload_stream = comfy.ops.cast_modules_with_vbar(comfy_modules, None, device, None, True)
        if not comfy.model_management.args.fast_disk:
            comfy.model_management.ensure_pin_registerable(registerable_size)
        profile_sync_start = time.perf_counter() if comfy.vbar_residency.enabled() and offload_stream is not None else None
        comfy.model_management.sync_stream(device, offload_stream)
        if profile_sync_start is not None:
            comfy.vbar_residency.record_sync_wait_modules(comfy_modules, device, (time.perf_counter() - profile_sync_start) * 1000.0)
        queue[0] = (offload_stream, (prefetch, comfy_modules))


class PrefetchEntry:
    def __init__(self, index, module, comfy_modules, offload_stream, event):
        self.index = index
        self.module = module
        self.comfy_modules = comfy_modules
        self.offload_stream = offload_stream
        self.event = event

    def ready(self):
        if self.event is None:
            return self.offload_stream is None
        try:
            return self.event.query()
        except RuntimeError:
            return False


class AdaptivePrefetchQueue:
    def __init__(self, modules, device, mode):
        self.modules = modules
        self.device = device
        self.mode = mode
        self.module_indexes = {id(module): i for i, module in enumerate(modules)}
        self.entries = {}
        self.last_consumed = None
        self.next_index = 0
        self.depth = 1 if mode == "adaptive" else int(mode)
        self.window = []
        self.pin_failures_start = comfy.model_management.get_dynamic_vbar_prefetch_pin_register_failed()
        self.last_pin_failures = self.pin_failures_start
        self.last_pin_telemetry = comfy.pinned_memory.get_pin_telemetry_snapshot()
        self.stats = {
            "prefetch_started": 0,
            "prefetch_consumed_hot": 0,
            "prefetch_consumed_late": 0,
            "prefetch_discarded": 0,
            "pin_register_failed": 0,
            "pin_stolen_from": 0,
            "pin_stolen_to": 0,
            "pin_suppressed": 0,
            "pin_churn_family_count": 0,
            "avg_wait_stream_ms": 0.0,
            "free_vram_min": None,
        }
        self.wait_stream_samples = []
        self.finished = False
        self._sample_free_vram()

    def pop(self, device, module):
        if self.finished:
            return

        if self.last_consumed is not None:
            cleanup_prefetched_modules(self.last_consumed.comfy_modules)
            self.last_consumed = None

        if module is None:
            self.cleanup(flush=True)
            return

        current_index = self.module_indexes.get(id(module), self.next_index)
        self._discard_stale(current_index)
        self.next_index = current_index + 1
        entry = self.entries.pop(current_index, None)
        self._consume(entry)
        self._sample_free_vram()
        self._update_pin_failures()
        self._update_pin_churn()
        self._adapt()
        self._schedule_ahead(current_index)

    def cleanup(self, flush=False):
        if self.finished:
            return
        if self.last_consumed is not None:
            cleanup_prefetched_modules(self.last_consumed.comfy_modules)
            self.last_consumed = None
        for entry in list(self.entries.values()):
            self.stats["prefetch_discarded"] += 1
            cleanup_prefetched_modules(entry.comfy_modules)
        self.entries.clear()
        self._update_pin_failures()
        self._update_pin_churn()
        self._flush_stats() if flush else None
        self.finished = True

    def _consume(self, entry):
        if entry is None:
            return

        if entry.ready():
            self.stats["prefetch_consumed_hot"] += 1
            late = 0
        else:
            self.stats["prefetch_consumed_late"] += 1
            late = 1

        if entry.offload_stream is not None:
            start = time.perf_counter()
            comfy.model_management.sync_stream(self.device, entry.offload_stream)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            comfy.vbar_residency.record_sync_wait_modules(entry.comfy_modules, self.device, elapsed_ms)
            self.wait_stream_samples.append(elapsed_ms)
            self.stats["avg_wait_stream_ms"] = sum(self.wait_stream_samples) / len(self.wait_stream_samples)

        self.last_consumed = entry
        self.window.append({"late": late, "discarded": 0, "pin_failed": 0, "pin_churn": 0, "vram_low": self._vram_low()})
        self.window = self.window[-8:]

    def _discard_stale(self, current_index):
        stale_indexes = [index for index in self.entries if index < current_index]
        if len(stale_indexes) == 0:
            return
        for index in stale_indexes:
            entry = self.entries.pop(index)
            cleanup_prefetched_modules(entry.comfy_modules)
            self.stats["prefetch_discarded"] += 1
        self.window.append({"late": 0, "discarded": len(stale_indexes), "pin_failed": 0, "pin_churn": 0, "vram_low": self._vram_low()})
        self.window = self.window[-8:]

    def _schedule_ahead(self, current_index):
        target_depth = self.depth if self.mode == "adaptive" else int(self.mode)
        for index in range(current_index + 1, min(len(self.modules), current_index + target_depth + 1)):
            if index in self.entries:
                continue
            self._schedule(index)

    def _schedule(self, index):
        module = self.modules[index]
        comfy_modules = _prefetch_modules_for(module)
        if len(comfy_modules) == 0:
            return
        if any(hasattr(s, "_prefetch") for s in comfy_modules):
            return

        registerable_size = _registerable_size(comfy_modules)
        if not comfy.model_management.args.fast_disk:
            if not comfy.model_management.ensure_pin_registerable(registerable_size):
                self._record_pin_pressure()
                return

        offload_stream = comfy.ops.cast_modules_with_vbar(comfy_modules, None, self.device, None, True)
        event = self._record_event(offload_stream)
        self.entries[index] = PrefetchEntry(index, module, comfy_modules, offload_stream, event)
        self.stats["prefetch_started"] += 1
        self._sample_free_vram()

    def _record_event(self, offload_stream):
        if offload_stream is None or not comfy.model_management.is_device_cuda(self.device):
            return None
        try:
            event = torch.cuda.Event()
            event.record(offload_stream)
            return event
        except RuntimeError:
            return None

    def _sample_free_vram(self):
        try:
            free_vram = comfy.model_management.get_free_memory(self.device)
        except Exception:
            return
        if self.stats["free_vram_min"] is None:
            self.stats["free_vram_min"] = free_vram
        else:
            self.stats["free_vram_min"] = min(self.stats["free_vram_min"], free_vram)

    def _vram_floor(self):
        floor_mb = getattr(comfy.model_management.args, "dynamic_vbar_prefetch_vram_floor_mb", None)
        if floor_mb is not None:
            return floor_mb * 1024 * 1024
        return comfy.model_management.minimum_inference_memory()

    def _vram_low(self):
        free_vram = self.stats["free_vram_min"]
        return free_vram is not None and free_vram < self._vram_floor()

    def _update_pin_failures(self):
        current = comfy.model_management.get_dynamic_vbar_prefetch_pin_register_failed()
        delta = current - self.last_pin_failures
        if delta > 0:
            self.stats["pin_register_failed"] += delta
            if self.window:
                self.window[-1]["pin_failed"] += delta
        self.last_pin_failures = current

    def _update_pin_churn(self):
        current = comfy.pinned_memory.get_pin_telemetry_snapshot()
        churn_delta = 0
        for key in ("pin_stolen_from", "pin_stolen_to", "pin_suppressed"):
            delta = current.get(key, 0) - self.last_pin_telemetry.get(key, 0)
            if delta > 0:
                self.stats[key] += delta
                churn_delta += delta
        self.stats["pin_churn_family_count"] = current.get("pin_churn_family_count", 0)
        if churn_delta > 0:
            if self.window:
                self.window[-1]["pin_churn"] = self.window[-1].get("pin_churn", 0) + churn_delta
            else:
                self.window.append({"late": 0, "discarded": 0, "pin_failed": 0, "pin_churn": churn_delta, "vram_low": self._vram_low()})
                self.window = self.window[-8:]
        self.last_pin_telemetry = current

    def _record_pin_pressure(self):
        self.stats["pin_register_failed"] += 1
        if self.window:
            self.window[-1]["pin_failed"] += 1
        else:
            self.window.append({"late": 0, "discarded": 0, "pin_failed": 1, "pin_churn": 0, "vram_low": self._vram_low()})
        self.window = self.window[-8:]

    def _adapt(self):
        if self.mode != "adaptive" or len(self.window) == 0:
            return

        recent_late = sum(item["late"] for item in self.window)
        recent_pin_failed = sum(item["pin_failed"] for item in self.window)
        recent_pin_churn = sum(item.get("pin_churn", 0) for item in self.window)
        recent_discarded = sum(item["discarded"] for item in self.window)
        vram_low = self._vram_low() or any(item["vram_low"] for item in self.window)

        if vram_low or recent_pin_failed > 0 or recent_pin_churn > 0 or recent_discarded > 0:
            self.depth = max(0, self.depth - 1)
        elif recent_late > 0:
            self.depth = min(2, self.depth + 1)

    def _flush_stats(self):
        comfy.perf_telemetry.record_prefetch_stats(self.stats, mode=self.mode, final_depth=self.depth)
        path = getattr(comfy.model_management.args, "dynamic_vbar_prefetch_stats", None)
        if not path:
            return
        data = {
            "timestamp": time.time(),
            "mode": self.mode,
            "final_depth": self.depth,
            "stats": self.stats,
        }
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, sort_keys=True) + "\n")


def cleanup_prefetch_queues():
    global PREFETCH_QUEUES

    for queue in PREFETCH_QUEUES:
        if hasattr(queue, "cleanup"):
            queue.cleanup(flush=True)
            continue
        for entry in queue:
            if entry is None or not isinstance(entry, tuple):
                continue
            _, prefetch_state = entry
            comfy_modules = prefetch_state[1]
            if comfy_modules is not None:
                cleanup_prefetched_modules(comfy_modules)
    PREFETCH_QUEUES = []


def prefetch_queue_pop(queue, device, module):
    if queue is None:
        return
    if isinstance(queue, AdaptivePrefetchQueue):
        queue.pop(device, module)
        return
    _legacy_prefetch_queue_pop(queue, device, module)


def make_prefetch_queue(queue, device, transformer_options):
    if (not transformer_options.get("prefetch_dynamic_vbars", False)
        or comfy.model_management.NUM_STREAMS == 0
        or comfy.model_management.is_device_cpu(device)
        or not comfy.model_management.device_supports_non_blocking(device)):
        return None

    mode = getattr(comfy.model_management.args, "dynamic_vbar_prefetch_depth", "current")
    if mode == "0":
        return None
    if mode == "current":
        queue = [None] + queue + [None]
    else:
        queue = AdaptivePrefetchQueue(queue, device, mode)
    PREFETCH_QUEUES.append(queue)
    return queue
