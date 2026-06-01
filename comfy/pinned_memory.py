import bisect

import comfy.model_management
import comfy.memory_management
import comfy.utils
import comfy_aimdo.host_buffer
import comfy_aimdo.torch
import torch

from comfy.cli_args import args

class PinTelemetry:
    def __init__(self):
        self.reset()

    def reset(self):
        self.counters = {
            "pin_created": 0,
            "pin_reused": 0,
            "pin_stolen_from": 0,
            "pin_stolen_to": 0,
            "register_failed": 0,
            "suppressed": 0,
        }
        self.families = {}
        self.active = {}

    def enabled(self):
        return getattr(args, "dynamic_vbar_prefetch_depth", "current") == "adaptive"

    def _shape(self, tensor):
        if tensor is None:
            return None
        shape = getattr(tensor, "shape", None)
        return None if shape is None else tuple(shape)

    def family_key(self, module, subset, size):
        return (
            subset,
            module.__class__.__name__,
            self._shape(getattr(module, "weight", None)),
            self._shape(getattr(module, "bias", None)),
            int(size) if size is not None else None,
        )

    def family(self, key):
        return self.families.setdefault(key, {"lifetimes": [], "suppressed": False})

    def is_suppressed(self, module, subset, size):
        if not self.enabled():
            return False
        return self.family(self.family_key(module, subset, size))["suppressed"]

    def start(self, module, subset, size):
        if not self.enabled():
            return
        key = self.family_key(module, subset, size)
        self.family(key)
        self.active[id(module)] = {"key": key, "uses": 0}

    def reuse(self, module, subset, size):
        if not self.enabled():
            return
        self.counters["pin_reused"] += 1
        active = self.active.get(id(module), None)
        if active is None:
            self.start(module, subset, size)
            active = self.active.get(id(module), None)
        if active is not None:
            active["uses"] += 1

    def close(self, module):
        if not self.enabled():
            return
        active = self.active.pop(id(module), None)
        if active is None:
            return
        family = self.family(active["key"])
        family["lifetimes"].append(active["uses"])
        if len(family["lifetimes"]) >= 4 and not family["suppressed"]:
            lifetimes = sorted(family["lifetimes"])
            mid = len(lifetimes) // 2
            if len(lifetimes) % 2 == 0:
                median = (lifetimes[mid - 1] + lifetimes[mid]) / 2
            else:
                median = lifetimes[mid]
            if median < 1:
                family["suppressed"] = True
                self.counters["suppressed"] += 1

    def created(self, module, subset, size):
        if not self.enabled():
            return
        self.counters["pin_created"] += 1
        self.start(module, subset, size)

    def stolen(self, victim, module, subset, size):
        if not self.enabled():
            return
        self.counters["pin_stolen_from"] += 1
        self.close(victim)
        self.counters["pin_stolen_to"] += 1
        self.start(module, subset, size)

    def register_failed(self, module, subset, size):
        if not self.enabled():
            return
        self.counters["register_failed"] += 1

    def snapshot(self):
        data = dict(self.counters)
        data["pin_suppressed"] = data["suppressed"]
        data["pin_churn_family_count"] = sum(1 for family in self.families.values() if family["suppressed"])
        return data


PIN_TELEMETRY = PinTelemetry()


def get_pin_telemetry_snapshot():
    return PIN_TELEMETRY.snapshot()


def reset_pin_telemetry():
    PIN_TELEMETRY.reset()


def close_pin_lifetime(module):
    PIN_TELEMETRY.close(module)


def _add_to_bucket(module, buckets, size, priority):
    bucket = buckets.setdefault(size, [])
    entry = [-priority, 0, module]
    entry[1] = id(entry)
    bisect.insort(bucket, entry)
    module._pin_balancer_entry = entry

def _steal_pin(module, stack, buckets, size, priority):
    bucket = buckets.get(size)
    if bucket is None:
        return False

    while bucket and bucket[-1][-1] is None:
        bucket.pop()
    if not bucket:
        del buckets[size]
        return False

    if priority <= -bucket[-1][0]:
        return False

    *_, victim = bucket.pop()
    PIN_TELEMETRY.stolen(victim, module, getattr(module, "_pin_subset", "weights"), size)
    module._pin = victim._pin
    module._pin_registered = victim._pin_registered
    module._pin_stack_index = victim._pin_stack_index
    stack[module._pin_stack_index] = (module, stack[module._pin_stack_index][1])

    victim._pin_registered = False
    del victim._pin
    del victim._pin_stack_index
    del victim._pin_balancer_entry

    _add_to_bucket(module, buckets, size, priority)
    return True

def get_pin(module, subset="weights"):
    pin = getattr(module, "_pin", None)
    if pin is None or args.disable_pinned_memory:
        return pin

    if module._pin_registered:
        PIN_TELEMETRY.reuse(module, subset, pin.nbytes)
        return pin

    _, _, stack_split, pinned_size, *_ = module._pin_state[subset]
    size = pin.nbytes
    comfy.model_management.ensure_pin_registerable(size)

    if torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), size, 1) != 0:
        comfy.model_management.record_dynamic_vbar_prefetch_pin_register_failed()
        PIN_TELEMETRY.register_failed(module, subset, size)
        comfy.model_management.discard_cuda_async_error()
        return pin

    module._pin_registered = True
    stack_split[0] = max(stack_split[0], module._pin_stack_index)
    comfy.model_management.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    PIN_TELEMETRY.reuse(module, subset, size)
    return pin

def pin_memory(module, subset="weights", size=None):
    pin_state = module._pin_state
    if args.disable_pinned_memory:
        return

    pin = get_pin(module, subset)
    if pin is not None:
        return

    hostbuf, stack, stack_split, pinned_size, counter, buckets = pin_state[subset]
    if size is None:
        size = comfy.memory_management.vram_aligned_size([ module.weight, module.bias ])
    module._pin_subset = subset
    if PIN_TELEMETRY.is_suppressed(module, subset, size):
        return

    offset = hostbuf.size
    registerable_size = size
    priority = getattr(module, "_pin_balancer_priority", None)

    if priority is None:
        priority = comfy.utils.bit_reverse_range(counter[0], 16)
        counter[0] += 1
        module._pin_balancer_priority = priority

    comfy.memory_management.extra_ram_release(comfy.memory_management.RAM_CACHE_HEADROOM)
    if (not comfy.model_management.ensure_pin_budget(size) or
        not comfy.model_management.ensure_pin_registerable(registerable_size)):
        return _steal_pin(module, stack, buckets, size, priority)

    try:
        hostbuf.extend(size=size)
    except RuntimeError:
        return _steal_pin(module, stack, buckets, size, priority)

    module._pin = comfy_aimdo.torch.hostbuf_to_tensor(hostbuf)[offset:offset + size]
    module._pin.untyped_storage()._comfy_hostbuf = hostbuf
    stack.append((module, offset))
    module._pin_registered = True
    module._pin_stack_index = len(stack) - 1
    stack_split[0] = max(stack_split[0], module._pin_stack_index)
    comfy.model_management.TOTAL_PINNED_MEMORY += size
    pinned_size[0] += size
    _add_to_bucket(module, buckets, size, priority)
    PIN_TELEMETRY.created(module, subset, size)
    return True
