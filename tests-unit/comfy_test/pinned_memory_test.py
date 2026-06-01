from types import SimpleNamespace

import pytest

import comfy.pinned_memory as pinned_memory


class FakeWeight:
    shape = (2, 2)


class FakePin:
    def __init__(self, size):
        self.nbytes = size
        self._size = size
        self._storage = SimpleNamespace()

    def numel(self):
        return self._size

    def element_size(self):
        return 1

    def data_ptr(self):
        return id(self)

    def untyped_storage(self):
        return self._storage


class FakeHostTensor:
    def __getitem__(self, item):
        return FakePin(item.stop - item.start)


class FakeHostbuf:
    def __init__(self):
        self.size = 0
        self.extended = False

    def extend(self, size):
        self.extended = True
        self.size += size


class FakeModule:
    def __init__(self, pin_state):
        self.weight = FakeWeight()
        self.bias = None
        self._pin_state = pin_state


@pytest.fixture
def pin_env(monkeypatch):
    pinned_memory.reset_pin_telemetry()
    args = SimpleNamespace(disable_pinned_memory=False, dynamic_vbar_prefetch_depth="adaptive")
    monkeypatch.setattr(pinned_memory, "args", args)
    monkeypatch.setattr(pinned_memory.comfy.model_management, "ensure_pin_budget", lambda size: True)
    monkeypatch.setattr(pinned_memory.comfy.model_management, "ensure_pin_registerable", lambda size: True)
    monkeypatch.setattr(pinned_memory.comfy.model_management, "record_dynamic_vbar_prefetch_pin_register_failed", lambda: None)
    monkeypatch.setattr(pinned_memory.comfy.model_management, "discard_cuda_async_error", lambda: None)
    monkeypatch.setattr(pinned_memory.comfy.memory_management, "extra_ram_release", lambda size: None)
    monkeypatch.setattr(pinned_memory.comfy.memory_management, "RAM_CACHE_HEADROOM", 0)
    monkeypatch.setattr(pinned_memory.comfy.memory_management, "vram_aligned_size", lambda tensors: 8)
    monkeypatch.setattr(pinned_memory.comfy_aimdo.torch, "hostbuf_to_tensor", lambda hostbuf: FakeHostTensor())
    yield args
    pinned_memory.reset_pin_telemetry()


def make_pin_state():
    return {
        "weights": (FakeHostbuf(), [], [-1], [0], [0], {}),
        "patches": (FakeHostbuf(), [], [-1], [0], [0], {}),
    }


def test_pin_memory_records_created(pin_env):
    module = FakeModule(make_pin_state())

    assert pinned_memory.pin_memory(module, size=8) is True

    assert pinned_memory.get_pin_telemetry_snapshot()["pin_created"] == 1


def test_get_pin_records_reuse(pin_env):
    module = FakeModule(make_pin_state())
    pinned_memory.pin_memory(module, size=8)

    assert pinned_memory.get_pin(module) is module._pin

    assert pinned_memory.get_pin_telemetry_snapshot()["pin_reused"] == 1


def test_steal_records_from_and_to(pin_env, monkeypatch):
    pin_state = make_pin_state()
    victim = FakeModule(pin_state)
    receiver = FakeModule(pin_state)
    victim._pin_balancer_priority = 0
    receiver._pin_balancer_priority = 1
    pinned_memory.pin_memory(victim, size=8)
    monkeypatch.setattr(pinned_memory.comfy.model_management, "ensure_pin_budget", lambda size: False)

    assert pinned_memory.pin_memory(receiver, size=8) is True

    stats = pinned_memory.get_pin_telemetry_snapshot()
    assert stats["pin_stolen_from"] == 1
    assert stats["pin_stolen_to"] == 1
    assert not hasattr(victim, "_pin")
    assert hasattr(receiver, "_pin")


def test_register_failure_records_failure(pin_env, monkeypatch):
    module = FakeModule(make_pin_state())
    module._pin = FakePin(8)
    module._pin_registered = False
    module._pin_stack_index = 0
    monkeypatch.setattr(
        pinned_memory.torch.cuda,
        "cudart",
        lambda: SimpleNamespace(cudaHostRegister=lambda ptr, size, flags: 1),
    )

    assert pinned_memory.get_pin(module) is module._pin

    assert pinned_memory.get_pin_telemetry_snapshot()["register_failed"] == 1


def test_short_lifetimes_suppress_family(pin_env):
    for _ in range(4):
        module = FakeModule(make_pin_state())
        pinned_memory.PIN_TELEMETRY.created(module, "weights", 8)
        pinned_memory.close_pin_lifetime(module)

    stats = pinned_memory.get_pin_telemetry_snapshot()
    assert stats["suppressed"] == 1
    assert stats["pin_churn_family_count"] == 1


def test_suppressed_family_skips_hostbuf_extend(pin_env):
    for _ in range(4):
        module = FakeModule(make_pin_state())
        pinned_memory.PIN_TELEMETRY.created(module, "weights", 8)
        pinned_memory.close_pin_lifetime(module)
    pin_state = make_pin_state()
    module = FakeModule(pin_state)
    hostbuf = pin_state["weights"][0]

    assert pinned_memory.pin_memory(module, size=8) is None

    assert hostbuf.extended is False
    assert not hasattr(module, "_pin")
