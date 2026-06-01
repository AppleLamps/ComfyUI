import json
from types import SimpleNamespace

import pytest

import comfy.model_prefetch as model_prefetch


class FakeTensor:
    nbytes = 1


class FakeLeaf:
    def __init__(self, name):
        self.name = name
        self._v = object()
        self.weight = FakeTensor()
        self.bias = None


class FakeBlock:
    def __init__(self, name):
        self.name = name
        self.leaf = FakeLeaf(name)

    def modules(self):
        return [self, self.leaf]


class FakeEvent:
    def __init__(self, ready):
        self._ready = ready

    def query(self):
        return self._ready


class FakeStream:
    def __init__(self, name):
        self.name = name
        self.waits = []

    def wait_stream(self, stream):
        self.waits.append(stream)


@pytest.fixture
def fake_prefetch_env(monkeypatch):
    blocks = [FakeBlock(f"block{i}") for i in range(4)]
    casted = []
    synced = []
    pin_stats = {
        "pin_stolen_from": 0,
        "pin_stolen_to": 0,
        "pin_suppressed": 0,
        "pin_churn_family_count": 0,
    }

    args = SimpleNamespace(
        fast_disk=False,
        dynamic_vbar_prefetch_depth="current",
        dynamic_vbar_prefetch_stats=None,
        dynamic_vbar_prefetch_vram_floor_mb=1,
    )

    monkeypatch.setattr(model_prefetch.comfy.model_management, "args", args)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "NUM_STREAMS", 1)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "is_device_cuda", lambda device: False)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "ensure_pin_registerable", lambda size: True)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "get_free_memory", lambda device: 1024 * 1024 * 1024)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "minimum_inference_memory", lambda: 1024 * 1024)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "get_dynamic_vbar_prefetch_pin_register_failed", lambda: 0)
    monkeypatch.setattr(model_prefetch.comfy.model_management, "current_stream", lambda device: FakeStream("current"))
    monkeypatch.setattr(model_prefetch.comfy.model_management, "sync_stream", lambda device, stream: synced.append(stream))
    monkeypatch.setattr(model_prefetch.comfy.pinned_memory, "get_pin_telemetry_snapshot", lambda: dict(pin_stats))
    monkeypatch.setattr(model_prefetch.comfy.memory_management, "vram_aligned_size", lambda tensors: 1)
    monkeypatch.setattr(model_prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda v: None)

    def fake_cast(comfy_modules, dtype, device, bias_dtype, non_blocking):
        casted.append([module.name for module in comfy_modules])
        for module in comfy_modules:
            module._prefetch = {
                "signature": None,
                "resident": False,
            }
        return FakeStream(f"stream{len(casted)}")

    monkeypatch.setattr(model_prefetch.comfy.ops, "cast_modules_with_vbar", fake_cast)
    model_prefetch.PREFETCH_QUEUES = []
    return SimpleNamespace(blocks=blocks, casted=casted, synced=synced, args=args, pin_stats=pin_stats)


def test_current_mode_preserves_existing_queue_order(fake_prefetch_env):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "current"

    queue = model_prefetch.make_prefetch_queue(env.blocks[:2], "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[1])

    assert env.casted == [["block0"], ["block1"]]


def test_depth_zero_disables_prefetch(fake_prefetch_env):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "0"

    queue = model_prefetch.make_prefetch_queue(env.blocks, "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])

    assert queue is None
    assert env.casted == []


def test_depth_one_prefetches_next_block(fake_prefetch_env):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "1"

    queue = model_prefetch.make_prefetch_queue(env.blocks[:3], "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])

    assert env.casted == [["block1"]]
    assert not hasattr(env.blocks[0].leaf, "_prefetch")
    assert hasattr(env.blocks[1].leaf, "_prefetch")

    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[1])
    assert hasattr(env.blocks[1].leaf, "_prefetch")


def test_depth_two_discards_stale_prefetch(fake_prefetch_env):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "2"

    queue = model_prefetch.make_prefetch_queue(env.blocks[:3], "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[2])

    assert env.casted == [["block1"], ["block2"]]
    assert queue.stats["prefetch_discarded"] == 1
    assert not hasattr(env.blocks[1].leaf, "_prefetch")
    assert hasattr(env.blocks[2].leaf, "_prefetch")


def test_adaptive_increases_depth_on_late_prefetch(fake_prefetch_env, monkeypatch):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "adaptive"
    monkeypatch.setattr(model_prefetch.AdaptivePrefetchQueue, "_record_event", lambda self, stream: FakeEvent(False))

    queue = model_prefetch.make_prefetch_queue(env.blocks[:3], "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[1])

    assert queue.depth == 2
    assert queue.stats["prefetch_consumed_late"] == 1


def test_adaptive_decreases_depth_on_vram_pressure(fake_prefetch_env, monkeypatch):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "adaptive"
    monkeypatch.setattr(model_prefetch.comfy.model_management, "get_free_memory", lambda device: 1)
    monkeypatch.setattr(model_prefetch.AdaptivePrefetchQueue, "_record_event", lambda self, stream: FakeEvent(True))

    queue = model_prefetch.make_prefetch_queue(env.blocks[:3], "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[1])

    assert queue.depth == 0


def test_adaptive_decreases_depth_on_pin_churn(fake_prefetch_env, monkeypatch):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "adaptive"
    monkeypatch.setattr(model_prefetch.AdaptivePrefetchQueue, "_record_event", lambda self, stream: FakeEvent(True))

    queue = model_prefetch.make_prefetch_queue(env.blocks[:3], "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])
    env.pin_stats["pin_stolen_from"] = 1
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[1])

    assert queue.depth == 0
    assert queue.stats["pin_stolen_from"] == 1


def test_adaptive_stats_include_pin_churn_fields(fake_prefetch_env, tmp_path):
    env = fake_prefetch_env
    env.args.dynamic_vbar_prefetch_depth = "adaptive"
    env.args.dynamic_vbar_prefetch_stats = str(tmp_path / "prefetch.jsonl")

    queue = model_prefetch.make_prefetch_queue(env.blocks[:2], "cuda", {"prefetch_dynamic_vbars": True})
    model_prefetch.prefetch_queue_pop(queue, "cuda", env.blocks[0])
    model_prefetch.prefetch_queue_pop(queue, "cuda", None)

    data = json.loads((tmp_path / "prefetch.jsonl").read_text(encoding="utf-8"))
    assert "pin_stolen_from" in data["stats"]
    assert "pin_stolen_to" in data["stats"]
    assert "pin_suppressed" in data["stats"]
    assert "pin_churn_family_count" in data["stats"]
