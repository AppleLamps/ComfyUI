import asyncio
import json
from types import SimpleNamespace

import nodes

from execution import CacheEntry, CacheSet, CacheType
from comfy_execution.caching import CacheKeySetID, DemotedTensor, DemotingVRAMCache
from comfy_execution.graph import DynamicPrompt
from comfy.cli_args import args


class FakeTensor:
    def __init__(self, elements, device_type="cuda", dtype="float32", shape=None):
        self.elements = elements
        self.device = SimpleNamespace(type=device_type)
        self.dtype = dtype
        self.shape = shape or (elements,)

    def numel(self):
        return self.elements

    def element_size(self):
        return 4

    def detach(self):
        return self

    def to(self, device=None, dtype=None, non_blocking=False):
        if isinstance(device, str):
            device_type = device
        elif device is None:
            device_type = self.device.type
        else:
            device_type = device.type
        return FakeTensor(self.elements, device_type=device_type, dtype=dtype or self.dtype, shape=self.shape)


class SourceNode:
    FUNCTION = "run"
    RETURN_TYPES = ("ANY",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def run(self):
        return ()


class OutputNode(SourceNode):
    OUTPUT_NODE = True


def _install_test_nodes(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "SourceNode", SourceNode)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "OutputNode", OutputNode)


def _make_prompt(class_type="SourceNode"):
    return {"node": {"class_type": class_type, "inputs": {}}}


def _make_cache(monkeypatch, prompt=None, min_tensor_mb=0.0001, stats_path=None):
    _install_test_nodes(monkeypatch)
    prompt = prompt or _make_prompt()
    cache = DemotingVRAMCache(CacheKeySetID, vram_floor_mb=1024, min_tensor_mb=min_tensor_mb, stats_path=stats_path)
    asyncio.run(cache.set_prompt(DynamicPrompt(prompt), prompt.keys(), None))
    cache.configure_demotion(DynamicPrompt(prompt), preserve_node_ids=[])
    monkeypatch.setattr(cache, "_is_cuda_tensor", lambda value: isinstance(value, FakeTensor) and value.device.type == "cuda")
    monkeypatch.setattr(cache, "_get_free_memory", lambda device: 1)
    monkeypatch.setattr(cache, "_device_supports_non_blocking", lambda device: True)
    return cache


def test_demotes_nested_cuda_tensors_and_preserves_structure(monkeypatch):
    cache = _make_cache(monkeypatch)
    cache.set_local("node", CacheEntry(ui=None, outputs=[{"samples": [FakeTensor(1024), "keep"]}]))

    cache.demote_vram()
    cached = cache.cache[cache.cache_key_set.get_data_key("node")]

    assert isinstance(cached.outputs[0]["samples"][0], DemotedTensor)
    assert cached.outputs[0]["samples"][1] == "keep"
    assert cache.stats["demoted_entries"] == 1
    assert cache.stats["cuda_bytes_demoted"] == 4096


def test_restores_demoted_tensors_on_cache_hit(monkeypatch):
    cache = _make_cache(monkeypatch)
    cache.set_local("node", CacheEntry(ui=None, outputs=[[FakeTensor(1024)]]))
    cache.demote_vram()

    assert cache.has_local("node") is True
    cached = cache.cache[cache.cache_key_set.get_data_key("node")]
    assert isinstance(cached.outputs[0][0], DemotedTensor)

    restored = asyncio.run(cache.get("node"))

    assert isinstance(restored.outputs[0][0], FakeTensor)
    assert restored.outputs[0][0].device.type == "cuda"
    assert cache.stats["cache_hits_demoted"] == 1
    assert cache.stats["cuda_bytes_restored"] == 4096
    assert cache.stats["avg_restore_ms"] >= 0.0


def test_skips_tiny_tensors_ui_entries_output_nodes_and_final_outputs(monkeypatch):
    prompt = {
        "small": {"class_type": "SourceNode", "inputs": {}},
        "ui": {"class_type": "SourceNode", "inputs": {}},
        "output": {"class_type": "OutputNode", "inputs": {}},
        "final": {"class_type": "SourceNode", "inputs": {}},
    }
    cache = _make_cache(monkeypatch, prompt=prompt, min_tensor_mb=1)
    cache.configure_demotion(DynamicPrompt(prompt), preserve_node_ids=["final"])
    for node_id in prompt:
        cache.set_local(node_id, CacheEntry(ui=None, outputs=[FakeTensor(1024)]))
    cache.set_local("ui", CacheEntry(ui={"output": []}, outputs=[FakeTensor(1024 * 1024)]))

    cache.demote_vram()

    for node_id in prompt:
        cached = cache.cache[cache.cache_key_set.get_data_key(node_id)]
        assert isinstance(cached.outputs[0], FakeTensor)
    assert cache.stats["demoted_entries"] == 0
    assert cache.stats["demote_skipped_small"] == 1


def test_skips_live_entries(monkeypatch):
    cache = _make_cache(monkeypatch)
    cache.set_local("node", CacheEntry(ui=None, outputs=[FakeTensor(1024)]))

    cache.demote_vram(execution_list=SimpleNamespace(live_input_consumers={"node": 1}))

    cached = cache.cache[cache.cache_key_set.get_data_key("node")]
    assert isinstance(cached.outputs[0], FakeTensor)
    assert cache.stats["demote_skipped_live"] == 1


def test_delete_local_removes_demoted_entry(monkeypatch):
    cache = _make_cache(monkeypatch)
    cache.set_local("node", CacheEntry(ui=None, outputs=[FakeTensor(1024)]))
    cache.demote_vram()

    assert cache.delete_local("node") is True
    assert cache.get_local("node") is None


def test_flush_demote_stats_writes_jsonl(monkeypatch, tmp_path):
    stats_path = tmp_path / "demote.jsonl"
    cache = _make_cache(monkeypatch, stats_path=str(stats_path))
    cache.set_local("node", CacheEntry(ui=None, outputs=[FakeTensor(1024)]))
    cache.demote_vram()

    cache.flush_demote_stats()

    line = stats_path.read_text(encoding="utf-8").strip()
    data = json.loads(line)
    assert data["stats"]["demoted_entries"] == 1
    assert "avg_restore_ms" in data["stats"]


def test_cache_type_and_cli_args_are_available():
    cache_set = CacheSet(
        cache_type=CacheType.VRAM_DEMOTE,
        cache_args={
            "vram_demote_floor_mb": 1,
            "vram_demote_min_tensor_mb": 1,
            "vram_demote_stats": None,
        },
    )

    assert isinstance(cache_set.outputs, DemotingVRAMCache)
    assert hasattr(args, "cache_vram_demote")
    assert hasattr(args, "cache_vram_demote_floor_mb")
    assert hasattr(args, "cache_vram_demote_min_tensor_mb")
    assert hasattr(args, "cache_vram_demote_stats")
