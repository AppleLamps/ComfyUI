import asyncio
from types import SimpleNamespace

import nodes

from comfy_execution.caching import BasicCache, CacheKeySetID, HierarchicalCache, LRUCache, NullCache, RAMPressureCache
from comfy_execution.graph import DynamicPrompt, ExecutionList, MemoryAwareExecutionList, estimate_output_memory_bytes


class FakeTensor:
    def __init__(self, numel):
        self._numel = numel
        self.device = SimpleNamespace(type="cpu")

    def numel(self):
        return self._numel

    def element_size(self):
        return 4


class SourceNode:
    FUNCTION = "run"
    RETURN_TYPES = ("ANY",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def run(self):
        return ()


class ConsumerNode:
    FUNCTION = "run"
    RETURN_TYPES = ("ANY",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"x": ("ANY",)}}

    def run(self, x):
        return (x,)


class OutputNode(ConsumerNode):
    OUTPUT_NODE = True


class IntermediateOutputNode(ConsumerNode):
    HAS_INTERMEDIATE_OUTPUT = True


def _install_test_nodes(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "SourceNode", SourceNode)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "ConsumerNode", ConsumerNode)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "OutputNode", OutputNode)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "IntermediateOutputNode", IntermediateOutputNode)


async def _init_cache(cache, prompt):
    await cache.set_prompt(DynamicPrompt(prompt), prompt.keys(), None)
    return cache


def _entry(size, ui=None):
    return SimpleNamespace(outputs=[FakeTensor(size)], ui=ui)


def _stage(execution_list):
    return asyncio.run(execution_list.stage_node_execution())[0]


def test_estimate_output_memory_bytes_recurses_through_outputs():
    value = SimpleNamespace(outputs=[FakeTensor(3), {"nested": [FakeTensor(2)]}], ui=None)

    assert estimate_output_memory_bytes(value) == 20


def test_memory_aware_pick_chooses_largest_releasable_input(monkeypatch):
    _install_test_nodes(monkeypatch)
    prompt = {
        "big": {"class_type": "SourceNode", "inputs": {}},
        "small": {"class_type": "SourceNode", "inputs": {}},
        "consume_small": {"class_type": "ConsumerNode", "inputs": {"x": ["small", 0]}},
        "consume_big": {"class_type": "ConsumerNode", "inputs": {"x": ["big", 0]}},
    }
    cache = asyncio.run(_init_cache(BasicCache(CacheKeySetID), prompt))
    cache.set_local("big", _entry(64))
    cache.set_local("small", _entry(1))

    execution_list = MemoryAwareExecutionList(DynamicPrompt(prompt), cache)
    execution_list.add_node("consume_small")
    execution_list.add_node("consume_big")

    assert _stage(execution_list) == "consume_big"


def test_equal_memory_scores_use_ux_friendly_tie_breaker(monkeypatch):
    _install_test_nodes(monkeypatch)
    prompt = {
        "source": {"class_type": "SourceNode", "inputs": {}},
        "normal": {"class_type": "ConsumerNode", "inputs": {"x": ["source", 0]}},
        "preview": {"class_type": "OutputNode", "inputs": {"x": ["source", 0]}},
    }
    cache = asyncio.run(_init_cache(BasicCache(CacheKeySetID), prompt))
    cache.set_local("source", _entry(8))

    execution_list = MemoryAwareExecutionList(DynamicPrompt(prompt), cache)
    execution_list.add_node("normal")
    execution_list.add_node("preview")

    assert _stage(execution_list) == "preview"


def test_normal_execution_list_keeps_current_order(monkeypatch):
    _install_test_nodes(monkeypatch)
    prompt = {
        "big": {"class_type": "SourceNode", "inputs": {}},
        "small": {"class_type": "SourceNode", "inputs": {}},
        "consume_small": {"class_type": "ConsumerNode", "inputs": {"x": ["small", 0]}},
        "consume_big": {"class_type": "ConsumerNode", "inputs": {"x": ["big", 0]}},
    }
    cache = asyncio.run(_init_cache(BasicCache(CacheKeySetID), prompt))
    cache.set_local("big", _entry(64))
    cache.set_local("small", _entry(1))

    execution_list = ExecutionList(DynamicPrompt(prompt), cache)
    execution_list.add_node("consume_small")
    execution_list.add_node("consume_big")

    assert _stage(execution_list) == "consume_small"


def test_dynamic_strong_links_update_counts_and_drop_after_last_consumer(monkeypatch):
    _install_test_nodes(monkeypatch)
    prompt = {
        "source": {"class_type": "SourceNode", "inputs": {}},
        "consumer_a": {"class_type": "ConsumerNode", "inputs": {}},
        "consumer_b": {"class_type": "ConsumerNode", "inputs": {}},
    }
    cache = asyncio.run(_init_cache(BasicCache(CacheKeySetID), prompt))
    cache.set_local("source", _entry(8))

    execution_list = MemoryAwareExecutionList(DynamicPrompt(prompt), cache)
    execution_list.add_node("consumer_a")
    execution_list.add_node("consumer_b")
    execution_list.add_strong_link("source", 0, "consumer_a")
    execution_list.add_strong_link("source", 0, "consumer_b")

    execution_list.staged_node_id = "consumer_a"
    assert execution_list.complete_node_execution() == []
    assert cache.get_local("source") is not None

    execution_list.staged_node_id = "consumer_b"
    assert execution_list.complete_node_execution() == ["source"]
    assert cache.get_local("source") is None


def test_release_preserves_final_ui_and_intermediate_outputs(monkeypatch):
    _install_test_nodes(monkeypatch)
    prompt = {
        "final": {"class_type": "SourceNode", "inputs": {}},
        "ui_source": {"class_type": "SourceNode", "inputs": {}},
        "intermediate": {"class_type": "IntermediateOutputNode", "inputs": {"x": ["final", 0]}},
        "consumer_final": {"class_type": "ConsumerNode", "inputs": {"x": ["final", 0]}},
        "consumer_ui": {"class_type": "ConsumerNode", "inputs": {"x": ["ui_source", 0]}},
        "consumer_intermediate": {"class_type": "ConsumerNode", "inputs": {"x": ["intermediate", 0]}},
    }
    cache = asyncio.run(_init_cache(BasicCache(CacheKeySetID), prompt))
    cache.set_local("final", _entry(8))
    cache.set_local("ui_source", _entry(8, ui={"output": []}))
    cache.set_local("intermediate", _entry(8))

    execution_list = MemoryAwareExecutionList(DynamicPrompt(prompt), cache, preserve_node_ids={"final"})
    for node_id in ("consumer_final", "consumer_ui", "consumer_intermediate"):
        execution_list.add_node(node_id)
        execution_list.staged_node_id = node_id
        assert execution_list.complete_node_execution() == []

    assert cache.get_local("final") is not None
    assert cache.get_local("ui_source") is not None
    assert cache.get_local("intermediate") is not None


def test_delete_local_removes_basic_hierarchical_lru_and_ram_cache_entries(monkeypatch):
    _install_test_nodes(monkeypatch)
    prompt = {"node": {"class_type": "SourceNode", "inputs": {}}}

    for cache in (
        BasicCache(CacheKeySetID),
        HierarchicalCache(CacheKeySetID),
        LRUCache(CacheKeySetID),
        RAMPressureCache(CacheKeySetID),
    ):
        cache = asyncio.run(_init_cache(cache, prompt))
        cache.set_local("node", _entry(1))
        cache_key = cache.cache_key_set.get_data_key("node")

        assert cache.delete_local("node") is True
        assert cache.get_local("node") is None
        if hasattr(cache, "used_generation"):
            assert cache_key not in cache.used_generation
        if hasattr(cache, "timestamps"):
            assert cache_key not in cache.timestamps
        if hasattr(cache, "children"):
            assert cache_key not in cache.children


def test_null_cache_delete_local_is_noop():
    assert NullCache().delete_local("node") is False
