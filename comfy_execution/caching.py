import asyncio
import bisect
import itertools
import json
import os
import psutil
import time
import torch
from typing import Sequence, Mapping, Dict
from comfy.model_patcher import ModelPatcher
from comfy_execution.graph import DynamicPrompt
from abc import ABC, abstractmethod

import nodes

from comfy_execution.graph_utils import is_link

NODE_CLASS_CONTAINS_UNIQUE_ID: Dict[str, bool] = {}


def include_unique_id_in_input(class_type: str) -> bool:
    if class_type in NODE_CLASS_CONTAINS_UNIQUE_ID:
        return NODE_CLASS_CONTAINS_UNIQUE_ID[class_type]
    class_def = nodes.NODE_CLASS_MAPPINGS[class_type]
    NODE_CLASS_CONTAINS_UNIQUE_ID[class_type] = "UNIQUE_ID" in class_def.INPUT_TYPES().get("hidden", {}).values()
    return NODE_CLASS_CONTAINS_UNIQUE_ID[class_type]

class CacheKeySet(ABC):
    def __init__(self, dynprompt, node_ids, is_changed_cache):
        self.keys = {}
        self.subcache_keys = {}

    @abstractmethod
    async def add_keys(self, node_ids):
        raise NotImplementedError()

    def all_node_ids(self):
        return set(self.keys.keys())

    def get_used_keys(self):
        return self.keys.values()

    def get_used_subcache_keys(self):
        return self.subcache_keys.values()

    def get_data_key(self, node_id):
        return self.keys.get(node_id, None)

    def get_subcache_key(self, node_id):
        return self.subcache_keys.get(node_id, None)

class Unhashable:
    def __init__(self):
        self.value = float("NaN")

def to_hashable(obj):
    # So that we don't infinitely recurse since frozenset and tuples
    # are Sequences.
    if isinstance(obj, (int, float, str, bool, bytes, type(None))):
        return obj
    elif isinstance(obj, Mapping):
        return frozenset([(to_hashable(k), to_hashable(v)) for k, v in sorted(obj.items())])
    elif isinstance(obj, Sequence):
        return frozenset(zip(itertools.count(), [to_hashable(i) for i in obj]))
    else:
        # TODO - Support other objects like tensors?
        return Unhashable()

class CacheKeySetID(CacheKeySet):
    def __init__(self, dynprompt, node_ids, is_changed_cache):
        super().__init__(dynprompt, node_ids, is_changed_cache)
        self.dynprompt = dynprompt

    async def add_keys(self, node_ids):
        for node_id in node_ids:
            if node_id in self.keys:
                continue
            if not self.dynprompt.has_node(node_id):
                continue
            node = self.dynprompt.get_node(node_id)
            self.keys[node_id] = (node_id, node["class_type"])
            self.subcache_keys[node_id] = (node_id, node["class_type"])

class CacheKeySetInputSignature(CacheKeySet):
    def __init__(self, dynprompt, node_ids, is_changed_cache):
        super().__init__(dynprompt, node_ids, is_changed_cache)
        self.dynprompt = dynprompt
        self.is_changed_cache = is_changed_cache

    def include_node_id_in_input(self) -> bool:
        return False

    async def add_keys(self, node_ids):
        for node_id in node_ids:
            if node_id in self.keys:
                continue
            if not self.dynprompt.has_node(node_id):
                continue
            node = self.dynprompt.get_node(node_id)
            self.keys[node_id] = await self.get_node_signature(self.dynprompt, node_id)
            self.subcache_keys[node_id] = (node_id, node["class_type"])

    async def get_node_signature(self, dynprompt, node_id):
        signature = []
        ancestors, order_mapping = self.get_ordered_ancestry(dynprompt, node_id)
        signature.append(await self.get_immediate_node_signature(dynprompt, node_id, order_mapping))
        for ancestor_id in ancestors:
            signature.append(await self.get_immediate_node_signature(dynprompt, ancestor_id, order_mapping))
        return to_hashable(signature)

    async def get_immediate_node_signature(self, dynprompt, node_id, ancestor_order_mapping):
        if not dynprompt.has_node(node_id):
            # This node doesn't exist -- we can't cache it.
            return [float("NaN")]
        node = dynprompt.get_node(node_id)
        class_type = node["class_type"]
        class_def = nodes.NODE_CLASS_MAPPINGS[class_type]
        signature = [class_type, await self.is_changed_cache.get(node_id)]
        if self.include_node_id_in_input() or (hasattr(class_def, "NOT_IDEMPOTENT") and class_def.NOT_IDEMPOTENT) or include_unique_id_in_input(class_type):
            signature.append(node_id)
        inputs = node["inputs"]
        for key in sorted(inputs.keys()):
            if is_link(inputs[key]):
                (ancestor_id, ancestor_socket) = inputs[key]
                ancestor_index = ancestor_order_mapping[ancestor_id]
                signature.append((key,("ANCESTOR", ancestor_index, ancestor_socket)))
            else:
                signature.append((key, inputs[key]))
        return signature

    # This function returns a list of all ancestors of the given node. The order of the list is
    # deterministic based on which specific inputs the ancestor is connected by.
    def get_ordered_ancestry(self, dynprompt, node_id):
        ancestors = []
        order_mapping = {}
        self.get_ordered_ancestry_internal(dynprompt, node_id, ancestors, order_mapping)
        return ancestors, order_mapping

    def get_ordered_ancestry_internal(self, dynprompt, node_id, ancestors, order_mapping):
        if not dynprompt.has_node(node_id):
            return
        inputs = dynprompt.get_node(node_id)["inputs"]
        input_keys = sorted(inputs.keys())
        for key in input_keys:
            if is_link(inputs[key]):
                ancestor_id = inputs[key][0]
                if ancestor_id not in order_mapping:
                    ancestors.append(ancestor_id)
                    order_mapping[ancestor_id] = len(ancestors) - 1
                    self.get_ordered_ancestry_internal(dynprompt, ancestor_id, ancestors, order_mapping)

class BasicCache:
    def __init__(self, key_class, enable_providers=False):
        self.key_class = key_class
        self.initialized = False
        self.enable_providers = enable_providers
        self.dynprompt: DynamicPrompt
        self.cache_key_set: CacheKeySet
        self.cache = {}
        self.subcaches = {}
        self._pending_store_tasks: set = set()

    async def set_prompt(self, dynprompt, node_ids, is_changed_cache):
        self.dynprompt = dynprompt
        self.cache_key_set = self.key_class(dynprompt, node_ids, is_changed_cache)
        await self.cache_key_set.add_keys(node_ids)
        self.is_changed_cache = is_changed_cache
        self.initialized = True

    def all_node_ids(self):
        assert self.initialized
        node_ids = self.cache_key_set.all_node_ids()
        for subcache in self.subcaches.values():
            node_ids = node_ids.union(subcache.all_node_ids())
        return node_ids

    def _clean_cache(self):
        preserve_keys = set(self.cache_key_set.get_used_keys())
        to_remove = []
        for key in self.cache:
            if key not in preserve_keys:
                to_remove.append(key)
        for key in to_remove:
            del self.cache[key]

    def _clean_subcaches(self):
        preserve_subcaches = set(self.cache_key_set.get_used_subcache_keys())

        to_remove = []
        for key in self.subcaches:
            if key not in preserve_subcaches:
                to_remove.append(key)
        for key in to_remove:
            del self.subcaches[key]

    def clean_unused(self):
        assert self.initialized
        self._clean_cache()
        self._clean_subcaches()

    def poll(self, **kwargs):
        pass

    def get_local(self, node_id):
        if not self.initialized:
            return None
        cache_key = self.cache_key_set.get_data_key(node_id)
        if cache_key in self.cache:
            return self.cache[cache_key]
        return None

    def has_local(self, node_id):
        if not self.initialized:
            return False
        cache_key = self.cache_key_set.get_data_key(node_id)
        return cache_key in self.cache

    def set_local(self, node_id, value):
        assert self.initialized
        cache_key = self.cache_key_set.get_data_key(node_id)
        self.cache[cache_key] = value

    def _delete_cache_key(self, cache_key):
        if cache_key in self.cache:
            del self.cache[cache_key]
            return True
        return False

    def delete_local(self, node_id):
        if not self.initialized:
            return False
        cache_key = self.cache_key_set.get_data_key(node_id)
        if cache_key is None:
            return False
        return self._delete_cache_key(cache_key)

    async def _set_immediate(self, node_id, value):
        assert self.initialized
        cache_key = self.cache_key_set.get_data_key(node_id)
        self.cache[cache_key] = value

        await self._notify_providers_store(node_id, cache_key, value)

    async def _get_immediate(self, node_id):
        if not self.initialized:
            return None
        cache_key = self.cache_key_set.get_data_key(node_id)

        if cache_key in self.cache:
            return self.cache[cache_key]

        external_result = await self._check_providers_lookup(node_id, cache_key)
        if external_result is not None:
            self.cache[cache_key] = external_result
            return external_result

        return None

    async def _notify_providers_store(self, node_id, cache_key, value):
        from comfy_execution.cache_provider import (
            _has_cache_providers, _get_cache_providers,
            CacheValue, _contains_self_unequal, _logger
        )

        if not self.enable_providers:
            return
        if not _has_cache_providers():
            return
        if not self._is_external_cacheable_value(value):
            return
        if _contains_self_unequal(cache_key):
            return

        context = self._build_context(node_id, cache_key)
        if context is None:
            return
        cache_value = CacheValue(outputs=value.outputs, ui=value.ui)

        for provider in _get_cache_providers():
            try:
                if provider.should_cache(context, cache_value):
                    task = asyncio.create_task(self._safe_provider_store(provider, context, cache_value))
                    self._pending_store_tasks.add(task)
                    task.add_done_callback(self._pending_store_tasks.discard)
            except Exception as e:
                _logger.warning(f"Cache provider {provider.__class__.__name__} error on store: {e}")

    @staticmethod
    async def _safe_provider_store(provider, context, cache_value):
        from comfy_execution.cache_provider import _logger
        try:
            await provider.on_store(context, cache_value)
        except Exception as e:
            _logger.warning(f"Cache provider {provider.__class__.__name__} async store error: {e}")

    async def _check_providers_lookup(self, node_id, cache_key):
        from comfy_execution.cache_provider import (
            _has_cache_providers, _get_cache_providers,
            CacheValue, _contains_self_unequal, _logger
        )

        if not self.enable_providers:
            return None
        if not _has_cache_providers():
            return None
        if _contains_self_unequal(cache_key):
            return None

        context = self._build_context(node_id, cache_key)
        if context is None:
            return None

        for provider in _get_cache_providers():
            try:
                if not provider.should_cache(context):
                    continue
                result = await provider.on_lookup(context)
                if result is not None:
                    if not isinstance(result, CacheValue):
                        _logger.warning(f"Provider {provider.__class__.__name__} returned invalid type")
                        continue
                    if not isinstance(result.outputs, (list, tuple)):
                        _logger.warning(f"Provider {provider.__class__.__name__} returned invalid outputs")
                        continue
                    from execution import CacheEntry
                    return CacheEntry(ui=result.ui, outputs=list(result.outputs))
            except Exception as e:
                _logger.warning(f"Cache provider {provider.__class__.__name__} error on lookup: {e}")

        return None

    def _is_external_cacheable_value(self, value):
        return hasattr(value, 'outputs') and hasattr(value, 'ui')

    def _get_class_type(self, node_id):
        if not self.initialized or not self.dynprompt:
            return ''
        try:
            return self.dynprompt.get_node(node_id).get('class_type', '')
        except Exception:
            return ''

    def _build_context(self, node_id, cache_key):
        from comfy_execution.cache_provider import CacheContext, _serialize_cache_key, _logger
        try:
            cache_key_hash = _serialize_cache_key(cache_key)
            if cache_key_hash is None:
                return None
            return CacheContext(
                node_id=node_id,
                class_type=self._get_class_type(node_id),
                cache_key_hash=cache_key_hash,
            )
        except Exception as e:
            _logger.warning(f"Failed to build cache context for node {node_id}: {e}")
            return None

    async def _ensure_subcache(self, node_id, children_ids):
        subcache_key = self.cache_key_set.get_subcache_key(node_id)
        subcache = self.subcaches.get(subcache_key, None)
        if subcache is None:
            subcache = BasicCache(self.key_class)
            self.subcaches[subcache_key] = subcache
        await subcache.set_prompt(self.dynprompt, children_ids, self.is_changed_cache)
        return subcache

    def _get_subcache(self, node_id):
        assert self.initialized
        subcache_key = self.cache_key_set.get_subcache_key(node_id)
        if subcache_key in self.subcaches:
            return self.subcaches[subcache_key]
        else:
            return None

    def recursive_debug_dump(self):
        result = []
        for key in self.cache:
            result.append({"key": key, "value": self.cache[key]})
        for key in self.subcaches:
            result.append({"subcache_key": key, "subcache": self.subcaches[key].recursive_debug_dump()})
        return result

class HierarchicalCache(BasicCache):
    def __init__(self, key_class, enable_providers=False):
        super().__init__(key_class, enable_providers=enable_providers)

    def _get_cache_for(self, node_id):
        assert self.dynprompt is not None
        parent_id = self.dynprompt.get_parent_node_id(node_id)
        if parent_id is None:
            return self

        hierarchy = []
        while parent_id is not None:
            hierarchy.append(parent_id)
            parent_id = self.dynprompt.get_parent_node_id(parent_id)

        cache = self
        for parent_id in reversed(hierarchy):
            cache = cache._get_subcache(parent_id)
            if cache is None:
                return None
        return cache

    async def get(self, node_id):
        cache = self._get_cache_for(node_id)
        if cache is None:
            return None
        return await cache._get_immediate(node_id)

    def get_local(self, node_id):
        cache = self._get_cache_for(node_id)
        if cache is None:
            return None
        return BasicCache.get_local(cache, node_id)

    def has_local(self, node_id):
        cache = self._get_cache_for(node_id)
        if cache is None:
            return False
        return BasicCache.has_local(cache, node_id)

    async def set(self, node_id, value):
        cache = self._get_cache_for(node_id)
        assert cache is not None
        await cache._set_immediate(node_id, value)

    def set_local(self, node_id, value):
        cache = self._get_cache_for(node_id)
        assert cache is not None
        BasicCache.set_local(cache, node_id, value)

    def delete_local(self, node_id):
        cache = self._get_cache_for(node_id)
        if cache is None:
            return False
        return BasicCache.delete_local(cache, node_id)

    async def ensure_subcache_for(self, node_id, children_ids):
        cache = self._get_cache_for(node_id)
        assert cache is not None
        return await cache._ensure_subcache(node_id, children_ids)

class NullCache:

    async def set_prompt(self, dynprompt, node_ids, is_changed_cache):
        pass

    def all_node_ids(self):
        return []

    def clean_unused(self):
        pass

    def poll(self, **kwargs):
        pass

    async def get(self, node_id):
        return None

    def get_local(self, node_id):
        return None

    def has_local(self, node_id):
        return False

    async def set(self, node_id, value):
        pass

    def set_local(self, node_id, value):
        pass

    def delete_local(self, node_id):
        return False

    async def ensure_subcache_for(self, node_id, children_ids):
        return self

class LRUCache(BasicCache):
    def __init__(self, key_class, max_size=100, enable_providers=False):
        super().__init__(key_class, enable_providers=enable_providers)
        self.max_size = max_size
        self.min_generation = 0
        self.generation = 0
        self.used_generation = {}
        self.children = {}

    async def set_prompt(self, dynprompt, node_ids, is_changed_cache):
        await super().set_prompt(dynprompt, node_ids, is_changed_cache)
        self.generation += 1
        for node_id in node_ids:
            self._mark_used(node_id)

    def clean_unused(self):
        while len(self.cache) > self.max_size and self.min_generation < self.generation:
            self.min_generation += 1
            to_remove = [key for key in self.cache if self.used_generation[key] < self.min_generation]
            for key in to_remove:
                del self.cache[key]
                del self.used_generation[key]
                if key in self.children:
                    del self.children[key]
        self._clean_subcaches()

    async def get(self, node_id):
        self._mark_used(node_id)
        return await self._get_immediate(node_id)

    def _mark_used(self, node_id):
        cache_key = self.cache_key_set.get_data_key(node_id)
        if cache_key is not None:
            self.used_generation[cache_key] = self.generation

    async def set(self, node_id, value):
        self._mark_used(node_id)
        return await self._set_immediate(node_id, value)

    def set_local(self, node_id, value):
        self._mark_used(node_id)
        BasicCache.set_local(self, node_id, value)

    def _delete_cache_key(self, cache_key):
        deleted = BasicCache._delete_cache_key(self, cache_key)
        self.used_generation.pop(cache_key, None)
        self.children.pop(cache_key, None)
        return deleted

    async def ensure_subcache_for(self, node_id, children_ids):
        # Just uses subcaches for tracking 'live' nodes
        await super()._ensure_subcache(node_id, children_ids)

        await self.cache_key_set.add_keys(children_ids)
        self._mark_used(node_id)
        cache_key = self.cache_key_set.get_data_key(node_id)
        self.children[cache_key] = []
        for child_id in children_ids:
            self._mark_used(child_id)
            self.children[cache_key].append(self.cache_key_set.get_data_key(child_id))
        return self


#Small baseline weight used when a cache entry has no measurable CPU tensors.
#Keeps unknown-sized entries in eviction scoring without dominating tensor-backed entries.

RAM_CACHE_DEFAULT_RAM_USAGE = 0.05

#Exponential bias towards evicting older workflows so garbage will be taken out
#in constantly changing setups.

RAM_CACHE_OLD_WORKFLOW_OOM_MULTIPLIER = 1.3

class RAMPressureCache(LRUCache):

    def __init__(self, key_class, enable_providers=False):
        super().__init__(key_class, 0, enable_providers=enable_providers)
        self.timestamps = {}

    def clean_unused(self):
        self._clean_subcaches()

    async def set(self, node_id, value):
        self.timestamps[self.cache_key_set.get_data_key(node_id)] = time.time()
        await super().set(node_id, value)

    async def get(self, node_id):
        self.timestamps[self.cache_key_set.get_data_key(node_id)] = time.time()
        return await super().get(node_id)

    def set_local(self, node_id, value):
        self.timestamps[self.cache_key_set.get_data_key(node_id)] = time.time()
        super().set_local(node_id, value)

    def _delete_cache_key(self, cache_key):
        deleted = super()._delete_cache_key(cache_key)
        self.timestamps.pop(cache_key, None)
        return deleted

    def ram_release(self, target, free_active=False):
        if psutil.virtual_memory().available >= target:
            return

        clean_list = []

        for key, cache_entry in self.cache.items():
            if not free_active and self.used_generation[key] == self.generation:
                continue
            oom_score =  RAM_CACHE_OLD_WORKFLOW_OOM_MULTIPLIER ** (self.generation - self.used_generation[key])

            ram_usage = RAM_CACHE_DEFAULT_RAM_USAGE
            def scan_list_for_ram_usage(outputs):
                nonlocal ram_usage
                if outputs is None:
                    return
                for output in outputs:
                    if isinstance(output, (list, tuple)):
                        scan_list_for_ram_usage(output)
                    elif isinstance(output, torch.Tensor) and output.device.type == 'cpu':
                        ram_usage += output.numel() * output.element_size()
                    elif isinstance(output, ModelPatcher) and self.used_generation[key] != self.generation:
                        #old ModelPatchers are the first to go
                        ram_usage = 1e30
            scan_list_for_ram_usage(cache_entry.outputs)

            oom_score *= ram_usage
            #In the case where we have no information on the node ram usage at all,
            #break OOM score ties on the last touch timestamp (pure LRU)
            bisect.insort(clean_list, (oom_score, self.timestamps[key], key))

        while psutil.virtual_memory().available < target and clean_list:
            _, _, key = clean_list.pop()
            self._delete_cache_key(key)

class DemotedTensor:
    def __init__(self, cpu_tensor, original_device, original_dtype, original_shape, nbytes):
        self.cpu_tensor = cpu_tensor
        self.original_device = original_device
        self.original_dtype = original_dtype
        self.original_shape = original_shape
        self.nbytes = nbytes

    def restore(self, non_blocking=False):
        return self.cpu_tensor.to(device=self.original_device, dtype=self.original_dtype, non_blocking=non_blocking)


class DemotingVRAMCache(RAMPressureCache):
    def __init__(self, key_class, vram_floor_mb=None, min_tensor_mb=4.0, stats_path=None, enable_providers=False):
        super().__init__(key_class, enable_providers=enable_providers)
        self.vram_floor_mb = vram_floor_mb
        self.min_tensor_bytes = int(min_tensor_mb * 1024 * 1024)
        self.stats_path = stats_path
        self.preserve_node_ids = set()
        self.stats = {
            "demote_attempted": 0,
            "demoted_entries": 0,
            "demote_skipped_small": 0,
            "demote_skipped_live": 0,
            "cuda_bytes_demoted": 0,
            "cuda_bytes_restored": 0,
            "cache_hits_demoted": 0,
            "avg_restore_ms": 0.0,
            "free_vram_min": None,
        }
        self.restore_ms_samples = []

    def configure_demotion(self, dynprompt, preserve_node_ids):
        self.dynprompt = dynprompt
        self.preserve_node_ids = set(preserve_node_ids or [])

    def _is_cuda_tensor(self, value):
        return isinstance(value, torch.Tensor) and value.device.type == "cuda"

    def _tensor_nbytes(self, tensor):
        return int(tensor.numel()) * int(tensor.element_size())

    def _vram_floor(self):
        if self.vram_floor_mb is not None:
            return self.vram_floor_mb * 1024 * 1024
        try:
            import comfy.model_management
            return comfy.model_management.minimum_inference_memory()
        except Exception:
            return 0

    def _device_supports_non_blocking(self, device):
        try:
            import comfy.model_management
            return comfy.model_management.device_supports_non_blocking(device)
        except Exception:
            return False

    def _get_free_memory(self, device):
        try:
            import comfy.model_management
            return comfy.model_management.get_free_memory(device)
        except Exception:
            return None

    def _sample_free_vram(self, device):
        free_vram = self._get_free_memory(device)
        if free_vram is None:
            return None
        if self.stats["free_vram_min"] is None:
            self.stats["free_vram_min"] = free_vram
        else:
            self.stats["free_vram_min"] = min(self.stats["free_vram_min"], free_vram)
        return free_vram

    def _find_cuda_device(self, value):
        if self._is_cuda_tensor(value):
            return value.device
        if hasattr(value, "outputs"):
            return self._find_cuda_device(value.outputs)
        if isinstance(value, dict):
            for item in value.values():
                device = self._find_cuda_device(item)
                if device is not None:
                    return device
        if isinstance(value, (list, tuple)):
            for item in value:
                device = self._find_cuda_device(item)
                if device is not None:
                    return device
        return None

    def _contains_demoted(self, value):
        if isinstance(value, DemotedTensor):
            return True
        if hasattr(value, "outputs"):
            return self._contains_demoted(value.outputs)
        if isinstance(value, dict):
            return any(self._contains_demoted(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return any(self._contains_demoted(v) for v in value)
        return False

    def _is_output_node(self, node_id):
        if not self.dynprompt or not self.dynprompt.has_node(node_id):
            return False
        try:
            class_type = self.dynprompt.get_node(node_id)["class_type"]
            class_def = nodes.NODE_CLASS_MAPPINGS[class_type]
            return getattr(class_def, "OUTPUT_NODE", False) == True
        except Exception:
            return False

    def _can_demote_node(self, node_id, cache_entry, execution_list=None):
        if node_id in self.preserve_node_ids:
            return False
        if self._is_output_node(node_id):
            return False
        if getattr(cache_entry, "ui", None) is not None:
            return False
        if execution_list is not None and getattr(execution_list, "live_input_consumers", {}).get(node_id, 0) > 0:
            self.stats["demote_skipped_live"] += 1
            return False
        return True

    def _demote_value(self, value):
        if self._is_cuda_tensor(value):
            nbytes = self._tensor_nbytes(value)
            if nbytes < self.min_tensor_bytes:
                self.stats["demote_skipped_small"] += 1
                return value, 0, False
            cpu_tensor = value.detach().to(device="cpu", non_blocking=self._device_supports_non_blocking(value.device))
            demoted = DemotedTensor(cpu_tensor, value.device, value.dtype, tuple(value.shape), nbytes)
            return demoted, nbytes, True
        if isinstance(value, dict):
            changed = False
            total = 0
            result = {}
            for key, item in value.items():
                demoted_item, bytes_demoted, item_changed = self._demote_value(item)
                result[key] = demoted_item
                total += bytes_demoted
                changed = changed or item_changed
            return (result if changed else value), total, changed
        if isinstance(value, tuple):
            changed = False
            total = 0
            result = []
            for item in value:
                demoted_item, bytes_demoted, item_changed = self._demote_value(item)
                result.append(demoted_item)
                total += bytes_demoted
                changed = changed or item_changed
            return (tuple(result) if changed else value), total, changed
        if isinstance(value, list):
            changed = False
            total = 0
            result = []
            for item in value:
                demoted_item, bytes_demoted, item_changed = self._demote_value(item)
                result.append(demoted_item)
                total += bytes_demoted
                changed = changed or item_changed
            return (result if changed else value), total, changed
        return value, 0, False

    def _restore_value(self, value):
        if isinstance(value, DemotedTensor):
            restored = value.restore(non_blocking=self._device_supports_non_blocking(value.original_device))
            return restored, value.nbytes, True
        if isinstance(value, dict):
            changed = False
            total = 0
            result = {}
            for key, item in value.items():
                restored_item, bytes_restored, item_changed = self._restore_value(item)
                result[key] = restored_item
                total += bytes_restored
                changed = changed or item_changed
            return (result if changed else value), total, changed
        if isinstance(value, tuple):
            changed = False
            total = 0
            result = []
            for item in value:
                restored_item, bytes_restored, item_changed = self._restore_value(item)
                result.append(restored_item)
                total += bytes_restored
                changed = changed or item_changed
            return (tuple(result) if changed else value), total, changed
        if isinstance(value, list):
            changed = False
            total = 0
            result = []
            for item in value:
                restored_item, bytes_restored, item_changed = self._restore_value(item)
                result.append(restored_item)
                total += bytes_restored
                changed = changed or item_changed
            return (result if changed else value), total, changed
        return value, 0, False

    def _restore_cache_entry(self, cache_key, cache_entry):
        if cache_entry is None or not self._contains_demoted(cache_entry):
            return cache_entry
        start = time.perf_counter()
        outputs, bytes_restored, changed = self._restore_value(cache_entry.outputs)
        if not changed:
            return cache_entry
        restored_entry = cache_entry._replace(outputs=outputs)
        self.cache[cache_key] = restored_entry
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.restore_ms_samples.append(elapsed_ms)
        self.stats["avg_restore_ms"] = sum(self.restore_ms_samples) / len(self.restore_ms_samples)
        self.stats["cuda_bytes_restored"] += bytes_restored
        self.stats["cache_hits_demoted"] += 1
        return restored_entry

    async def _get_immediate(self, node_id):
        cache_key = self.cache_key_set.get_data_key(node_id)
        value = await super()._get_immediate(node_id)
        if cache_key is None:
            return value
        return self._restore_cache_entry(cache_key, value)

    def get_local(self, node_id):
        if not self.initialized:
            return None
        cache_key = self.cache_key_set.get_data_key(node_id)
        if cache_key is None:
            return None
        return self._restore_cache_entry(cache_key, self.cache.get(cache_key))

    def _delete_cache_key(self, cache_key):
        deleted = super()._delete_cache_key(cache_key)
        return deleted

    def demote_vram(self, execution_list=None):
        device = None
        for cache_entry in self.cache.values():
            device = self._find_cuda_device(cache_entry)
            if device is not None:
                break
        if device is None:
            return

        free_vram = self._sample_free_vram(device)
        if free_vram is None or free_vram >= self._vram_floor():
            return

        demoted_entries = 0
        for node_id in list(self.cache_key_set.all_node_ids()):
            cache_key = self.cache_key_set.get_data_key(node_id)
            if cache_key not in self.cache:
                continue
            cache_entry = self.cache[cache_key]
            if not self._can_demote_node(node_id, cache_entry, execution_list=execution_list):
                continue
            if not self._find_cuda_device(cache_entry):
                continue
            self.stats["demote_attempted"] += 1
            outputs, bytes_demoted, changed = self._demote_value(cache_entry.outputs)
            if not changed:
                continue
            self.cache[cache_key] = cache_entry._replace(outputs=outputs)
            self.stats["cuda_bytes_demoted"] += bytes_demoted
            demoted_entries += 1
        self.stats["demoted_entries"] += demoted_entries

    def flush_demote_stats(self):
        try:
            import comfy.perf_telemetry
            comfy.perf_telemetry.record_cache_demote_stats(self.stats)
        except Exception:
            pass
        if not self.stats_path:
            return
        directory = os.path.dirname(self.stats_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        data = {
            "timestamp": time.time(),
            "stats": self.stats,
        }
        with open(self.stats_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, sort_keys=True) + "\n")
