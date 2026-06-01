from types import SimpleNamespace

import torch

import comfy.model_management as model_management


class FakeRealModel:
    pass


class FakePatcher:
    def __init__(self, uuid, dynamic=False):
        self.clone_base_uuid = uuid
        self.model = FakeRealModel()
        self._dynamic = dynamic

    def is_dynamic(self):
        return self._dynamic


class FakeLoadedModel:
    def __init__(self, model, device, loaded=10, offloaded=20):
        self.model = model
        self.device = device
        self._loaded = loaded
        self._offloaded = offloaded

    def model_loaded_memory(self):
        return self._loaded

    def model_offloaded_memory(self):
        return self._offloaded


def test_pascal_pre_vae_evacuation_unloads_non_vae_models(monkeypatch):
    device = torch.device("cuda:0")
    vae = FakePatcher("vae")
    unet = FakePatcher("unet", dynamic=True)
    vae_loaded = FakeLoadedModel(vae, device)
    unet_loaded = FakeLoadedModel(unet, device, loaded=123, offloaded=456)
    calls = {}
    events = []

    monkeypatch.setattr(
        model_management,
        "args",
        SimpleNamespace(experimental_pascal_autotune=True, disable_pascal_pre_vae_evacuation=False),
    )
    monkeypatch.setattr(model_management, "current_loaded_models", [unet_loaded, vae_loaded])
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda: calls.setdefault("soft_empty_cache", 0) or calls.__setitem__("soft_empty_cache", calls.get("soft_empty_cache", 0) + 1))
    monkeypatch.setattr(model_management.comfy.perf_telemetry, "record_pre_vae_evacuation", lambda elapsed_ms, **kwargs: events.append(kwargs))

    def fake_free_memory(memory_required, free_device, keep_loaded=None, **kwargs):
        calls["memory_required"] = memory_required
        calls["device"] = free_device
        calls["keep_loaded"] = keep_loaded
        return [unet_loaded]

    monkeypatch.setattr(model_management, "free_memory", fake_free_memory)

    unloaded = model_management.pascal_pre_vae_evacuation(vae, device, memory_required=999)

    assert unloaded == [unet_loaded]
    assert calls["memory_required"] == 1e30
    assert calls["device"] == device
    assert calls["keep_loaded"] == [vae_loaded]
    assert events[0]["memory_required_bytes"] == 999
    assert events[0]["candidate_count"] == 1
    assert events[0]["unloaded_count"] == 1
    assert events[0]["candidates"][0]["dynamic"] is True


def test_pascal_pre_vae_evacuation_respects_disable_flag(monkeypatch):
    calls = {"free_memory": 0}
    monkeypatch.setattr(
        model_management,
        "args",
        SimpleNamespace(experimental_pascal_autotune=True, disable_pascal_pre_vae_evacuation=True),
    )
    monkeypatch.setattr(model_management, "free_memory", lambda *args, **kwargs: calls.__setitem__("free_memory", 1))

    unloaded = model_management.pascal_pre_vae_evacuation(FakePatcher("vae"), torch.device("cuda:0"))

    assert unloaded == []
    assert calls["free_memory"] == 0
