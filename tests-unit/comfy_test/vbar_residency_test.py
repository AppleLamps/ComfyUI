import json
from types import SimpleNamespace

import comfy.ops as ops
import comfy.vbar_residency as vbar_residency


class FakeTensor:
    def __init__(self, elements, dtype="float32", shape=None):
        self.elements = elements
        self.dtype = dtype
        self.shape = shape or (elements,)

    def numel(self):
        return self.elements

    def element_size(self):
        return 4


class FakeModule:
    def __init__(self, name, elements, resident=False):
        self.seed_key = name
        self.weight = FakeTensor(elements)
        self.bias = None
        self._prefetch = {"resident": resident}
        self._v = object()


def reset_profiler(monkeypatch, tmp_path, mode="profile", budget_mb=None, plan_path=None):
    args = SimpleNamespace(
        dynamic_vbar_residency_mode=mode,
        dynamic_vbar_residency_profile=str(tmp_path / "profile.jsonl"),
        dynamic_vbar_residency_plan=str(tmp_path / "plan.json"),
        dynamic_vbar_residency_enforce_plan=str(plan_path) if plan_path is not None else None,
        dynamic_vbar_residency_budget_mb=budget_mb,
        dynamic_vbar_residency_vram_floor_mb=None,
    )
    monkeypatch.setattr(vbar_residency, "args", args)
    vbar_residency.SAMPLES.clear()
    vbar_residency.PENDING_SAMPLES.clear()
    vbar_residency.REUSE_COUNTS.clear()
    vbar_residency.PROMPT_ID = None
    vbar_residency.ENFORCE_PLAN = None
    vbar_residency.ENFORCE_SELECTED = set()
    vbar_residency.ENFORCE_DISABLED = False
    vbar_residency.ENFORCED_BYTES = 0
    vbar_residency.ENFORCED_MODULES.clear()
    return args


def test_disabled_mode_records_no_samples(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path, mode="off")
    module = FakeModule("diffusion_model.block_a", 1024)

    vbar_residency.record_cast([module], "cuda", 10.0)

    assert vbar_residency.SAMPLES == []


def test_cast_records_resident_miss_reuse_and_phase(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path)
    vbar_residency.start_prompt("prompt-a")
    module = FakeModule("diffusion_model.layers.1.attention.qkv", 1024, resident=False)

    vbar_residency.record_cast([module], "cuda", 10.0)
    vbar_residency.record_cast([module], "cuda", 14.0)

    assert len(vbar_residency.SAMPLES) == 2
    assert vbar_residency.SAMPLES[0]["event"] == "cast"
    assert vbar_residency.SAMPLES[0]["resident"] is False
    assert vbar_residency.SAMPLES[0]["phase"] == "diffusion"
    assert vbar_residency.SAMPLES[0]["module_group"] == "diffusion_model.layers.1"
    assert vbar_residency.SAMPLES[0]["estimated_vram_bytes"] == 4096
    assert vbar_residency.SAMPLES[1]["reuse_count"] == 2


def test_resolve_records_resident_hit(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path)
    module = FakeModule("diffusion_model.block_a", 1024, resident=True)

    vbar_residency.record_resolve(module, "cuda", 1.25, resident=True)

    sample = vbar_residency.SAMPLES[0]
    assert sample["event"] == "resolve"
    assert sample["resident"] is True
    assert sample["resolve_ms"] == 1.25


def test_profile_jsonl_flushes_at_prompt_finish(monkeypatch, tmp_path):
    args = reset_profiler(monkeypatch, tmp_path)
    module = FakeModule("diffusion_model.block_a", 1024)

    vbar_residency.record_sync_wait(module, "cuda", 2.5)
    assert not (tmp_path / "profile.jsonl").exists()

    vbar_residency.finish_prompt()

    lines = [json.loads(line) for line in open(args.dynamic_vbar_residency_profile, "r", encoding="utf-8")]
    assert lines[0]["event"] == "sync_wait"
    assert lines[0]["sync_wait_ms"] == 2.5


def test_plan_prefers_repeated_diffusion_over_large_single_use_text_encoder(monkeypatch, tmp_path):
    args = reset_profiler(monkeypatch, tmp_path, budget_mb=1)
    vbar_residency.start_prompt("prompt-a")
    diffusion = FakeModule("diffusion_model.layers.2.feed_forward.w1", 1024, resident=False)
    text = FakeModule("qwen3_4b.transformer.model.embed_tokens", 4096, resident=False)

    vbar_residency.record_sync_wait(diffusion, "cuda", 5.0)
    vbar_residency.record_cast([diffusion], "cuda", 20.0)
    vbar_residency.record_sync_wait(diffusion, "cuda", 5.0)
    vbar_residency.record_cast([diffusion], "cuda", 20.0)
    vbar_residency.record_cast([text], "cuda", 10000.0)
    vbar_residency.finish_prompt()

    with open(args.dynamic_vbar_residency_plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    selected = [item for item in plan["candidates"] if item["selected"]]
    text_candidate = next(item for item in plan["candidates"] if item["module_name"] == text.seed_key)

    assert selected[0]["module_name"] == diffusion.seed_key
    assert selected[0]["phase"] == "diffusion"
    assert text_candidate["selected"] is False
    assert text_candidate["exclusion_reason"] == "non_diffusion_phase"


def test_budget_clamps_selected_modules(monkeypatch, tmp_path):
    args = reset_profiler(monkeypatch, tmp_path, budget_mb=0.004)
    vbar_residency.start_prompt("prompt-a")
    hot = FakeModule("diffusion_model.layers.1.attention.qkv", 1024, resident=False)
    large = FakeModule("diffusion_model.layers.2.attention.qkv", 4096, resident=False)

    for module in (hot, hot, large, large):
        vbar_residency.record_sync_wait(module, "cuda", 10.0)
        vbar_residency.record_cast([module], "cuda", 10.0)
    vbar_residency.finish_prompt()

    with open(args.dynamic_vbar_residency_plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    selected = [item for item in plan["candidates"] if item["selected"]]
    assert [item["module_name"] for item in selected] == [hot.seed_key]
    assert plan["selected_bytes"] == 4096


def test_plan_contains_stable_key_fields(monkeypatch, tmp_path):
    args = reset_profiler(monkeypatch, tmp_path, budget_mb=1)
    module = FakeModule("diffusion_model.block_a", 1024, resident=False)

    vbar_residency.record_cast([module], "cuda", 10.0)
    vbar_residency.record_resolve(module, "cuda", 1.0, resident=False)
    vbar_residency.finish_prompt()

    with open(args.dynamic_vbar_residency_plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    candidate = plan["candidates"][0]
    assert candidate["module_name"] == "diffusion_model.block_a"
    assert candidate["module_class"] == "FakeModule"
    assert candidate["median_transfer_ms"] == 10.0
    assert candidate["median_resolve_ms"] == 1.0
    assert "shape_bucket" in candidate


def test_enforce_marks_only_selected_diffusion_modules(monkeypatch, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({
        "budget_bytes": 8192,
        "candidates": [
            {"module_name": "diffusion_model.layers.1.attention.qkv", "phase": "diffusion", "selected": True},
            {"module_name": "qwen3_4b.transformer.model.embed_tokens", "phase": "text_encoder", "selected": True},
        ],
    }), encoding="utf-8")
    reset_profiler(monkeypatch, tmp_path, mode="enforce", plan_path=plan_path)
    vbar_residency.start_prompt("prompt-a")
    selected = FakeModule("diffusion_model.layers.1.attention.qkv", 1024)
    text = FakeModule("qwen3_4b.transformer.model.embed_tokens", 1024)

    assert vbar_residency.apply_module_plan(selected, 4096) is True
    assert vbar_residency.apply_module_plan(text, 4096) is False
    assert selected._vbar_keep_resident is True
    assert not hasattr(text, "_vbar_keep_resident")


def test_keep_resident_modules_still_unpin_each_fault(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path, mode="enforce")
    module = FakeModule("diffusion_model.layers.1.attention.qkv", 1024)
    module._vbar_keep_resident = True
    calls = []
    monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_unpin", lambda value: calls.append(value))

    ops.uncast_bias_weight(module, None, None, (None, object(), None))

    assert calls == [module._v]


def test_vram_floor_pressure_disables_enforcement_and_unpins(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path, mode="enforce")
    module = FakeModule("diffusion_model.layers.1.attention.qkv", 1024)
    module._vbar_keep_resident = True
    vbar_residency.ENFORCED_MODULES[id(module)] = module
    monkeypatch.setattr(vbar_residency, "_vram_floor_bytes", lambda: 1024)
    monkeypatch.setattr(vbar_residency, "_pin_failures", lambda: 0)
    monkeypatch.setattr(vbar_residency, "_pin_stats", lambda: {})
    monkeypatch.setattr(vbar_residency, "PIN_FAILURES_START", 0)
    calls = []
    monkeypatch.setattr(ops.comfy.model_management, "get_free_memory", lambda device: 1)
    monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_unpin", lambda value: calls.append(value))

    ops.uncast_bias_weight(module, None, None, (None, object(), None))

    assert calls == [module._v]
    assert vbar_residency.ENFORCE_DISABLED is True


def test_enforcement_applies_vbar_watermark(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path, mode="enforce")
    vbar_residency.ENFORCED_BYTES = 4096

    class FakeVBAR:
        def __init__(self):
            self.limit = None

        def get_watermark(self):
            return 1024 * 1024

        def set_watermark_limit(self, value):
            self.limit = value

    vbar = FakeVBAR()

    assert vbar_residency.apply_vbar_watermark(vbar) is True
    assert vbar.limit == 1024 * 1024 + 4096
