import json
from types import SimpleNamespace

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


def reset_profiler(monkeypatch, tmp_path, mode="profile", budget_mb=None):
    args = SimpleNamespace(
        dynamic_vbar_residency_mode=mode,
        dynamic_vbar_residency_profile=str(tmp_path / "profile.jsonl"),
        dynamic_vbar_residency_plan=str(tmp_path / "plan.json"),
        dynamic_vbar_residency_budget_mb=budget_mb,
    )
    monkeypatch.setattr(vbar_residency, "args", args)
    vbar_residency.SAMPLES.clear()
    vbar_residency.REUSE_COUNTS.clear()
    vbar_residency.PROMPT_ID = None
    return args


def test_disabled_mode_records_no_samples(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path, mode="off")
    module = FakeModule("block_a", 1024)

    vbar_residency.record_cast([module], "cuda", 10.0)

    assert vbar_residency.SAMPLES == []


def test_cast_records_resident_miss_and_reuse(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path)
    vbar_residency.start_prompt("prompt-a")
    module = FakeModule("block_a", 1024, resident=False)

    vbar_residency.record_cast([module], "cuda", 10.0)
    vbar_residency.record_cast([module], "cuda", 14.0)

    assert len(vbar_residency.SAMPLES) == 2
    assert vbar_residency.SAMPLES[0]["event"] == "cast"
    assert vbar_residency.SAMPLES[0]["resident"] is False
    assert vbar_residency.SAMPLES[0]["estimated_vram_bytes"] == 4096
    assert vbar_residency.SAMPLES[1]["reuse_count"] == 2


def test_resolve_records_resident_hit(monkeypatch, tmp_path):
    reset_profiler(monkeypatch, tmp_path)
    module = FakeModule("block_a", 1024, resident=True)

    vbar_residency.record_resolve(module, "cuda", 1.25, resident=True)

    sample = vbar_residency.SAMPLES[0]
    assert sample["event"] == "resolve"
    assert sample["resident"] is True
    assert sample["resolve_ms"] == 1.25


def test_sync_wait_records_jsonl(monkeypatch, tmp_path):
    args = reset_profiler(monkeypatch, tmp_path)
    module = FakeModule("block_a", 1024)

    vbar_residency.record_sync_wait(module, "cuda", 2.5)

    lines = [json.loads(line) for line in open(args.dynamic_vbar_residency_profile, "r", encoding="utf-8")]
    assert lines[0]["event"] == "sync_wait"
    assert lines[0]["sync_wait_ms"] == 2.5


def test_plan_selects_high_value_modules_with_budget(monkeypatch, tmp_path):
    args = reset_profiler(monkeypatch, tmp_path, budget_mb=0.004)
    vbar_residency.start_prompt("prompt-a")
    hot = FakeModule("hot", 1024, resident=False)
    cold = FakeModule("cold", 4096, resident=False)

    vbar_residency.record_cast([hot], "cuda", 20.0)
    vbar_residency.record_cast([hot], "cuda", 20.0)
    vbar_residency.record_cast([cold], "cuda", 1.0)
    vbar_residency.finish_prompt()

    with open(args.dynamic_vbar_residency_plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    selected = [item for item in plan["candidates"] if item["selected"]]
    rejected = [item for item in plan["candidates"] if not item["selected"]]

    assert plan["mode"] == "profile"
    assert selected[0]["module_name"] == "hot"
    assert selected[0]["score"] > rejected[0]["score"]
    assert plan["selected_bytes"] == 4096


def test_plan_contains_stable_key_fields(monkeypatch, tmp_path):
    args = reset_profiler(monkeypatch, tmp_path, budget_mb=1)
    module = FakeModule("block_a", 1024, resident=False)

    vbar_residency.record_cast([module], "cuda", 10.0)
    vbar_residency.record_resolve(module, "cuda", 1.0, resident=False)
    vbar_residency.finish_prompt()

    with open(args.dynamic_vbar_residency_plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    candidate = plan["candidates"][0]
    assert candidate["module_name"] == "block_a"
    assert candidate["module_class"] == "FakeModule"
    assert candidate["median_transfer_ms"] == 10.0
    assert candidate["median_resolve_ms"] == 1.0
    assert "shape_bucket" in candidate
