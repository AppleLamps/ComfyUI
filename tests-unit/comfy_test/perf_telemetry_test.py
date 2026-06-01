from types import SimpleNamespace
import json

import comfy.perf_telemetry as perf_telemetry


def test_record_event_writes_jsonl_when_pascal_autotune_enabled(monkeypatch, tmp_path):
    stats_path = tmp_path / "telemetry.jsonl"
    monkeypatch.setattr(
        perf_telemetry,
        "args",
        SimpleNamespace(experimental_pascal_autotune=True, pascal_autotune_stats=str(stats_path)),
    )
    monkeypatch.setattr(perf_telemetry, "_pin_snapshot", lambda: {"pin_created": 2})

    perf_telemetry.record_event("unit_event", {"value": 3}, include_memory=False)

    data = json.loads(stats_path.read_text(encoding="utf-8"))
    assert data["event"] == "unit_event"
    assert data["value"] == 3
    assert data["pin_created"] == 2


def test_prompt_end_includes_elapsed_and_memory_floor(monkeypatch, tmp_path):
    stats_path = tmp_path / "telemetry.jsonl"
    monkeypatch.setattr(
        perf_telemetry,
        "args",
        SimpleNamespace(experimental_pascal_autotune=True, pascal_autotune_stats=str(stats_path)),
    )
    monkeypatch.setattr(perf_telemetry, "_pin_snapshot", lambda: {})
    monkeypatch.setattr(
        perf_telemetry,
        "_memory_snapshot",
        lambda device=None: {
            "free_vram_bytes": 128,
            "torch_peak_allocated_bytes": 64,
            "estimated_peak_vram_used_bytes": 256,
        },
    )

    perf_telemetry.prompt_start("prompt-1", cache_type="VRAM_DEMOTE")
    perf_telemetry.sample_memory()
    perf_telemetry.prompt_end(success=True, cache_type="VRAM_DEMOTE")

    lines = [json.loads(line) for line in stats_path.read_text(encoding="utf-8").splitlines()]
    prompt_end = lines[-1]
    assert prompt_end["event"] == "prompt_end"
    assert prompt_end["prompt_id"] == "prompt-1"
    assert prompt_end["success"] is True
    assert prompt_end["free_vram_floor_bytes"] == 128
    assert prompt_end["peak_vram_allocated_bytes"] == 64


def test_vae_autotile_learns_failed_signature(monkeypatch, tmp_path):
    stats_path = tmp_path / "telemetry.jsonl"
    monkeypatch.setattr(
        perf_telemetry,
        "args",
        SimpleNamespace(
            experimental_pascal_autotune=True,
            disable_pascal_vae_autotile=False,
            pascal_autotune_stats=str(stats_path),
        ),
    )
    monkeypatch.setattr(perf_telemetry, "_pin_snapshot", lambda: {})
    perf_telemetry.VAE_AUTOTILE_FAILURES.clear()

    signature = perf_telemetry.vae_decode_signature(
        "FakeVAE",
        (1, 4, 128, 128),
        "torch.float16",
        "cuda:0",
        memory_used=130 * 1024 * 1024,
    )

    assert perf_telemetry.vae_decode_should_tile(signature) is False
    perf_telemetry.record_vae_decode_oom(signature, memory_used_bytes=130 * 1024 * 1024)
    assert perf_telemetry.vae_decode_should_tile(signature) is True

    line = json.loads(stats_path.read_text(encoding="utf-8"))
    assert line["event"] == "vae_decode_oom_autotile_learned"
    assert line["vae_decode_signature"]["memory_bucket_mb"] == 128


def test_vae_autotile_respects_disable_flag(monkeypatch):
    monkeypatch.setattr(
        perf_telemetry,
        "args",
        SimpleNamespace(
            experimental_pascal_autotune=True,
            disable_pascal_vae_autotile=True,
            pascal_autotune_stats=None,
        ),
    )
    perf_telemetry.VAE_AUTOTILE_FAILURES.clear()
    signature = {"vae_name": "FakeVAE"}

    perf_telemetry.record_vae_decode_oom(signature)

    assert perf_telemetry.vae_decode_should_tile(signature) is False
    assert len(perf_telemetry.VAE_AUTOTILE_FAILURES) == 0
