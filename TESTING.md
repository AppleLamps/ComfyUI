# Pascal Low-VRAM Optimization Testing

This document covers the experimental ComfyUI changes added for NVIDIA Pascal GPUs such as the GTX 1070 Ti 8 GB. All runtime behavior is opt-in through `--experimental-pascal-autotune` or through the individual experimental flags listed below.

## Change Summary

### Pascal autotune bundle

Files:

- `comfy/cli_args.py`
- `main.py`
- `execution.py`
- `nodes.py`
- `comfy/model_management.py`
- `comfy/model_prefetch.py`
- `comfy_execution/caching.py`
- `comfy/perf_telemetry.py`

What it does:

- Adds `--experimental-pascal-autotune`.
- When enabled, sets safe Pascal-oriented defaults unless the user explicitly passed an overriding flag:
  - `--dynamic-vbar-prefetch-depth adaptive`
  - `--cache-vram-demote`
  - VBAR residency profiling
  - JSONL telemetry paths under `D:\ComfyUI\cache\pascal_autotune\`
  - `CUDA_MODULE_LOADING=LAZY` (lazy CUDA kernel module loading: faster context init, lower resident context memory). Set via `os.environ.setdefault`, so any value you export wins. Disable with `--disable-pascal-env-tuning`.
  - `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128` (anti-fragmentation allocator tuning for 8 GB). Set via `os.environ.setdefault`. Disable with `--disable-pascal-env-tuning`.
  - `force_channels_last` for the diffusion model (NHWC convolution kernels, more bandwidth efficient on Pascal). Reuses the existing `--force-channels-last` path. Disable with `--disable-pascal-channels-last`.
  - cuDNN benchmark autotuner via the `AutoTune` fast feature only (no other `--fast` optimization is enabled). Best with a fixed generation resolution, since it retunes on shape change. Disable with `--disable-pascal-cudnn-autotune`. Skipped automatically if you pass your own `--fast`.
  - `fp8_e4m3fn` unet weight storage (`--fp8_e4m3fn-unet`), which halves UNet weight VRAM versus fp16. Pascal has no fp8 compute, so weights are upcast in the manual-cast ops (storage-only saving, with a small per-layer cast cost). This is the one quality-affecting default in the bundle. Disable with `--disable-pascal-fp8-unet`. Never overrides a unet dtype you set explicitly (`--fp16-unet`, `--bf16-unet`, `--fp32-unet`, `--fp8_e5m2-unet`, etc.).
- The env vars are set in `comfy/cli_args.py` inside the `if args.experimental_pascal_autotune:` block before `import torch` (cli_args is imported before torch in `main.py`), so the CUDA runtime and caching allocator pick them up on first device use.
- Launch the full tuned profile with `.\run_nvidia_gpu_pascal.bat` (adds `--lowvram --experimental-pascal-autotune --use-pytorch-cross-attention --reserve-vram 0.6` and also exports the two CUDA env vars directly).
- For small models that fit entirely in 8 GB (SD1.5-class, fixed 512-768, batch 1), use `.\run_nvidia_gpu_pascal_resident.bat` instead. It runs fully resident (no `--lowvram`, no `--experimental-pascal-autotune`, so no VBAR streaming) and is the regime for CUDA graph capture. To capture the denoise step, add the core `TorchCompileModel` node to the workflow (feeding the KSampler model input) and set its backend to `cudagraphs`. CUDA graphs need static resident weight addresses and fixed shapes, so this is mutually exclusive with the streaming profile above.
- Manual one-time steps that are not code: in the NVIDIA Control Panel set "CUDA - Sysmem Fallback Policy = Prefer No Sysmem Fallback" for the venv `python.exe` (without it, driver R535+ silently spills VRAM to system RAM instead of raising `OutOfMemoryError`, which stops the VAE auto-tile and pre-VAE evacuation policies from triggering); install ComfyUI-GGUF and use a quantized Q5/Q8 UNet with a few-step turbo/LCM model and low or zero CFG; optionally load the text encoder on CPU per workflow.
- Adds unified telemetry for prompt time, model load time, sampler time, VRAM floor, peak VRAM, pinned memory counters, prefetch stats, cache demotion stats, VAE autotile events, and pre-VAE evacuation events.

How to run:

```powershell
.\run_nvidia_gpu.bat --lowvram --experimental-pascal-autotune --log-stdout
```

Primary telemetry:

```text
D:\ComfyUI\cache\pascal_autotune\telemetry.jsonl
D:\ComfyUI\cache\pascal_autotune\prefetch.jsonl
D:\ComfyUI\cache\pascal_autotune\vram_demote.jsonl
D:\ComfyUI\cache\pascal_autotune\vbar_residency_profile.jsonl
D:\ComfyUI\cache\pascal_autotune\vbar_residency_plan.json
```

### Adaptive dynamic VBAR prefetch

Files:

- `comfy/model_prefetch.py`
- `comfy/pinned_memory.py`
- `comfy/model_management.py`

What it does:

- Adds adaptive VBAR prefetch depth.
- Tracks hot, late, discarded, and waited prefetches.
- Reduces depth when VRAM is low, pin registration fails, pin stealing occurs, or stale prefetches are discarded.
- Increases depth when prefetches are late and there is no pressure.

Disable:

```powershell
.\run_nvidia_gpu.bat --lowvram --experimental-pascal-autotune --dynamic-vbar-prefetch-depth current --log-stdout
```

### Hot-block VBAR residency profiling and enforcement

Files:

- `comfy/vbar_residency.py`
- `comfy/model_patcher.py`
- `comfy/ops.py`
- `comfy/model_prefetch.py`
- `tests-unit/comfy_test/vbar_residency_test.py`

What it does:

- Profiles dynamic VBAR module transfer, sync wait, resolve time, estimated bytes, module group, dtype, shape, GPU, and reuse count.
- Writes an advisory residency plan that favors reused diffusion blocks with high transfer or sync cost per byte.
- Adds optional enforcement mode that keeps selected diffusion modules resident within a budget and disables itself on VRAM or pin pressure.

Profile:

```powershell
.\run_nvidia_gpu.bat --lowvram --dynamic-vbar-residency-mode profile --dynamic-vbar-residency-profile D:\ComfyUI\cache\pascal_autotune\vbar_residency_profile.jsonl --dynamic-vbar-residency-plan D:\ComfyUI\cache\pascal_autotune\vbar_residency_plan.json --log-stdout
```

Enforce:

```powershell
.\run_nvidia_gpu.bat --lowvram --dynamic-vbar-residency-mode enforce --dynamic-vbar-residency-enforce-plan D:\ComfyUI\cache\pascal_autotune\vbar_residency_plan.json --log-stdout
```

Disable:

```powershell
.\run_nvidia_gpu.bat --lowvram --dynamic-vbar-residency-mode off --log-stdout
```

### VRAM demotion cache

Files:

- `execution.py`
- `comfy_execution/caching.py`
- `comfy_execution/graph.py`
- `tests-unit/execution_test/vram_demote_cache_test.py`
- `tests-unit/execution_test/memory_aware_execution_test.py`

What it does:

- Adds `--cache-vram-demote`.
- Demotes large cacheable CUDA tensors to CPU when free VRAM falls below a floor.
- Restores demoted tensors on cache hit.
- Uses memory-aware graph scheduling so ready nodes that release the most memory can run first.

Run directly:

```powershell
.\run_nvidia_gpu.bat --lowvram --cache-vram-demote --cache-vram-demote-stats D:\ComfyUI\cache\pascal_autotune\vram_demote.jsonl --log-stdout
```

Disable:

```powershell
.\run_nvidia_gpu.bat --lowvram --cache-ram --log-stdout
```

### Learned VAE auto-tile

Files:

- `comfy/sd.py`
- `comfy/perf_telemetry.py`
- `tests-unit/comfy_test/perf_telemetry_test.py`

What it does:

- Under `--experimental-pascal-autotune`, records a VAE full-decode OOM by GPU, VAE class, latent shape, dtype, and memory bucket.
- If the same signature appears again, skips the known-failing full decode and goes directly to the existing tiled decode path.
- Does not change image quality. It only avoids repeated failed full-decode attempts.

Disable:

```powershell
.\run_nvidia_gpu.bat --lowvram --experimental-pascal-autotune --disable-pascal-vae-autotile --log-stdout
```

Telemetry events:

```text
vae_decode_oom_autotile_learned
vae_decode_autotile_skip_full
```

### Pre-VAE model evacuation

Files:

- `comfy/model_management.py`
- `comfy/sd.py`
- `comfy/perf_telemetry.py`
- `tests-unit/comfy_test/pascal_pre_vae_evacuation_test.py`

What it does:

- Under `--experimental-pascal-autotune`, unloads currently loaded non-VAE models on the VAE device before VAE decode.
- Keeps the active VAE patcher loaded if present.
- Clears the CUDA cache after evacuation.
- Reduces the chance that UNet or text encoder residency blocks VAE decode on 8 GB cards.

Disable:

```powershell
.\run_nvidia_gpu.bat --lowvram --experimental-pascal-autotune --disable-pascal-pre-vae-evacuation --log-stdout
```

Telemetry event:

```text
pre_vae_evacuation
```

### Z-Image warm benchmark

Files:

- `script_examples/zimage_warm_benchmark.py`
- `script_examples/pascal_autotune_benchmark.md`

What it does:

- Queues one warmup prompt and one or more measured prompts against an already running ComfyUI server.
- Uses a fixed Z-Image-Turbo workflow, prompt, resolution, sampler, scheduler, steps, and seed policy.
- Writes benchmark wall-clock results to JSONL.

Baseline:

```powershell
.\run_nvidia_gpu.bat --lowvram --log-stdout
python .\script_examples\zimage_warm_benchmark.py --mode-label baseline --measured-runs 3
```

Pascal autotune:

```powershell
.\run_nvidia_gpu.bat --lowvram --experimental-pascal-autotune --log-stdout
python .\script_examples\zimage_warm_benchmark.py --mode-label pascal_autotune --measured-runs 3
```

Compare:

- `wall_seconds` in `D:\ComfyUI\cache\zimage_warm_benchmark.jsonl`
- `prompt_execution_ms`
- `sampler_ms`
- `model_load_ms`
- `free_vram_floor_bytes`
- `peak_vram_allocated_bytes`
- pin reuse, steal, suppression, and failure counters
- `prefetch_consumed_hot`
- `prefetch_consumed_late`
- `avg_wait_stream_ms`
- `cuda_bytes_demoted`
- `cuda_bytes_restored`
- `cache_hits_demoted`
- VAE autotile events
- pre-VAE evacuation events

### GGUF weight quantization (Z-Image)

Files:

- `custom_nodes/ComfyUI-GGUF` (city96 loader, installed separately)
- `models/diffusion_models/z_image_turbo-Q4_K_M.gguf`
- `models/text_encoders/Qwen_3_4b-imatrix-IQ4_XS.gguf`
- `script_examples/zimage_warm_benchmark.py`
- `run_nvidia_gpu.bat`

Root cause this addresses:

- On the GTX 1070 Ti the Z-Image working set is 12.3 GB (`z_image_turbo_bf16`) + 8.0 GB (`qwen_3_4b`) = 20.3 GB.
- That fits in neither 8 GB VRAM nor the ~8.6 GB of free system RAM, and the models live on a 7200-rpm SATA HDD (`D:`).
- The dynamic VBAR path therefore re-reads weights from the HDD at about 87 MB/s every step. Profiled transfer time (616 s) matched wall time (560 s): the run was disk-I/O-bound, not compute-bound or PCIe-bound.

What it does:

- Quantizing the diffusion model to Q4_K_M (4.98 GB) lets it fully load into VRAM (`full load: True`), which removes per-step weight streaming. Per-step time drops from ~57 s/step to ~25 s/step.
- Quantizing the Qwen3-4B text encoder to imatrix IQ4_XS (2.27 GB) brings the whole working set to ~7.1 GB, which is RAM-resident.
- The image stays coherent and on-prompt at these quant levels (verified visually on the standard cabin/lake prompt).

Setup:

```powershell
git clone https://github.com/city96/ComfyUI-GGUF.git custom_nodes\ComfyUI-GGUF
.\venv\Scripts\python.exe -m pip install "gguf>=0.13.0" sentencepiece protobuf
.\venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('jayn7/Z-Image-Turbo-GGUF','z_image_turbo-Q4_K_M.gguf',local_dir='models/diffusion_models',local_dir_use_symlinks=False)"
.\venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('worstplayer/Z-Image_Qwen_3_4b_text_encoder_GGUF','Qwen_3_4b-imatrix-IQ4_XS.gguf',local_dir='models/text_encoders',local_dir_use_symlinks=False)"
```

In a workflow: replace `UNETLoader` with `UnetLoaderGGUF` (select the .gguf) and `CLIPLoader` with `CLIPLoaderGGUF` (keep type `lumina2`).

Benchmark flags (added, default behavior unchanged):

```powershell
.\run_nvidia_gpu.bat --lowvram --use-pytorch-cross-attention --cache-lru 8 --log-stdout
python .\script_examples\zimage_warm_benchmark.py --mode-label gguf_full_lru `
  --unet-loader UnetLoaderGGUF --unet-name z_image_turbo-Q4_K_M.gguf `
  --clip-loader CLIPLoaderGGUF --clip-name Qwen_3_4b-imatrix-IQ4_XS.gguf `
  --measured-runs 2 --output D:\ComfyUI\cache\zimage_warm_benchmark_gguf.jsonl
```

Measured results (1024x1024, 8 steps, res_multistep, same prompt and seed policy):

| Config | Cold warmup | Repeat measured | Per-step |
| --- | --- | --- | --- |
| Safetensors bf16, residency enforce (baseline) | 575 s | 560 s | ~57 s/step |
| GGUF DiT + GGUF encoder, RAM pressure cache | 281 s | 265 s | ~25 s/step |
| GGUF DiT + GGUF encoder, `--cache-lru 8` | 345 s | 220 s | ~25.8 s/step |

Notes:

- `--cache-lru 8` keeps the `CLIPTextEncode` result cached so the 8 GB-class encoder is not reloaded on same-prompt repeats (encoder load count 1 instead of per-run). It only helps when the prompt is unchanged and uses more RAM, so it is a per-session flag rather than a default in `run_nvidia_gpu.bat`.
- After this change the run is compute-bound (~206 s of the 220 s wall is pure DiT sampling). Further gains require lower resolution, fewer steps, or per-step compute work (GGUF dequant cost, attention without flash, DP4A), not I/O work.

### Persistent CUDA kernel cache

Files:

- `run_nvidia_gpu.bat`

What it does:

- Sets `CUDA_CACHE_PATH=D:\ComfyUI\cache\cuda_kernel_cache` and `CUDA_CACHE_MAXSIZE` (4 GB) so PTX-JIT-compiled kernels persist across runs.
- On Pascal many kernels ship as PTX and are JIT-compiled on every cold start without a persistent cache. This is startup-only and does not change runtime behavior.

## Unit Test Commands

Syntax check:

```powershell
.\venv\Scripts\python.exe -m py_compile comfy\sd.py comfy\perf_telemetry.py comfy\cli_args.py execution.py comfy\model_management.py nodes.py comfy\model_prefetch.py comfy_execution\caching.py
```

Focused performance-path test suite:

```powershell
.\venv\Scripts\python.exe -m pytest tests-unit\comfy_test\perf_telemetry_test.py tests-unit\comfy_test\pascal_pre_vae_evacuation_test.py tests-unit\comfy_test\model_prefetch_test.py tests-unit\comfy_test\vbar_residency_test.py tests-unit\execution_test\vram_demote_cache_test.py tests-unit\execution_test\memory_aware_execution_test.py
```

Individual tests:

```powershell
.\venv\Scripts\python.exe -m pytest tests-unit\comfy_test\perf_telemetry_test.py
.\venv\Scripts\python.exe -m pytest tests-unit\comfy_test\pascal_pre_vae_evacuation_test.py
.\venv\Scripts\python.exe -m pytest tests-unit\comfy_test\model_prefetch_test.py
.\venv\Scripts\python.exe -m pytest tests-unit\comfy_test\vbar_residency_test.py
.\venv\Scripts\python.exe -m pytest tests-unit\execution_test\vram_demote_cache_test.py
.\venv\Scripts\python.exe -m pytest tests-unit\execution_test\memory_aware_execution_test.py
```

## Acceptance Criteria

- Existing behavior is unchanged when `--experimental-pascal-autotune` and the individual experimental flags are not used.
- All focused tests pass.
- Benchmark runs should use the same model, prompt, resolution, seed policy, sampler, scheduler, and steps for baseline and experiment.
- A useful result must compare wall-clock benchmark output with telemetry counters, not just image generation time alone.
