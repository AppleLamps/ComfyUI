# Pascal Autotune Benchmark

Use the same workflow, seed policy, resolution, model, sampler, scheduler, and step count for both runs. The included `zimage_warm_benchmark.py` script queues one warmup and one or more measured Z-Image-Turbo prompts against an already running server.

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

GGUF weights (Q4_K_M DiT + IQ4_XS encoder, fits in VRAM so the DiT stops streaming). Requires `custom_nodes/ComfyUI-GGUF` and the two .gguf files; see the GGUF section in `TESTING.md`. `--cache-lru 8` keeps the text-encoder result cached so same-prompt repeats skip the encoder:

```powershell
.\run_nvidia_gpu.bat --lowvram --use-pytorch-cross-attention --cache-lru 8 --log-stdout
python .\script_examples\zimage_warm_benchmark.py --mode-label gguf_full_lru `
  --unet-loader UnetLoaderGGUF --unet-name z_image_turbo-Q4_K_M.gguf `
  --clip-loader CLIPLoaderGGUF --clip-name Qwen_3_4b-imatrix-IQ4_XS.gguf --measured-runs 3
```

On the GTX 1070 Ti this took the measured repeat wall time from ~560 s (safetensors bf16) to ~220 s.

Default telemetry files:

```text
D:\ComfyUI\cache\pascal_autotune\telemetry.jsonl
D:\ComfyUI\cache\pascal_autotune\prefetch.jsonl
D:\ComfyUI\cache\pascal_autotune\vram_demote.jsonl
D:\ComfyUI\cache\pascal_autotune\vbar_residency_profile.jsonl
D:\ComfyUI\cache\pascal_autotune\vbar_residency_plan.json
```

Compare `wall_seconds` from the benchmark JSONL with `sampler_ms`, `model_load_ms`, `prompt_execution_ms`, `free_vram_floor_bytes`, `peak_vram_allocated_bytes`, pin churn counters, prefetch hot and late counts, cache demotion or restore counters, VAE decode autotile events, and `pre_vae_evacuation` events from telemetry.

To keep the Pascal bundle but disable learned VAE full-decode skipping:

```powershell
.\run_nvidia_gpu.bat --lowvram --experimental-pascal-autotune --disable-pascal-vae-autotile --log-stdout
```

To keep the Pascal bundle but disable pre-VAE model evacuation:

```powershell
.\run_nvidia_gpu.bat --lowvram --experimental-pascal-autotune --disable-pascal-pre-vae-evacuation --log-stdout
```
