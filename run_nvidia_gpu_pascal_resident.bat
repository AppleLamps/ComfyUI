@echo off
cd /d D:\ComfyUI

rem Keep all caches and temp files on D: drive
set PIP_CACHE_DIR=D:\ComfyUI\cache\pip
set HF_HOME=D:\ComfyUI\cache\huggingface
set TRANSFORMERS_CACHE=D:\ComfyUI\cache\huggingface
set TEMP=D:\ComfyUI\cache\temp
set TMP=D:\ComfyUI\cache\temp
if exist D:\ComfyUI\cache\hf_token for /f "usebackq delims=" %%i in ("D:\ComfyUI\cache\hf_token") do set HF_TOKEN=%%i

rem GTX 1070 Ti small-resident CUDA-graphs regime.
rem
rem Use this profile ONLY for models that fit entirely in 8 GB (SD1.5-class at a fixed
rem 512-768 resolution, batch 1). It deliberately does NOT use --lowvram or
rem --experimental-pascal-autotune, because VBAR streaming moves weights at runtime and
rem CUDA graph capture requires static, fully-resident weight addresses. The two regimes
rem are mutually exclusive: use run_nvidia_gpu_pascal.bat for big streamed models, this
rem one for small resident models where launch overhead is the bottleneck.
rem
rem To actually capture the denoise step into a CUDA graph you must add the core
rem "TorchCompileModel" node to your workflow (after the checkpoint loader, feeding the
rem KSampler model input) and set its backend to "cudagraphs". Keep the resolution and
rem batch size fixed across runs, or the graph re-captures every shape change.

rem Lazy CUDA module loading + anti-fragmentation allocator tuning (always safe).
set CUDA_MODULE_LOADING=LAZY
set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128

rem Frozen stdlib bytecode trims import time on Python 3.11+.
rem Flags:
rem   --use-pytorch-cross-attention   SDPA mem-efficient attention (benchmark vs xformers)
rem   --force-channels-last           NHWC convs, more bandwidth efficient on Pascal
rem   --reserve-vram 0.6              headroom for the WDDM desktop reserve
rem   --fast autotune                cuDNN benchmark autotuner (fixed resolution only)
rem   (no --lowvram, no --experimental-pascal-autotune: model stays fully resident)
D:\ComfyUI\venv\Scripts\python.exe -X frozen_modules=on main.py ^
  --use-pytorch-cross-attention ^
  --force-channels-last ^
  --reserve-vram 0.6 ^
  --fast autotune ^
  --temp-directory D:\ComfyUI\cache ^
  --log-stdout %*
pause
