@echo off
cd /d D:\ComfyUI

rem Keep all caches and temp files on D: drive
set PIP_CACHE_DIR=D:\ComfyUI\cache\pip
set HF_HOME=D:\ComfyUI\cache\huggingface
set TRANSFORMERS_CACHE=D:\ComfyUI\cache\huggingface
set TEMP=D:\ComfyUI\cache\temp
set TMP=D:\ComfyUI\cache\temp
if exist D:\ComfyUI\cache\hf_token for /f "usebackq delims=" %%i in ("D:\ComfyUI\cache\hf_token") do set HF_TOKEN=%%i

rem GTX 1070 Ti (Pascal, GP104, 8 GB) tuned profile.
rem CUDA env vars are also set inside --experimental-pascal-autotune, these are belt-and-suspenders
rem so they apply even before python starts. Remove a line to fall back to the in-code default.
set CUDA_MODULE_LOADING=LAZY
set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128

rem Flags:
rem   --lowvram                       sequential offload, required headroom on 8 GB
rem   --experimental-pascal-autotune  enables VBAR prefetch, VRAM demote cache, channels_last,
rem                                    cuDNN autotune, CUDA env tuning, VAE auto-tile, pre-VAE evac, telemetry
rem   --use-pytorch-cross-attention   SDPA mem-efficient attention (benchmark vs xformers, keep the winner)
rem   --reserve-vram 0.6              leave headroom for the WDDM desktop reserve, reduces fragmentation OOM
D:\ComfyUI\venv\Scripts\python.exe main.py ^
  --lowvram ^
  --experimental-pascal-autotune ^
  --use-pytorch-cross-attention ^
  --reserve-vram 0.6 ^
  --temp-directory D:\ComfyUI\cache ^
  --log-stdout %*
pause
