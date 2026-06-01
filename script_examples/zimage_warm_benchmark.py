import argparse
import json
import time
import urllib.request
import uuid
from pathlib import Path


PROMPT_TEXT = (
    "a cinematic photo of a small red cabin beside a frozen lake, "
    "snow covered pine forest, clear winter morning, detailed, natural light"
)


def _unet_node(unet_name, unet_loader):
    if unet_loader == "UnetLoaderGGUF":
        return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_name}}
    return {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}}


def _clip_node(clip_name, clip_loader):
    loader = "CLIPLoaderGGUF" if clip_loader == "CLIPLoaderGGUF" else "CLIPLoader"
    return {"class_type": loader, "inputs": {"clip_name": clip_name, "type": "lumina2", "device": "default"}}


def build_prompt(seed, filename_prefix, unet_name="z_image_turbo_bf16.safetensors", unet_loader="UNETLoader",
                 clip_name="qwen_3_4b.safetensors", clip_loader="CLIPLoader",
                 steps=8, width=1024, height=1024):
    return {
        "30": _clip_node(clip_name, clip_loader),
        "29": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "28": _unet_node(unet_name, unet_loader),
        "27": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["30", 0], "text": PROMPT_TEXT}},
        "33": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["27", 0]}},
        "13": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "11": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["28", 0], "shift": 3.0}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["11", 0],
                "positive": ["27", 0],
                "negative": ["33", 0],
                "latent_image": ["13", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["29", 0]}},
        "99": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix}},
    }


def post_json(server, path, payload, timeout=30):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(f"http://{server}{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def get_json(server, path, timeout=30):
    with urllib.request.urlopen(f"http://{server}{path}", timeout=timeout) as response:
        return json.loads(response.read())


def queue_prompt(server, prompt, client_id):
    return post_json(server, "/prompt", {"prompt": prompt, "client_id": client_id})["prompt_id"]


def wait_for_prompt(server, prompt_id, timeout_seconds):
    start = time.time()
    while True:
        history = get_json(server, f"/history/{prompt_id}")
        if prompt_id in history:
            item = history[prompt_id]
            status = item.get("status", {})
            return {
                "prompt_id": prompt_id,
                "wall_seconds": time.time() - start,
                "status": status,
                "outputs": sorted(item.get("outputs", {}).keys()),
            }
        if time.time() - start > timeout_seconds:
            raise TimeoutError(f"Timed out waiting for prompt {prompt_id}")
        time.sleep(5)


def run_once(server, seed, label, timeout_seconds, unet_name="z_image_turbo_bf16.safetensors", unet_loader="UNETLoader",
             clip_name="qwen_3_4b.safetensors", clip_loader="CLIPLoader", steps=8, width=1024, height=1024):
    client_id = str(uuid.uuid4())
    prompt = build_prompt(seed, f"zimage_warm_benchmark_{label}", unet_name=unet_name, unet_loader=unet_loader,
                          clip_name=clip_name, clip_loader=clip_loader, steps=steps, width=width, height=height)
    prompt_id = queue_prompt(server, prompt, client_id)
    return wait_for_prompt(server, prompt_id, timeout_seconds)


def main():
    parser = argparse.ArgumentParser(description="Run a warm Z-Image-Turbo benchmark against an already running ComfyUI server.")
    parser.add_argument("--server", default="127.0.0.1:8188")
    parser.add_argument("--mode-label", default="baseline")
    parser.add_argument("--output", default="D:/ComfyUI/cache/zimage_warm_benchmark.jsonl")
    parser.add_argument("--seed", type=int, default=123456789)
    parser.add_argument("--measured-runs", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--unet-name", default="z_image_turbo_bf16.safetensors")
    parser.add_argument("--unet-loader", default="UNETLoader", choices=["UNETLoader", "UnetLoaderGGUF"])
    parser.add_argument("--clip-name", default="qwen_3_4b.safetensors")
    parser.add_argument("--clip-loader", default="CLIPLoader", choices=["CLIPLoader", "CLIPLoaderGGUF"])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    args = parser.parse_args()

    def _do_run(seed, label, kind):
        result = run_once(args.server, seed, label, args.timeout_seconds,
                          unet_name=args.unet_name, unet_loader=args.unet_loader,
                          clip_name=args.clip_name, clip_loader=args.clip_loader,
                          steps=args.steps, width=args.width, height=args.height)
        result["run_kind"] = kind
        result["mode_label"] = args.mode_label
        result["unet_name"] = args.unet_name
        result["unet_loader"] = args.unet_loader
        result["clip_name"] = args.clip_name
        result["clip_loader"] = args.clip_loader
        result["steps"] = args.steps
        result["width"] = args.width
        result["height"] = args.height
        return result

    results = []
    results.append(_do_run(args.seed, f"{args.mode_label}_warmup", "warmup"))

    for index in range(args.measured_runs):
        results.append(_do_run(args.seed + index + 1, f"{args.mode_label}_measured_{index + 1}", "measured"))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
