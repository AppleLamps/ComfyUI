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


def build_prompt(seed, filename_prefix):
    return {
        "30": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
        "29": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "28": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "27": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["30", 0], "text": PROMPT_TEXT}},
        "33": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["27", 0]}},
        "13": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "11": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["28", 0], "shift": 3.0}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["11", 0],
                "positive": ["27", 0],
                "negative": ["33", 0],
                "latent_image": ["13", 0],
                "seed": seed,
                "steps": 8,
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


def run_once(server, seed, label, timeout_seconds):
    client_id = str(uuid.uuid4())
    prompt = build_prompt(seed, f"zimage_warm_benchmark_{label}")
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
    args = parser.parse_args()

    results = []
    warmup = run_once(args.server, args.seed, f"{args.mode_label}_warmup", args.timeout_seconds)
    warmup["run_kind"] = "warmup"
    warmup["mode_label"] = args.mode_label
    results.append(warmup)

    for index in range(args.measured_runs):
        measured = run_once(args.server, args.seed + index + 1, f"{args.mode_label}_measured_{index + 1}", args.timeout_seconds)
        measured["run_kind"] = "measured"
        measured["mode_label"] = args.mode_label
        results.append(measured)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps({"output": str(output), "results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
