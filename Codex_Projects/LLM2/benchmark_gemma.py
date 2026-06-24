import json
import time
from pathlib import Path

import psutil
import torch
from transformers import pipeline


MODEL_ID = "google/gemma-3-270m-it"
ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "models" / "google_gemma-3-270m-it"
RESULTS_PATH = ROOT / "benchmark_results.json"

PROMPTS = [
    "Explain transformers simply in 3 short sentences.",
    "What is 17 + 25? Reply with only the number.",
    "Write a short Python function that returns factorial(n).",
]


def choose_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def choose_dtype(device):
    if device == "cuda":
        return torch.float16
    if device == "mps":
        return torch.float32
    return torch.float32


def model_source():
    return str(LOCAL_DIR) if LOCAL_DIR.exists() and any(LOCAL_DIR.iterdir()) else MODEL_ID


def main():
    source = model_source()
    device = choose_device()
    dtype = choose_dtype(device)

    print(f"Loading model from: {source}")
    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    if source == MODEL_ID:
        print(
            "Note: local model files were not found. This benchmark will only work if "
            "you already have Gemma access on Hugging Face and HF_TOKEN is configured."
        )

    generator = pipeline(
        "text-generation",
        model=source,
        device_map=device,
        torch_dtype=dtype,
    )

    results = []
    process = psutil.Process()

    for prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt}]

        start_mem = process.memory_info().rss
        start = time.perf_counter()
        outputs = generator(
            messages,
            max_new_tokens=120,
            return_full_text=False,
            do_sample=False,
        )
        elapsed = time.perf_counter() - start
        end_mem = process.memory_info().rss

        generated = outputs[0]["generated_text"]
        if isinstance(generated, list):
            response_text = generated[-1].get("content", "")
        else:
            response_text = str(generated)

        result = {
            "prompt": prompt,
            "response": response_text,
            "elapsed_sec": round(elapsed, 3),
            "rss_start_mb": round(start_mem / (1024 * 1024), 1),
            "rss_end_mb": round(end_mem / (1024 * 1024), 1),
        }
        results.append(result)
        print(json.dumps(result, indent=2))

    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
