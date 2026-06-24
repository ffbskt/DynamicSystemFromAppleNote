import argparse
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer


MODEL_ID = "google/gemma-4-E2B-it"
ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "models" / "google_gemma-4-E2B-it"


def choose_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def choose_dtype(device):
    if device == "cuda":
        return torch.float16
    return torch.float32


def model_source():
    if LOCAL_DIR.exists() and any(LOCAL_DIR.iterdir()):
        return str(LOCAL_DIR)
    return MODEL_ID


def load_stack(source, dtype):
    config = AutoConfig.from_pretrained(source)
    if config.model_type == "gemma4":
        processor = AutoProcessor.from_pretrained(source)
        model = AutoModelForImageTextToText.from_pretrained(source, torch_dtype=dtype)
        return processor, model, True

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype)
    return tokenizer, model, False


def build_inputs(text_io, prompt, device, uses_processor):
    if uses_processor:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        batch = text_io.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        return {key: value.to(device) for key, value in batch.items()}

    messages = [{"role": "user", "content": prompt}]
    input_ids = text_io.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    attention_mask = torch.ones_like(input_ids, device=device)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def decode_output(text_io, output_ids, prompt_length):
    tokenizer = text_io.tokenizer if hasattr(text_io, "tokenizer") else text_io
    answer_ids = output_ids[0][prompt_length:]
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="Prompt to run. Use multiple times for multiple questions.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    prompts = args.prompts or [
        "What is 2 + 2? Answer briefly.",
        "What is the capital of France? Answer briefly.",
        "Finish this sequence: 2, 4, 6, 8, ...",
    ]

    source = model_source()
    device = choose_device()
    dtype = choose_dtype(device)

    print(f"Model: {source}")
    print(f"Device: {device}")

    load_start = time.perf_counter()
    text_io, model, uses_processor = load_stack(source, dtype)
    model.to(device)
    model.eval()
    load_elapsed = time.perf_counter() - load_start
    print(f"Load seconds: {load_elapsed:.3f}")

    total_start = time.perf_counter()
    for index, prompt in enumerate(prompts, start=1):
        infer_start = time.perf_counter()
        inputs = build_inputs(text_io, prompt, device, uses_processor)
        prompt_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        infer_elapsed = time.perf_counter() - infer_start
        answer = decode_output(text_io, output_ids, prompt_length)
        print(f"\nQuestion {index}: {prompt}")
        print(f"Answer {index}: {answer}")
        print(f"Generation seconds {index}: {infer_elapsed:.3f}")

    total_elapsed = time.perf_counter() - total_start
    print(f"\nTotal generation seconds: {total_elapsed:.3f}")


if __name__ == "__main__":
    main()
