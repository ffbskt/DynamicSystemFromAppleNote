import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "google/gemma-3-270m-it"
ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "models" / "google_gemma-3-270m-it"
RUN_CONFIGS = [
    {"name": "gemma_1", "seed": 7, "temperature": 0.7},
    {"name": "gemma_2", "seed": 21, "temperature": 1.0},
    {"name": "gemma_3", "seed": 99, "temperature": 1.3},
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


def format_token(token_text):
    visible = token_text.encode("unicode_escape").decode("ascii")
    return visible or "<empty>"


def set_seed(seed, device):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)


def sample_next_token(probabilities):
    return torch.multinomial(probabilities, num_samples=1)


def run_single_model(model, tokenizer, prompt, device, max_new_tokens, seed, temperature):
    set_seed(seed, device)

    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    attention_mask = torch.ones_like(input_ids, device=device)

    eos_token_ids = model.generation_config.eos_token_id
    if eos_token_ids is None:
        eos_token_ids = []
    elif isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]

    generated_token_ids = []
    token_rows = []
    safe_temperature = max(temperature, 1e-5)

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            next_token_logits = outputs.logits[:, -1, :] / safe_temperature
            next_token_probs = torch.softmax(next_token_logits, dim=-1)
            top_probs, top_ids = torch.topk(next_token_probs, k=3, dim=-1)

            next_token_id = sample_next_token(next_token_probs)
            token_id = next_token_id.item()

            generated_token_ids.append(token_id)
            chosen_text = format_token(tokenizer.decode([token_id], skip_special_tokens=True))
            options = []
            for option_id, option_prob in zip(top_ids[0].tolist(), top_probs[0].tolist()):
                option_text = format_token(tokenizer.decode([option_id], skip_special_tokens=True))
                options.append(f"'{option_text}' {option_prob:.4f}")
            token_rows.append((chosen_text, options))

            input_ids = torch.cat([input_ids, next_token_id], dim=-1)
            next_attention = torch.ones((1, 1), dtype=attention_mask.dtype, device=device)
            attention_mask = torch.cat([attention_mask, next_attention], dim=-1)

            if token_id in eos_token_ids:
                break

    elapsed = time.perf_counter() - start
    response_text = tokenizer.decode(generated_token_ids, skip_special_tokens=True).strip()
    return response_text, token_rows, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        default="if 12 + 11 = 23 and if x = 11 + 1, could you make a logic chain how much 12 + x",
    )
    parser.add_argument("--max-new-tokens", type=int, default=220)
    args = parser.parse_args()

    source = model_source()
    device = choose_device()
    dtype = choose_dtype(device)

    print(f"Loading model from: {source}")
    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    if source == MODEL_ID:
        print(
            "Note: local model files were not found. This script will only work if "
            "you already have Gemma access on Hugging Face and HF_TOKEN is configured."
        )

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()

    print("\n=== Prompt ===")
    print(args.prompt)

    current_prompt = args.prompt
    previous_answers = []

    for config in RUN_CONFIGS:
        response_text, token_rows, elapsed = run_single_model(
            model=model,
            tokenizer=tokenizer,
            prompt=current_prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            seed=config["seed"],
            temperature=config["temperature"],
        )

        print(f"\n=== {config['name']} ===")
        print(f"Seed: {config['seed']}")
        print(f"Temperature: {config['temperature']}")
        print("\nUsed prompt:")
        print(current_prompt)
        print("\nResponse:")
        print(response_text)
        print("\nTop 3 token stats:")
        for index, (chosen_text, options) in enumerate(token_rows, start=1):
            print(f"{index:02d} | answer='{chosen_text}' | options: {', '.join(options)}")
        print("\nStats:")
        print(f"Elapsed seconds: {elapsed:.3f}")

        previous_answers.append(f"{config['name']}: {response_text}")
        current_prompt = (
            "Check previous answers and make correct statement.\n\n"
            f"Original question:\n{args.prompt}\n\n"
            "Previous answers:\n"
            + "\n".join(previous_answers)
        )


if __name__ == "__main__":
    main()
