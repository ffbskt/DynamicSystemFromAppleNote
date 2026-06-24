import argparse
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer


MODEL_ID = "google/gemma-4-E2B-it"
ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "models" / "google_gemma-4-E2B-it"

def choose_device(requested_device="auto"):
    if requested_device == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        raise SystemExit("Requested device 'mps' but MPS is not available in this runtime.")
    if requested_device == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        raise SystemExit("Requested device 'cuda' but CUDA is not available in this runtime.")
    if requested_device == "cpu":
        return "cpu"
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


def local_dir_for_model(model_name):
    return ROOT / "models" / model_name.replace("/", "_")


def model_source_for(model_name):
    local_dir = local_dir_for_model(model_name)
    if local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir)
    if model_name == MODEL_ID:
        return model_source()
    return model_name


def format_token(token_text):
    visible = token_text.encode("unicode_escape").decode("ascii")
    return visible or "<empty>"


def load_text_stack(source, dtype):
    config = AutoConfig.from_pretrained(source)
    if config.model_type == "gemma4":
        processor = AutoProcessor.from_pretrained(source)
        model = AutoModelForImageTextToText.from_pretrained(source, torch_dtype=dtype)
        return processor, model, True

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype)
    return tokenizer, model, False


def build_chat_inputs(text_io, prompt, device, uses_processor):
    if uses_processor:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        batch = text_io.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
    else:
        messages = [{"role": "user", "content": prompt}]
        input_ids = text_io.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(device)
        attention_mask = torch.ones_like(input_ids, device=device)
    return input_ids, attention_mask


def collect_eos_token_ids(model):
    eos_token_ids = model.generation_config.eos_token_id
    if eos_token_ids is None:
        return []
    if isinstance(eos_token_ids, int):
        return [eos_token_ids]
    return eos_token_ids


def append_token(input_ids, attention_mask, token_id):
    next_token_id = torch.tensor([[token_id]], dtype=input_ids.dtype, device=input_ids.device)
    input_ids = torch.cat([input_ids, next_token_id], dim=-1)
    next_attention = torch.ones((1, 1), dtype=attention_mask.dtype, device=attention_mask.device)
    attention_mask = torch.cat([attention_mask, next_attention], dim=-1)
    return input_ids, attention_mask


def text_tokenizer(text_io):
    return text_io.tokenizer if hasattr(text_io, "tokenizer") else text_io


def decode_token(text_io, token_id):
    return text_tokenizer(text_io).decode([token_id], skip_special_tokens=True)


def encode_text(text_io, text):
    return text_tokenizer(text_io).encode(text, add_special_tokens=False)


def decode_text(text_io, token_ids):
    return text_tokenizer(text_io).decode(token_ids, skip_special_tokens=True)


def generate_response(model, text_io, prompt, device, max_new_tokens, uses_processor):
    input_ids, attention_mask = build_chat_inputs(text_io, prompt, device, uses_processor)
    eos_token_ids = collect_eos_token_ids(model)

    start = time.perf_counter()
    generated_token_ids = []
    token_rows = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            next_token_logits = outputs.logits[:, -1, :]
            next_token_probs = torch.softmax(next_token_logits, dim=-1)
            top_probs, top_ids = torch.topk(next_token_probs, k=5, dim=-1)

            token_id = top_ids[:, :1].item()
            generated_token_ids.append(token_id)

            chosen_text = format_token(decode_token(text_io, token_id))
            options = []
            for option_id, option_prob in zip(top_ids[0].tolist(), top_probs[0].tolist()):
                option_text = format_token(decode_token(text_io, option_id))
                options.append(f"'{option_text}' {option_prob:.4f}")
            token_rows.append((chosen_text, options))

            input_ids, attention_mask = append_token(input_ids, attention_mask, token_id)
            if token_id in eos_token_ids:
                break

    elapsed = time.perf_counter() - start
    response_text = decode_text(text_io, generated_token_ids).strip()
    return response_text, token_rows, elapsed


def teacher_force_correct_response(model, text_io, prompt, correct_response, device, uses_processor):
    input_ids, attention_mask = build_chat_inputs(text_io, prompt, device, uses_processor)
    correct_token_ids = encode_text(text_io, correct_response)
    scored_rows = []

    start = time.perf_counter()
    with torch.no_grad():
        for index, correct_token_id in enumerate(correct_token_ids, start=1):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            next_token_logits = outputs.logits[:, -1, :]
            next_token_probs = torch.softmax(next_token_logits, dim=-1)
            top_probs, top_ids = torch.topk(next_token_probs, k=5, dim=-1)

            predicted_token_id = top_ids[:, :1].item()
            predicted_text = format_token(decode_token(text_io, predicted_token_id))
            correct_text = format_token(decode_token(text_io, correct_token_id))
            correct_prob = next_token_probs[0, correct_token_id].item()

            options = []
            for option_id, option_prob in zip(top_ids[0].tolist(), top_probs[0].tolist()):
                option_text = format_token(decode_token(text_io, option_id))
                options.append(f"'{option_text}' {option_prob:.4f}")

            scored_rows.append(
                {
                    "index": index,
                    "predicted_token": predicted_text,
                    "correct_token": correct_text,
                    "correct_prob": correct_prob,
                    "top_options": options,
                }
            )

            input_ids, attention_mask = append_token(input_ids, attention_mask, correct_token_id)

    elapsed = time.perf_counter() - start
    return scored_rows, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="if 12 + 11 = 23 and after 1 go 2 then 3, could you make a logic chain how much 12 + 12")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument(
        "--correct-response",
        default="x = 12, so 12 + x = 24.",
        help="Reference answer to score token by token with teacher forcing.",
    )
    args = parser.parse_args()

    source = model_source_for(args.model_id)
    device = choose_device(args.device)
    dtype = choose_dtype(device)

    print(f"Loading model from: {source}")
    print(f"Requested model: {args.model_id}")
    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    if source == args.model_id:
        print(
            "Note: local model files were not found. This script will only work if "
            "the model is reachable on Hugging Face from this environment."
        )

    text_io, model, uses_processor = load_text_stack(source, dtype)
    model.to(device)
    model.eval()

    response_text, token_rows, elapsed = generate_response(
        model=model,
        text_io=text_io,
        prompt=args.prompt,
        device=device,
        max_new_tokens=args.max_new_tokens,
        uses_processor=uses_processor,
    )
    teacher_rows, teacher_elapsed = teacher_force_correct_response(
        model=model,
        text_io=text_io,
        prompt=args.prompt,
        correct_response=args.correct_response,
        device=device,
        uses_processor=uses_processor,
    )

    print("\n=== Prompt ===")
    print(args.prompt)
    print("\n=== Response ===")
    print(response_text)
    print("\n=== Answer Tokens ===")
    for index, (chosen_text, options) in enumerate(token_rows, start=1):
        print(f"{index:02d} | answer='{chosen_text}' | options: {', '.join(options)}")
    print("\n=== Teacher Forced Correct Response ===")
    print(args.correct_response)
    print("\n=== Correct Token Probabilities ===")
    for row in teacher_rows:
        print(
            f"{row['index']:02d} | model='{row['predicted_token']}' | "
            f"correct='{row['correct_token']}' | correct_prob={row['correct_prob']:.4f} | "
            f"options: {', '.join(row['top_options'])}"
        )
    print("\n=== Stats ===")
    print(f"Elapsed seconds: {elapsed:.3f}")
    print(f"Teacher forcing seconds: {teacher_elapsed:.3f}")


if __name__ == "__main__":
    main()
