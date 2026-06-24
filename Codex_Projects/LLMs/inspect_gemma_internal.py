import argparse
from typing import List, Sequence


def fail_missing_dependency(package_name: str) -> None:
    raise SystemExit(
        f"Missing dependency: {package_name}. Install the required packages first, for example:\n"
        f"  python3 -m pip install torch transformers sentencepiece"
    )


try:
    import torch
except ImportError:
    fail_missing_dependency("torch")

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    fail_missing_dependency("transformers")


DEFAULT_MODEL = "google/gemma-3-270m-it"


def format_shape(values: torch.Tensor) -> str:
    return "(" + ", ".join(str(dim) for dim in values.shape) + ")"


def summarize_tensor(name: str, values: torch.Tensor) -> None:
    flat = values.detach().float().reshape(-1)
    sample_count = min(10, flat.numel())
    sample_values = ", ".join(f"{flat[i].item():.5f}" for i in range(sample_count))
    mean_value = flat.mean().item() if flat.numel() else float("nan")
    std_value = flat.std(unbiased=False).item() if flat.numel() else float("nan")
    print(f"{name}:")
    print(f"  shape={format_shape(values)}")
    print(f"  first_10=[{sample_values}]")
    print(f"  mean={mean_value:.6f}")
    print(f"  std={std_value:.6f}")


def safe_decode(tokenizer, token_ids: Sequence[int]) -> List[str]:
    decoded = []
    for token_id in token_ids:
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        decoded.append(text.replace("\n", "\\n"))
    return decoded


def top_k_tokens(logits: torch.Tensor, tokenizer, top_k: int) -> List[str]:
    probabilities = torch.softmax(logits, dim=-1)
    top_probs, top_ids = torch.topk(probabilities, k=top_k, dim=-1)
    token_ids = top_ids.tolist()
    pieces = safe_decode(tokenizer, token_ids)
    result = []
    for token_id, piece, prob in zip(token_ids, pieces, top_probs.tolist()):
        result.append(f"{repr(piece)} id={token_id} p={prob:.4f}")
    return result


def build_prompt(tokenizer, user_text: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": user_text}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return user_text


def inspect_once(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float, top_k: int) -> None:
    device = next(model.parameters()).device
    rendered_prompt = build_prompt(tokenizer, prompt)
    encoded = tokenizer(rendered_prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        inputs_embeds = model.get_input_embeddings()(input_ids)
        first_pass = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=True,
            return_dict=True,
        )

    prompt_tokens = safe_decode(tokenizer, input_ids[0].tolist())
    print("Prompt tokens:")
    print("  " + " | ".join(repr(token) for token in prompt_tokens))
    print()
    summarize_tensor("Input token embeddings", inputs_embeds)
    print()
    summarize_tensor("Last hidden state for prompt", first_pass.hidden_states[-1])
    print()

    generated_ids = input_ids
    generated_attention_mask = attention_mask
    past_key_values = first_pass.past_key_values
    if temperature > 0:
        next_logits = first_pass.logits[:, -1, :] / temperature
    else:
        next_logits = first_pass.logits[:, -1, :]
    generated_token_ids: List[int] = []

    print("Generation steps:")
    for step_idx in range(max_new_tokens):
        top_entries = top_k_tokens(next_logits[0], tokenizer, top_k=top_k)
        if temperature <= 0:
            next_token_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probabilities = torch.softmax(next_logits, dim=-1)
            next_token_id = torch.multinomial(probabilities, num_samples=1)

        token_id = int(next_token_id.item())
        token_text = safe_decode(tokenizer, [token_id])[0]
        print(
            f"  step={step_idx + 1} token={repr(token_text)} id={token_id} "
            f"top_{top_k}=[{'; '.join(top_entries)}]"
        )

        generated_token_ids.append(token_id)
        next_attention = torch.ones((1, 1), dtype=generated_attention_mask.dtype, device=device)

        with torch.no_grad():
            step_output = model(
                input_ids=next_token_id,
                attention_mask=torch.cat([generated_attention_mask, next_attention], dim=1),
                past_key_values=past_key_values,
                output_hidden_states=True,
                use_cache=True,
                return_dict=True,
            )

        generated_ids = torch.cat([generated_ids, next_token_id], dim=1)
        generated_attention_mask = torch.cat([generated_attention_mask, next_attention], dim=1)
        past_key_values = step_output.past_key_values
        if temperature > 0:
            next_logits = step_output.logits[:, -1, :] / temperature
        else:
            next_logits = step_output.logits[:, -1, :]

        if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
            print("  reached eos token, stopping generation")
            print()
            summarize_tensor("Decoder hidden state for final generated token", step_output.hidden_states[-1])
            break
    else:
        print()
        summarize_tensor("Decoder hidden state for final generated token", step_output.hidden_states[-1])

    full_text = tokenizer.decode(generated_ids[0], skip_special_tokens=False)
    answer_text = tokenizer.decode(generated_token_ids, skip_special_tokens=False)

    print()
    print("Full decoded text:")
    print(full_text)
    print()
    print("Assistant continuation:")
    print(answer_text)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Inspect Gemma generation internals: full output, token embedding summaries, "
            "last hidden state summaries, and top-k next-token candidates."
        )
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model id or local model path. Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="User prompt to send to the model.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=40,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature. Use 0 for greedy decoding.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many candidate next tokens to display.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive")
    if args.temperature < 0:
        raise SystemExit("--temperature must be >= 0")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading model: {args.model}")
    print(f"Device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()
    print()

    inspect_once(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
