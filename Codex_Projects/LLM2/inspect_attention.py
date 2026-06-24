import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "google_gemma-3-270m-it"


def choose_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compact_token(token):
    token = token.replace("\n", "\\n")
    return token if len(token) <= 18 else token[:15] + "..."


def top_items(values, tokens, k=8):
    pairs = sorted(enumerate(values), key=lambda item: float(item[1]), reverse=True)
    return [(idx, compact_token(tokens[idx]), float(score)) for idx, score in pairs[:k]]


def print_top(title, values, tokens, k):
    print(f"\n{title}")
    for idx, token, score in top_items(values, tokens, k=k):
        print(f"  {idx:>3} {token!r:<20} {score:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Why do dogs run after cats?")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--layer", type=int, default=-1, help="Layer index to inspect; -1 means last layer.")
    parser.add_argument("--head", type=int, default=-1, help="Head index to inspect; -1 means average heads.")
    parser.add_argument(
        "--generate-tokens",
        type=int,
        default=0,
        help="Generate this many answer tokens first, then inspect the final generated token.",
    )
    args = parser.parse_args()

    device = choose_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    messages = [{"role": "user", "content": args.prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    if args.generate_tokens > 0:
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.generate_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        inputs = {
            "input_ids": generated_ids,
            "attention_mask": torch.ones_like(generated_ids),
        }
        print(f"Generated text: {tokenizer.decode(generated_ids[0], skip_special_tokens=True)!r}")

    input_ids = inputs["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    with torch.no_grad():
        out = model(**inputs, output_attentions=True, use_cache=False)

    attentions = out.attentions
    layer_idx = args.layer if args.layer >= 0 else len(attentions) + args.layer
    layer_attention = attentions[layer_idx][0].detach().cpu()

    # Shape is [heads, target_position, source_position].
    target_pos = layer_attention.shape[1] - 1
    if args.head >= 0:
        final_attention = layer_attention[args.head, target_pos]
        title = f"Layer {layer_idx}, head {args.head}: top source tokens for final token"
    else:
        final_attention = layer_attention[:, target_pos, :].mean(dim=0)
        title = f"Layer {layer_idx}, average heads: top source tokens for final token"

    print(f"Model: {MODEL_DIR}")
    print(f"Device: {device}")
    print(f"Prompt: {args.prompt!r}")
    print(f"Layers: {len(attentions)}")
    print(f"Heads in returned attention: {layer_attention.shape[0]}")
    print("\nSequence tokens:")
    for idx, token in enumerate(tokens):
        print(f"  {idx:>3}: {compact_token(token)!r}")

    print_top(title, final_attention, tokens, args.top_k)

    print("\nLayer-by-layer average dependency for the final token:")
    for idx, attn in enumerate(attentions):
        avg = attn[0].detach().cpu()[:, -1, :].mean(dim=0)
        best = top_items(avg, tokens, k=3)
        joined = ", ".join(f"{tok}={score:.3f}" for _, tok, score in best)
        print(f"  layer {idx:02d}: {joined}")


if __name__ == "__main__":
    main()
