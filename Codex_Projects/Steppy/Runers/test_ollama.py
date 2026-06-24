from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request


DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"


def call_ollama(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    num_predict: int,
    timeout: int,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "30s",
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return (body.get("message", {}).get("content") or "").strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive Ollama Gemma dialog.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--num-predict", type=int, default=800)
    parser.add_argument("--timeout", type=int, default=240)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    messages: list[dict[str, str]] = []

    print(f"Ollama dialog: model={args.model}")
    print("Commands: /exit, /quit, /reset, /history")

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            print("bye")
            break
        if user_text == "/reset":
            messages.clear()
            print("history cleared")
            continue
        if user_text == "/history":
            print(json.dumps(messages, indent=2))
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            answer = call_ollama(
                url=args.url,
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                num_predict=args.num_predict,
                timeout=args.timeout,
            )
        except urllib.error.URLError as exc:
            messages.pop()
            print(f"Could not reach Ollama at {args.url}: {exc}")
            continue

        messages.append({"role": "assistant", "content": answer})
        print(f"\nGemma> {answer}")


if __name__ == "__main__":
    main()
