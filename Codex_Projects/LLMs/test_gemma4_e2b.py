import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "gemma4:e2b"
ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "log.json"


def load_log_as_string():
    with LOG_PATH.open(encoding="utf-8") as log_file:
        return json.dumps(json.load(log_file), indent=2)


TASK = (
    "There is a list of observations in an environment. Could you find whether "
    "the agent goes in a circle? A cycle could be repeated actions, repeated "
    "observations, or both. Give me a list of all 3 types of cycles in the log, "
    "and give the full action sequence from the log separated by spaces."
)

DEFAULT_PROMPTS = [TASK + "\n\nthis is log output:\n" + load_log_as_string()]


def call_ollama(url, model, prompt):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed = time.perf_counter() - started
    return body, elapsed


def format_ns(num_ns):
    if not num_ns:
        return "n/a"
    seconds = num_ns / 1_000_000_000
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.3f} s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--prompt", action="append", dest="prompts")
    args = parser.parse_args()

    prompts = args.prompts or DEFAULT_PROMPTS

    print(f"Model: {args.model}")
    print(f"URL: {args.url}")

    total_started = time.perf_counter()
    try:
        for index, prompt in enumerate(prompts, start=1):
            body, elapsed = call_ollama(url=args.url, model=args.model, prompt=prompt)
            answer = (body.get("message", {}).get("content") or "").strip()
            print(f"\nQuestion {index}: {prompt}")
            print(f"Answer {index}: {answer or '[empty response]'}")
            print(f"Wall seconds {index}: {elapsed:.3f}")
            print(f"Load duration {index}: {format_ns(body.get('load_duration'))}")
            print(f"Prompt eval count {index}: {body.get('prompt_eval_count', 'n/a')}")
            print(f"Eval count {index}: {body.get('eval_count', 'n/a')}")
            print(f"Eval duration {index}: {format_ns(body.get('eval_duration'))}")
            eval_count = body.get("eval_count")
            eval_duration = body.get("eval_duration")
            if eval_count and eval_duration:
                tokens_per_second = eval_count / (eval_duration / 1_000_000_000)
                print(f"Tokens/sec {index}: {tokens_per_second:.2f}")
    except urllib.error.URLError as exc:
        raise SystemExit(
            "Could not reach Ollama at http://127.0.0.1:11434. Start it with ./start_ollama.sh first."
        ) from exc

    total_elapsed = time.perf_counter() - total_started
    print(f"\nTotal wall seconds: {total_elapsed:.3f}")


if __name__ == "__main__":
    main()
