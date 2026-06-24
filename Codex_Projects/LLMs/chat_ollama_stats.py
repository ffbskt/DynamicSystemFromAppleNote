import argparse
import json
import subprocess
import textwrap
import time
import urllib.error
import urllib.request


DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "gemma3:270m"


def format_bytes(num_bytes):
    if num_bytes is None:
        return "n/a"
    value = float(num_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def format_ns(num_ns):
    if not num_ns:
        return "n/a"
    seconds = num_ns / 1_000_000_000
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.3f} s"


def get_ollama_process_stats():
    try:
        completed = subprocess.run(
            [
                "ps",
                "-axo",
                "pid=,ppid=,%cpu=,rss=,command=",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []

    stats = []
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 4)
        if len(parts) != 5:
            continue
        pid, ppid, cpu_pct, rss_kb, command = parts
        command_lower = command.lower()
        if "ollama" not in command_lower and "llama" not in command_lower:
            continue
        try:
            stats.append(
                {
                    "pid": int(pid),
                    "ppid": int(ppid),
                    "cpu_pct": float(cpu_pct),
                    "rss_bytes": int(rss_kb) * 1024,
                    "command": command,
                }
            )
        except ValueError:
            continue
    return sorted(stats, key=lambda item: item["rss_bytes"], reverse=True)


def call_ollama(url, model, messages):
    payload = {
        "model": model,
        "messages": messages,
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


def print_help():
    print("Commands:")
    print("  /help      Show this help")
    print("  /clear     Reset chat history")
    print("  /stats     Show current Ollama process snapshot")
    print("  /model X   Switch to model X for the next turns")
    print("  /exit      Quit")


def print_process_stats(stats):
    if not stats:
        print("Ollama processes: none detected")
        return

    print("Ollama processes:")
    for item in stats[:5]:
        short_command = textwrap.shorten(item["command"], width=80, placeholder="...")
        print(
            f"  pid={item['pid']} cpu={item['cpu_pct']:.1f}% "
            f"rss={format_bytes(item['rss_bytes'])} cmd={short_command}"
        )


def print_response_stats(body, elapsed, before_stats, after_stats):
    message = body.get("message", {})
    content = (message.get("content") or "").strip()
    print()
    print("Model:")
    print(content or "[empty response]")
    print()
    print("Stats:")
    print(f"  wall_time: {elapsed:.3f} s")
    print(f"  total_duration: {format_ns(body.get('total_duration'))}")
    print(f"  load_duration: {format_ns(body.get('load_duration'))}")
    print(f"  prompt_eval_count: {body.get('prompt_eval_count', 'n/a')}")
    print(f"  prompt_eval_duration: {format_ns(body.get('prompt_eval_duration'))}")
    print(f"  eval_count: {body.get('eval_count', 'n/a')}")
    print(f"  eval_duration: {format_ns(body.get('eval_duration'))}")

    eval_count = body.get("eval_count")
    eval_duration = body.get("eval_duration")
    if eval_count and eval_duration:
        tokens_per_second = eval_count / (eval_duration / 1_000_000_000)
        print(f"  generation_speed: {tokens_per_second:.2f} tok/s")

    if before_stats or after_stats:
        before_total_rss = sum(item["rss_bytes"] for item in before_stats)
        after_total_rss = sum(item["rss_bytes"] for item in after_stats)
        peak_cpu = max((item["cpu_pct"] for item in after_stats), default=0.0)
        print(f"  ollama_rss_before: {format_bytes(before_total_rss)}")
        print(f"  ollama_rss_after: {format_bytes(after_total_rss)}")
        print(f"  ollama_rss_delta: {format_bytes(after_total_rss - before_total_rss)}")
        print(f"  ollama_peak_cpu_snapshot: {peak_cpu:.1f}%")

    print_process_stats(after_stats)
    print()


def run_chat(model, url):
    print(f"Chatting with model: {model}")
    print("Type /help for commands.")
    print()

    messages = []
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return

        if not user_text:
            continue
        if user_text == "/exit":
            print("Exiting.")
            return
        if user_text == "/help":
            print_help()
            continue
        if user_text == "/clear":
            messages.clear()
            print("Chat history cleared.")
            continue
        if user_text == "/stats":
            print_process_stats(get_ollama_process_stats())
            continue
        if user_text.startswith("/model "):
            new_model = user_text.split(None, 1)[1].strip()
            if not new_model:
                print("Please provide a model name, for example: /model gemma3:4b")
                continue
            model = new_model
            messages.clear()
            print(f"Switched to model: {model}")
            print("Chat history cleared.")
            continue

        messages.append({"role": "user", "content": user_text})
        before_stats = get_ollama_process_stats()
        try:
            body, elapsed = call_ollama(url=url, model=model, messages=messages)
        except urllib.error.URLError as exc:
            raise SystemExit(
                "Could not reach Ollama at http://127.0.0.1:11434. "
                "Start it with ./start_ollama.sh first."
            ) from exc

        assistant_text = body.get("message", {}).get("content", "")
        messages.append({"role": "assistant", "content": assistant_text})
        after_stats = get_ollama_process_stats()
        print_response_stats(body=body, elapsed=elapsed, before_stats=before_stats, after_stats=after_stats)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simple terminal chat for a local Ollama model with per-answer stats."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name. Default: {DEFAULT_MODEL}")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Ollama chat API URL. Default: {DEFAULT_URL}")
    return parser.parse_args()


def main():
    args = parse_args()
    run_chat(model=args.model, url=args.url)


if __name__ == "__main__":
    main()
