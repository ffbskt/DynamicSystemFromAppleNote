import base64
import html
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROMPTS_PATH = ROOT / "prompts.json"
RESULTS_DIR = ROOT / "results"
RESULTS_JSON = RESULTS_DIR / "results.json"
REPORT_HTML = RESULTS_DIR / "report.html"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
#TEXT_MODELS = ["gemma3:270m", "gemma3:4b", "phi4-mini"]
TEXT_MODELS = [ "gemma3:4b", "phi4-mini"]

VISION_MODELS = ["gemma3:4b"]
MODEL_COMMENTS = {
    "gemma3:270m": "Tiny and fast. Good for setup checks, weak on accuracy and reasoning.",
    "gemma3:4b": "Much stronger than 270m and supports vision, but noticeably slower and heavier.",
    "phi4-mini": "Compact text-only model with stronger reasoning and math than tiny models; a good middle ground.",
}


def load_prompts():
    return json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))


def call_ollama(model, prompt, image_path=None):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if image_path is not None:
        payload["images"] = [base64.b64encode(image_path.read_bytes()).decode("utf-8")]
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed = time.perf_counter() - start
    return body, elapsed


def evaluate_case(model, case, modality):
    image_path = None
    if modality == "vision":
        image_path = ROOT / case["image"]
    body, elapsed = call_ollama(model=model, prompt=case["prompt"], image_path=image_path)
    text = body.get("response", "")
    expected = case.get("expected_contains", [])
    passed = all(token.lower() in text.lower() for token in expected) if expected else None

    return {
        "model": model,
        "modality": modality,
        "name": case["name"],
        "prompt": case["prompt"],
        "image": case.get("image"),
        "response": text,
        "expected_contains": expected,
        "passed": passed,
        "latency_sec": round(elapsed, 3),
        "eval_count": body.get("eval_count"),
        "eval_duration_ns": body.get("eval_duration"),
        "prompt_eval_count": body.get("prompt_eval_count"),
        "prompt_eval_duration_ns": body.get("prompt_eval_duration"),
    }


def build_report(results):
    rows = []
    latencies = [item["latency_sec"] for item in results] or [0.0]
    max_latency = max(latencies)
    listed_models = []
    for model in TEXT_MODELS + VISION_MODELS:
        if model not in listed_models:
            listed_models.append(model)

    model_notes = "".join(
        f'<li><strong>{html.escape(model)}</strong>: {html.escape(MODEL_COMMENTS.get(model, "No comment available."))}</li>'
        for model in listed_models
    )

    for item in results:
        latency_pct = 0 if max_latency == 0 else (item["latency_sec"] / max_latency) * 100
        passed = item["passed"]
        status = "n/a" if passed is None else ("pass" if passed else "fail")
        rows.append(
            f"""
            <tr>
              <td>{html.escape(item["model"])}</td>
              <td>{html.escape(item["modality"])}</td>
              <td>{html.escape(item["name"])}</td>
              <td><div class="bar-wrap"><div class="bar" style="width:{latency_pct:.1f}%"></div></div> {item["latency_sec"]:.3f}s</td>
              <td>{html.escape(status)}</td>
              <td><pre>{html.escape(item["prompt"])}</pre></td>
              <td><pre>{html.escape(item["image"] or "-")}</pre></td>
              <td><pre>{html.escape(item["response"])}</pre></td>
            </tr>
            """
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Local Model Benchmark</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 32px;
      background: #f6f1e8;
      color: #1e1b18;
    }}
    h1 {{
      margin-bottom: 8px;
    }}
    .meta {{
      margin-bottom: 24px;
      color: #5d5148;
    }}
    .notes {{
      margin: 0 0 24px 0;
      padding: 16px 20px;
      background: #fff7ec;
      border: 1px solid #d8cdc1;
    }}
    .notes ul {{
      margin: 8px 0 0 18px;
      padding: 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: #fffdfa;
    }}
    th, td {{
      border: 1px solid #d8cdc1;
      padding: 10px;
      vertical-align: top;
      text-align: left;
    }}
    th {{
      background: #efe3d3;
    }}
    pre {{
      margin: 0;
      white-space: pre-wrap;
      word-wrap: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
    }}
    .bar-wrap {{
      width: 220px;
      height: 12px;
      background: #eadbc8;
      border-radius: 999px;
      overflow: hidden;
      display: inline-block;
      vertical-align: middle;
      margin-right: 8px;
    }}
    .bar {{
      height: 100%;
      background: linear-gradient(90deg, #2f7d66, #d1903d);
    }}
  </style>
</head>
<body>
  <h1>Local Model Benchmark</h1>
  <div class="meta">Models: {html.escape(", ".join(listed_models))} | Cases: {len(results)} | Generated at: {html.escape(time.strftime("%Y-%m-%d %H:%M:%S"))}</div>
  <div class="notes">
    <strong>Available Models</strong>
    <ul>{model_notes}</ul>
  </div>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Mode</th>
        <th>Test</th>
        <th>Latency</th>
        <th>Status</th>
        <th>Prompt</th>
        <th>Image</th>
        <th>Response</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    REPORT_HTML.write_text(page, encoding="utf-8")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts()
    results = []

    try:
        for model in TEXT_MODELS:
            for case in prompts["text_cases"]:
                print(f"Running {case['name']} on {model}...")
                results.append(evaluate_case(model=model, case=case, modality="text"))

        for model in VISION_MODELS:
            for case in prompts["vision_cases"]:
                print(f"Running {case['name']} on {model}...")
                results.append(evaluate_case(model=model, case=case, modality="vision"))
    except urllib.error.URLError as exc:
        raise SystemExit(
            "Could not reach Ollama at http://127.0.0.1:11434. "
            "Start it with ./start_ollama.sh first."
        ) from exc

    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    build_report(results)
    print(f"Saved {RESULTS_JSON}")
    print(f"Saved {REPORT_HTML}")


if __name__ == "__main__":
    main()
