# Local Gemma with Ollama

This folder contains a self-contained local setup for running Gemma locally with Ollama.

Models used:

- `gemma3:270m`
- `gemma3:4b`

Workspace layout:

- `bin/ollama`: local symlink to the Ollama CLI inside `Ollama.app`
- `start_ollama.sh`: starts the local Ollama server
- `run_gemma.sh`: opens an interactive Gemma chat
- `test_prompt.sh`: sends one prompt from the command line
- `prompts.json`: text and vision benchmark cases
- `assets/vision_test.png`: local image used for recognition testing
- `benchmark_gemma.py`: runs text and vision tests and writes reports
- `chat_ollama_stats.py`: interactive terminal chat with per-answer latency, token, CPU, and memory stats
- `inspect_gemma_internal.py`: direct `transformers`-based inspector for full decoded output, hidden-state summaries, and top-k next-token candidates
- `results/`: generated benchmark artifacts

## Quick start

Start the Ollama server:

```bash
./start_ollama.sh
```

Run the model interactively:

```bash
./run_gemma.sh
```

Run the Python chat with stats:

```bash
python3 chat_ollama_stats.py --model gemma3:270m
```

Inspect direct model internals:

```bash
python3 inspect_gemma_internal.py --prompt "Explain transformers simply."
```

Test one prompt:

```bash
./test_prompt.sh "Explain transformers simply."
```

Run the benchmark suite:

```bash
python3 benchmark_gemma.py
```

Then open:

- `results/report.html`
- `results/results.json`

## Notes

- The first model pull is the slow part. After that, reuse is much faster.
- `gemma3:270m` is tiny and easy to run, but answer quality is limited.
- `gemma3:4b` is much larger, slower, and more capable.
- The vision test runs only on `gemma3:4b`.
