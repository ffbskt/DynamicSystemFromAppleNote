# LLM2: Direct Gemma 3 270M With Transformers

This workspace runs `google/gemma-3-270m-it` directly with Python scripts and `transformers`, without Ollama.

## Files

- `download_gemma.py`: download the model, tokenizer, and config into a local cache folder
- `run_gemma.py`: run one prompt and print the response
- `benchmark_gemma.py`: run a few prompts and report latency and token speed
- `requirements.txt`: Python dependencies used in the virtualenv

## Virtualenv

Activate the local environment:

```bash
source .venv/bin/activate
```

## Important note about access

Gemma on Hugging Face requires accepting Google's Gemma license before model file downloads work.

Model id used here:

- `google/gemma-3-270m-it`

If you have a Hugging Face token, export it first:

```bash
export HF_TOKEN=your_token_here
```

Then download the model:

```bash
python download_gemma.py
```

Run one prompt:

```bash
python run_gemma.py --prompt "Explain transformers simply."
```

Run the benchmark:

```bash
python benchmark_gemma.py
```

## Local cache

Downloaded files are stored under:

- `models/google_gemma-3-270m-it`

The scripts prefer the local copy after it is downloaded.
