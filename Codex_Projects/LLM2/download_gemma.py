import os
from pathlib import Path

from huggingface_hub.errors import GatedRepoError
from huggingface_hub import snapshot_download


MODEL_ID = "google/gemma-3-270m-it"
ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "models" / "google_gemma-3-270m-it"


def main():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    print(f"Downloading {MODEL_ID}")
    print(f"Target directory: {LOCAL_DIR}")
    try:
        path = snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(LOCAL_DIR),
            local_dir_use_symlinks=False,
            token=token,
            resume_download=True,
        )
    except GatedRepoError as exc:
        raise SystemExit(
            "Gemma download is blocked by Hugging Face access control.\n"
            "1. Sign in to Hugging Face.\n"
            "2. Open https://huggingface.co/google/gemma-3-270m-it and accept Google's Gemma license.\n"
            "3. Create or reuse a Hugging Face access token.\n"
            "4. Run: export HF_TOKEN=your_token_here\n"
            "5. Re-run: python download_gemma.py"
        ) from exc
    print(f"Download completed: {path}")


if __name__ == "__main__":
    main()
