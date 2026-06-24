from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_ID = "google/gemma-4-E4B-it"
ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "models" / "google_gemma-4-E4B-it"


def main():
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {MODEL_ID}")
    print(f"Target directory: {LOCAL_DIR}")
    path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(LOCAL_DIR),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(f"Download completed: {path}")


if __name__ == "__main__":
    main()
