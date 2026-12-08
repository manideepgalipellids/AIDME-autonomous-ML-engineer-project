"""Deploy the public demo to a Hugging Face Space (Docker).

Usage:
    pip install huggingface_hub
    python scripts/deploy_space.py YOUR_HF_USERNAME/aidme

The first run asks for a Hugging Face access token with "write" permission
(https://huggingface.co/settings/tokens) unless HF_TOKEN is set. The Space is
created if it does not exist, then the code is uploaded and the Space rebuilds.
The Space gets its own README (docs/space_README.md) with the settings Hugging
Face needs, so the GitHub README stays unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token, login

ROOT = Path(__file__).resolve().parents[1]
IGNORE = [
    ".git/*", ".venv/*", "data/*", "mlruns/*", "**/__pycache__/*", ".pytest_cache/*",
    "*.db", ".env", "docs/*", "README.md", ".DS_Store", "**/.DS_Store",
]


def main() -> None:
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("Usage: python scripts/deploy_space.py YOUR_HF_USERNAME/aidme")
    repo_id = sys.argv[1]
    if get_token() is None:
        login()  # asks for the token once and stores it
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT), repo_id=repo_id, repo_type="space",
        ignore_patterns=IGNORE, commit_message="Deploy AIDME demo",
    )
    api.upload_file(
        path_or_fileobj=str(ROOT / "docs" / "space_README.md"), path_in_repo="README.md",
        repo_id=repo_id, repo_type="space", commit_message="Space README",
    )
    print(f"Uploaded. The Space builds for a few minutes: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
