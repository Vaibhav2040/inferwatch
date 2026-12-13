"""Push this repo to a Hugging Face Docker Space.

The Space builds the Dockerfile itself (including training on the MindBridge dataset),
so the deployed model is always reproducible from the commit.

Env: HF_TOKEN (write token), HF_SPACE (e.g. "username/inferwatch"), REPO_URL (optional).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["api", "ml", "dashboard", "Dockerfile", ".dockerignore", "requirements.txt", "requirements-train.txt"]
SKIP = {"node_modules", ".next", "out", "__pycache__", "tests"}

SPACE_README = """---
title: InferWatch
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: true
short_description: MindBridge model served with live latency + drift monitoring
---

Source code and docs: {repo}
"""


def main() -> None:
    space = os.environ["HF_SPACE"]
    repo = os.environ.get("REPO_URL", "")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for name in INCLUDE:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, dst / name, ignore=lambda _d, names: [n for n in names if n in SKIP])
            else:
                shutil.copy2(src, dst / name)
        (dst / "README.md").write_text(SPACE_README.format(repo=repo))
        api.upload_folder(folder_path=dst, repo_id=space, repo_type="space", commit_message="Deploy from GitHub Actions", delete_patterns=["*"])
    print(f"Deployed to https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
