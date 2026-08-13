import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, login

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

REPO_ID = "antbaez/sycophancy-mech"
REPO_TYPE = "dataset"

api = HfApi()

repo_files = [
    f for f in api.list_repo_files(repo_id=REPO_ID, repo_type=REPO_TYPE)
    if f.endswith(".pkl") and "social" not in f
]

local_base = Path(".")

for path_in_repo in sorted(repo_files):
    local_path = local_base / path_in_repo
    local_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path_in_repo} -> {local_path}")
    hf_hub_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        filename=path_in_repo,
        local_dir=str(local_base),
    )
    print(f"  Done.")

print(f"\nAll {len(repo_files)} files downloaded from {REPO_ID}.")
