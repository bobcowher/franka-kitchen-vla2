"""Download the v2 Franka Kitchen dataset from Hugging Face into dataset/.

Usage:
  python scripts/download_dataset.py                         # all 5 tasks (~17 GB)
  python scripts/download_dataset.py --tasks microwave       # single task (~3.4 GB)
"""
import argparse
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download

DATASET_REPO_ID = "robertcowher/franka-kitchen-vla-youtube-1.0"
AVAILABLE_TASKS = (
    "close_slide_cabinet",
    "hinge_cabinet",
    "microwave",
    "slide_cabinet",
    "top_burner",
)

parser = argparse.ArgumentParser(description="Download Franka Kitchen VLA dataset shards from Hugging Face.")
parser.add_argument("--repo-id", default=DATASET_REPO_ID, help=f"Hugging Face dataset repo (default: {DATASET_REPO_ID})")
parser.add_argument("--output-dir", default="dataset", help="Destination directory (default: dataset)")
parser.add_argument(
    "--tasks",
    nargs="+",
    choices=AVAILABLE_TASKS,
    help="Subset of task folders to download (default: all 5 tasks)",
)
args = parser.parse_args()

allow_patterns = [f"{task}/*.npz" for task in args.tasks] if args.tasks else ["*/*.npz"]
path = snapshot_download(
    repo_id=args.repo_id,
    repo_type="dataset",
    local_dir=args.output_dir,
    allow_patterns=allow_patterns,
)
print(f"Dataset downloaded to {path}")
