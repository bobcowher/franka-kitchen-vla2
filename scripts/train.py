"""Experiment only: train.py's recipe on lab's v2 task folders. Env: TASK_DIRS (colon-separated)."""
import glob
import os
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from franka_kitchen_data.camera_jitter import CameraJitter
from franka_kitchen_data.dataset import _open

DATA = "/data/datasets/franka-kitchen-v2"
COPIES = 2  # camera-jittered copies of every demo
task_dirs = os.environ["TASK_DIRS"].split(":")
steps = sum(len(_open(f)["action"]) for d in task_dirs for f in glob.glob(f"{DATA}/{d}/**/*.npz", recursive=True))
print(f"Training on {task_dirs}: {steps} steps, {steps * (COPIES + 1)} rows with jitter", flush=True)

# Agent jitters its own data_path; the other folders get their own renderer, seeded apart so poses don't repeat.
agent = Agent(data_path=f"{DATA}/{task_dirs[0]}", max_buffer_size=steps * (COPIES + 1), grad_accum_steps=2,
              camera_jitter_copies=COPIES)
for seed, task_dir in enumerate(task_dirs[1:], start=1):
    jitter = CameraJitter(copies=COPIES, image_size=agent.image_size, seed=seed)
    agent.dataset.load_data(path=f"{DATA}/{task_dir}", jitter=jitter)
    jitter.close()

agent.train(epochs=10000, batch_size=64)
