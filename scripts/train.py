"""Experiment only: train.py's recipe on lab's v2 task folders. Env: TASK_DIRS (colon-separated)."""
import glob
import os
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from camera_jitter import CameraJitter
from dataset import _open

DATA = "/data/datasets/franka-kitchen-v2"
COPIES = 2  # camera-jittered copies of every demo
task_dirs = os.environ["TASK_DIRS"].split(":")
steps = sum(len(_open(f)["action"]) for d in task_dirs for f in glob.glob(f"{DATA}/{d}/**/*.npz", recursive=True))
print(f"Training on {task_dirs}: {steps} steps, {steps * (COPIES + 1)} rows with jitter", flush=True)

# Jitter is added after every folder is loaded, since Agent only jitters its own data_path.
agent = Agent(data_path=f"{DATA}/{task_dirs[0]}", max_buffer_size=steps * (COPIES + 1), grad_accum_steps=2)
for task_dir in task_dirs[1:]:
    agent.dataset.load_data(path=f"{DATA}/{task_dir}")
jitter = CameraJitter(image_size=agent.image_size)
agent.dataset.add_camera_jitter(jitter, COPIES)
jitter.close()

agent.train(epochs=10000, batch_size=64)
