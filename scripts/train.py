"""Experiment only: wrist camera vs workspace view, no jitter. Env: TASK_DIRS (colon-separated), WRIST_FOVY (degrees; unset = workspace), CHECKPOINT_URL (runs eval_mount.py instead)."""
import glob
import os
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Experiment branch only: Beekeeper launches train.py, so a CHECKPOINT_URL makes it the mount-error eval instead.
if "CHECKPOINT_URL" in os.environ:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parent / "eval_mount.py"), run_name="__main__")
    sys.exit()

from agent import Agent
from franka_kitchen_data.dataset import _open
from wrist_camera import WristJitter, load_wrist_data

DATA = "/data/datasets/franka-kitchen-v2"
task_dirs = os.environ["TASK_DIRS"].split(":")
fovy = float(os.environ["WRIST_FOVY"]) if "WRIST_FOVY" in os.environ else None
steps = sum(len(_open(f)["action"]) for d in task_dirs for f in glob.glob(f"{DATA}/{d}/**/*.npz", recursive=True))
view = f"a {fovy:g} deg wrist camera" if fovy is not None else "the workspace camera"
print(f"Training on {task_dirs} from {view}: {steps} steps", flush=True)

# No jitter: one nominal render per demo, so 5000 steps as before camera jitter doubled them.
agent = Agent(data_path=f"{DATA}/{task_dirs[0]}", max_buffer_size=steps, grad_accum_steps=2, wrist_fovy=fovy)
for task_dir in task_dirs[1:]:
    if fovy is None:
        agent.dataset.load_data(path=f"{DATA}/{task_dir}")
    else:
        jitter = WristJitter(agent.wrist, copies=0, image_size=agent.image_size)
        load_wrist_data(agent.dataset, f"{DATA}/{task_dir}", jitter)
        jitter.close()

agent.train(epochs=5000, batch_size=64)
