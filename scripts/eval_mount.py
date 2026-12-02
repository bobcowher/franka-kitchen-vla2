"""Experiment: deployment success when the wrist camera is bolted on slightly off the pose it trained from.

Env: CHECKPOINT_URL (a wrist policy checkpoint), WRIST_FOVY (its lens). Train wording only, ROLLOUTS per task per pose.
"""
import os
import sys
import urllib.request
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import DEPLOYED_SUCCESS, EVAL_TASKS, Agent
from tasks import TASKS
from wrist_camera import WristMount

ROLLOUTS = 20
# (name, shift in link6's frame in metres, rotation axis in the camera's frame, degrees).
POSES = [("base", (0, 0, 0), None, 0),
         ("up+2cm", (0, 0, 0.02), None, 0), ("down-2cm", (0, 0, -0.02), None, 0),
         ("fwd+2cm", (0, -0.02, 0), None, 0), ("back-2cm", (0, 0.02, 0), None, 0),
         ("left+1cm", (0.01, 0, 0), None, 0), ("right-1cm", (-0.01, 0, 0), None, 0),
         ("pitch+5", (0, 0, 0), (1, 0, 0), 5), ("pitch-5", (0, 0, 0), (1, 0, 0), -5),
         ("yaw+5", (0, 0, 0), (0, 1, 0), 5), ("yaw-5", (0, 0, 0), (0, 1, 0), -5),
         ("roll+5", (0, 0, 0), (0, 0, 1), 5), ("roll-5", (0, 0, 0), (0, 0, 1), -5)]


class MovedMount(WristMount):
    """A WristMount bolted on off its nominal pose by a fixed shift and rotation."""

    def __init__(self, fovy, shift, axis, degrees):
        super().__init__(fovy)
        self.shift = np.array(shift, dtype=float)
        self.axis = axis
        self.degrees = degrees

    def attach(self, model, offset=None, quat=None):
        offset = self.offset + self.shift
        quat = self.quat(self.offset)
        if self.axis is not None:
            error = np.zeros(4)
            mujoco.mju_axisAngle2Quat(error, np.array(self.axis, dtype=float), np.radians(self.degrees))
            mujoco.mju_mulQuat(quat, self.quat(self.offset), error)
        return super().attach(model, offset, quat)


fovy = float(os.environ["WRIST_FOVY"])
os.makedirs("checkpoints", exist_ok=True)
urllib.request.urlretrieve(os.environ["CHECKPOINT_URL"], "checkpoints/policy.pth")
agent = Agent(eval=True, max_buffer_size=1, wrist_fovy=fovy)
agent.vlm.load_the_model("checkpoints/policy.pth")

table = []
for name, shift, axis, degrees in POSES:
    agent.wrist = MovedMount(fovy, shift, axis, degrees)  # Agent.test builds each env with agent.wrist
    row = [name]
    for task in EVAL_TASKS:
        cell = [agent.test(task, TASKS[task]) for _ in range(ROLLOUTS)]
        row.append(f"{sum(r for r, _ in cell)}/{sum(s in DEPLOYED_SUCCESS for _, s in cell)}")
    print(f"  pose {name}: " + "  ".join(f"{t} {c}" for t, c in zip(EVAL_TASKS, row[1:])), flush=True)
    table.append(row)

print(f"\nreached/deployed per task, out of {ROLLOUTS}, {fovy:g} deg wrist")
print("| pose | " + " | ".join(EVAL_TASKS) + " |")
for row in table:
    print("| " + " | ".join(row) + " |")
