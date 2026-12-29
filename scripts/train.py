import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent

# grad_accum 2: the done pass's gradient takes batch 64 to 24.8 GiB, over a 24 GB GPU.
# Pass camera_jitter_copies=2 (and epochs=10000) for camera-pose robustness on v2 shards.
agent = Agent(grad_accum_steps=2)

agent.train(epochs=5000, batch_size=64)

