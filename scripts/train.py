import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent

# grad_accum 4: with vision+connector+text LoRA, microbatch 32 sits near 23 GiB; microbatch 16 fits comfortably on a 24 GB GPU.
# Pass camera_jitter_copies=2 (and epochs=10000) for camera-pose robustness on v2 shards.
agent = Agent(grad_accum_steps=4, vision_lora=True)

agent.train(epochs=5000, batch_size=64)

