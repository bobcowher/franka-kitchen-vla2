import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent

# grad_accum 4: with vision+connector+text LoRA, microbatch 32 sits near 23 GiB; microbatch 16 fits comfortably on a 24 GB GPU.
agent = Agent(grad_accum_steps=4)

agent.train(epochs=10000, batch_size=64)

