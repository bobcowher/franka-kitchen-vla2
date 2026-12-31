"""Give the policy commands in a row in one live scene. Usage: python scripts/play.py [--checkpoint PATH]"""
import argparse
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from gym_robotics_custom import make_session_env


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="checkpoints/smolvlm2.pth")
args = parser.parse_args()

agent = Agent(eval=True)
agent.vlm.load_the_model(args.checkpoint)

env = make_session_env("human", agent.image_size)
obs, _ = env.reset()

prompt = None
while True:
    try:
        typed = input("\nCommand (Enter repeats the last one, r resets the scene, q quits): ").strip()
    except EOFError:
        break
    if typed == "q":
        break
    if typed == "r":
        obs, _ = env.reset()
        continue
    prompt = typed or prompt
    if prompt is None:
        continue
    obs, fired, _, completed = agent.run_command(env, obs, prompt)
    print(f"done {'fired' if fired else 'never fired'}, went home. Complete now: {', '.join(completed) or 'nothing'}")

env.close()
