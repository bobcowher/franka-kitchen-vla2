"""Run one test rollout. Usage: python scripts/test.py <task> [--checkpoint PATH] [--headless]"""
import argparse
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from tasks import CLOSE_TASKS, TASKS

parser = argparse.ArgumentParser()
parser.add_argument("task", help="Task name (spaces or underscores), e.g. microwave, hinge_cabinet, close_slide_cabinet")
parser.add_argument("--checkpoint", default="checkpoints/smolvlm2.pth")
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()

valid_tasks = (*TASKS, *CLOSE_TASKS)
task = args.task.replace("_", " ")
if task not in valid_tasks:
    sys.exit(f"unknown task {args.task!r}; valid tasks:\n  " + "\n  ".join(valid_tasks))

agent = Agent(eval=True)
agent.vlm.load_the_model(args.checkpoint)

render_mode = "rgb_array" if args.headless else "human"
print(f"{task}: {agent.test(task, render_mode=render_mode)}")
