# Franka Kitchen VLA

A Vision-Language-Action (VLA) policy trained from scratch on top of [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) to control a 9-DOF Franka Panda arm in MuJoCo's `FrankaKitchen-v1` environment from raw images and natural-language commands.

## How It Works

- **Frozen VLM + LoRA (`vlm.py`):** Loads SmolVLM2-500M in `bfloat16` (frozen) and wraps every attention and MLP projection across the text model, SigLIP vision encoder, and multimodal connector with fp32 `LoRALinear` adapters (`rank=16`, `alpha=32`, ~16.5M trainable parameters total).
- **Action Chunking (`OutputHead`):** Replaces `lm_head` with a 5-layer MLP that predicts an 8-step chunk of 9-DOF joint velocity actions (`execute_steps=4`), conditioned on the `512x512` camera image, language prompt, and 0–99 binned joint positions (`joint_min`/`joint_max` computed from the dataset and saved in every checkpoint).
- **Scene-Only Stop Detection (`done_head`):** Runs a second text pass **without** joint positions—reusing `image_hidden_states` from the first pass so SigLIP runs once per batch—so the policy learns to stop from visual completion rather than memorizing end-of-demo arm poses (`done_grad_scale=0.1`).
- **Multi-Command Sessions (`gym_robotics_custom.py`):** `HeldSetpointWrapper` eliminates Franka gravity droop, and `ArmHomeWrapper` physically releases, retreats, and returns the arm home after each command so multiple instructions can be chained in one scene.

## Hardware Requirements

Measured on the 5-task v2 dataset (34,379 steps):

| Resource | Requirement | Notes |
| --- | --- | --- |
| **GPU** | NVIDIA Ampere+ (`bfloat16`), **12 GB+ VRAM** | Uses **12.0 GiB VRAM** at `grad_accum_steps=4` (16 GB+ recommended; 12 GB GPUs can raise `grad_accum_steps=8`). ~3.5 hours for 5,000 steps on an RTX 3090. |
| **RAM** | **32 GB minimum** (48–64 GB recommended) | Full 5-task v2 frame buffer uses ~29 GB RSS. Training on a single-task subset requires proportionally less. |
| **Disk** | **~30 GB free** | ~18.3 GB dataset, ~1 GB SmolVLM2 weights, ~7 GB Python environment, ~66 MB per checkpoint. |

## Setup

Python 3.12 is recommended (`gymnasium-robotics` tightly constrains `mujoco`).

```bash
# 1. Install PyTorch matching your CUDA version first (if your CUDA differs from requirements.txt),
#    then install the pinned dependencies:
pip install -r requirements.txt

# 2. Download the dataset from Hugging Face into dataset/ (~17 GB for all 5 tasks,
#    or pass --tasks microwave for a 3.4 GB single-task subset):
python scripts/download_dataset.py

# 3. (Optional) Pre-download SmolVLM2 weights into the local Hugging Face cache:
python scripts/setup_smolvlm2.py
```

The dataset is hosted at [robertcowher/franka-kitchen-vla-youtube-1.0](https://huggingface.co/datasets/robertcowher/franka-kitchen-vla-youtube-1.0) (313 v2 shards produced by [franka-kitchen-data](https://github.com/bobcowher/franka-kitchen-data)). You can also symlink an existing local shard folder at `dataset/`.

## Usage

### Train
```bash
python scripts/train.py
```
Runs 5,000 steps (`batch_size=64`, `grad_accum_steps=4`), saves checkpoints to `checkpoints/smolvlm2.pth` (and per-eval snapshots `checkpoints/smolvlm2-step<N>.pth`), and writes TensorBoard logs to `runs/`. On headless Linux servers, `agent.py` automatically falls back to `MUJOCO_GL=egl`.

### Interactive Multi-Command Play
```bash
python scripts/play.py --checkpoint checkpoints/smolvlm2.pth
```
Opens a live MuJoCo window where you can type natural-language commands in sequence (`Enter` repeats the last command, `r` resets the scene, `q` quits).

### Single-Task Test & Evaluation
```bash
# Run one visual rollout (add --headless for offscreen rendering)
python scripts/test.py microwave --checkpoint checkpoints/smolvlm2.pth
python scripts/test.py close_slide_cabinet --checkpoint checkpoints/smolvlm2.pth

# Batch close-cabinet evaluation
python scripts/eval_close.py --checkpoint checkpoints/smolvlm2.pth --rollouts 40
```

### Tests
Synthetic end-to-end pipeline tests (no dataset download required; loads SmolVLM2 from HF cache):
```bash
pytest tests/
```

## Project Layout

| Path | Description |
| --- | --- |
| `vlm.py` | `VisionLanguageModel`, `LoRALinear`, `OutputHead`, `scale_grad`, checkpoint save/load |
| `agent.py` | `Agent` training loop, masked action MSE + weighted done BCE, cosine policy LR, rollout/eval |
| `gym_robotics_custom.py` | `RealTimeWrapper`, `HeldSetpointWrapper`, `VLAObservationWrapper`, `ArmHomeWrapper`, `CloseTaskWrapper` |
| `tasks.py` | Task definitions, prompt paraphrases, held-out eval wordings, and close-task prompts |
| `config.py` | Pinned SmolVLM2-500M model ID, revision, dtype, and embedding dimension |
| `scripts/train.py` | Training entrypoint |
| `scripts/play.py` | Interactive chained-command demo |
| `scripts/test.py` | Single-task rollout CLI |
| `scripts/eval_close.py` | Batch close-cabinet evaluation |
| `scripts/download_dataset.py` | Downloads v2 dataset shards (all tasks or a `--tasks` subset) from Hugging Face |
| `scripts/setup_smolvlm2.py` | Pre-downloads SmolVLM2 weights from Hugging Face |
| `tests/test_pipeline.py` | Pytest suite covering dataset loading, LoRA gradients, cached vision pass, checkpoint roundtrip, LR schedule, and stop rules |
