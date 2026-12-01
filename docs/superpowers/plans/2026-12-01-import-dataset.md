# Import Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** vla2 imports `Dataset`, `CameraJitter` and `frames` from `franka_kitchen_data` instead of keeping copies.

**Architecture:** Move code verbatim into the data package; vla2 pins the package by full git hash.

**Tech Stack:** Python 3.12, numpy, mujoco 3.11.0, gymnasium-robotics 1.4.2, pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-import-dataset-design.md`

## Global Constraints
- No behavior change; only import lines differ from the moved originals.
- Pin is `git+https://github.com/bobcowher/franka-kitchen-data.git@<40-char sha>`.
- Commits end with the Claude-Session line, no Co-Authored-By.

## Review Focus
- Real v2 shards with `qpos` and `exclude_action`: the round-trip test writes them through `DatasetShard`.
- Directory larger than max_size: must raise before writing (test_oversized_directory_raises).
- Chunk crossing an episode end: masked (test_chunks_stop_at_episode_end).
- Jittered copies keep labels and get their own episode ends (test_jitter_copies_rows).
- Beekeeper install of the pin: covered by the verification run, not a test.

---

### Task 1: Data repo, branch `reader-and-jitter`
**Files:** Modify `franka_kitchen_data/frames.py`, `franka_kitchen_data/dataset.py`; Create `franka_kitchen_data/camera_jitter.py`, `tests/test_dataset.py`
**Produces:** `franka_kitchen_data.dataset.Dataset`, `franka_kitchen_data.camera_jitter.CameraJitter`, same signatures as vla2 main 5bc4a83.
- [x] Copy vla2 `frames.py` over the package copy (adds the contiguous line).
- [x] Append vla2's `Dataset`, `_open`, `WORKERS` to the package `dataset.py`; add its imports.
- [x] Copy `camera_jitter.py`, importing `from franka_kitchen_data import frames`.
- [x] Tests above; run `PYTHONPATH=. pytest tests -q` → 4 passed.
- [x] Commit, push branch.

### Task 2: vla2, branch `import-dataset`
**Files:** Delete `dataset.py`, `camera_jitter.py`, `frames.py`; Modify `agent.py:22-24`, `gym_robotics_custom.py:8`, `requirements.txt`
- [x] Switch imports to `franka_kitchen_data`; pin Task 1's tip.
- [x] Install the pin, `import agent` resolves all three to site-packages.
- [x] Commit, push branch.

### Task 3: Verify on lab
- [ ] Branch `import-dataset-test`: done-no-joints-main-test's `scripts/train.py` with imports switched; queue with run 158's TASK_DIRS.
- [ ] Load line reads 65,430 rows; final eval 104-115 deployed (or explain).
