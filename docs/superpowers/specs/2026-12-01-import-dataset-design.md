# Import the dataset reader from franka_kitchen_data

## Why
vla2 kept its own copies of the shard reader, camera jitter and frames. Copies drift; the data repo should own the shard format end to end, and later can pre-render jittered shards offline.

## Scope (narrow, approved 12-01)
- Data repo: vla2's `Dataset` reader joins `franka_kitchen_data/dataset.py` beside the `DatasetShard` writer; `CameraJitter` becomes `franka_kitchen_data/camera_jitter.py`; `frames.py` gains vla2's `np.ascontiguousarray` line, making the two identical.
- vla2: delete `dataset.py`, `camera_jitter.py`, `frames.py`; import them from the package; pin `franka-kitchen-data @ git+https://...@<full sha>` in `requirements.txt`.

## Non-goals
- Env wrappers (`gym_robotics_custom.py`) and `tasks.py`: a later branch, with an old-vs-new rollout check.
- Any behavior change. Code moves verbatim, imports aside.

## Approaches
- **Pinned git dependency** (chosen): one source of truth, Beekeeper already installs `git+https` pins by full hash.
- Submodule or vendored copy: drift returns. Rejected.
- PyPI release: more process than this needs. Rejected.

## Order and verification
- Data branch merges first; vla2 pins a commit on data main (a --no-ff merge keeps the branch tip reachable, so the branch tip hash works).
- Data repo pytest: writer-to-reader round trip, oversized-directory error, chunk masking, one jittered copy.
- One Beekeeper run of the run-158 recipe on the new imports: load must be exactly 65,430 rows; final eval within the 104-115 seed spread.
