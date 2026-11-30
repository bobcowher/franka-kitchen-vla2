import numpy as np
import os
import time
from concurrent.futures import ThreadPoolExecutor
import glob
import frames

# Inflate and resize both release the GIL, so threads scale here where they
# normally would not. Measured 8x on 32 cores, flat past 16.
WORKERS = min(16, os.cpu_count() or 1)


def _open(filename):
    """np.load, but say which shard is bad rather than raising from zipfile."""
    try:
        return np.load(filename)
    except Exception as e:
        raise ValueError(
            f"{filename} could not be read ({type(e).__name__}). A shard left "
            f"half-written by a killed collector looks like this; delete it.") from e


class Dataset():
    """Demonstrations loaded off disk and sampled in batches for behavior cloning.

    The arenas mirror the observation space in gym_robotics_custom.py, so a
    policy written against the live env works unchanged on the dataset.

    load_data raises rather than growing past max_size, so a directory holding
    more than you planned for is an error instead of a machine that swaps.

    Shards are archived at 896 and reduced to image_size on the way in, which is
    the lever that keeps a large dataset in memory: a step costs 2.30 MiB at 896,
    768 KiB at 512, 588 KiB at 448, 147 KiB at 224, 48 KiB at 128.
    """

    def __init__(self, max_size, image_size, n_actions, n_joints, joint_offset=0.0):
        self.mem_size = max_size
        # Per-joint half-width of a uniform offset added to each sampled joint reading, so the policy tolerates zeroing error.
        self.joint_offset = joint_offset
        self.mem_ctr = 0
        self.camera_scene_memory = np.zeros(
            (self.mem_size, image_size, image_size, 3), dtype=np.uint8)
        self.joint_pos_memory = np.zeros((self.mem_size, n_joints), dtype=np.float32)
        self.action_memory = np.zeros((self.mem_size, n_actions))
        self.terminal_memory = np.zeros(self.mem_size, dtype=bool)
        self.task_description_memory = np.zeros(self.mem_size, dtype=object)
        # Row index one past the last step of each step's episode; action chunks must not cross it.
        self.episode_end_memory = np.zeros(self.mem_size, dtype=np.int64)
        # False for done and fumble frames in version 2 shards, which stay out of the action loss.
        self.action_ok_memory = np.ones(self.mem_size, dtype=bool)

    def load_data(self, path, jitter=None):
        """Load every npz shard under path, recursively, plus jitter.copies re-rendered copies of each if jitter is given."""
        start = time.time()
        print(f"Loading data from {path}...")

        files = sorted(glob.glob(os.path.join(path, '**', '*.npz'), recursive=True))

        if not files:
            print(f"No npz files found under {path}")
            return

        copies = jitter.copies if jitter is not None else 0
        # Counted first, so an oversized directory or a shard jitter can't replay fails before anything is written.
        steps_per_file = []
        for filename in files:
            data = _open(filename)
            if copies and 'qpos' not in data:
                raise ValueError(f"{filename} has no qpos; camera jitter needs version 2 shards.")
            steps_per_file.append(len(data['action']))
        total = sum(steps_per_file) * (copies + 1)

        if self.mem_ctr + total > self.mem_size:
            raise ValueError(
                f"{path} holds {sum(steps_per_file)} steps across {len(files)} shards, {total} rows with {copies} "
                f"jittered copies, but this Dataset was built for {self.mem_size} and has {self.mem_ctr} already. "
                f"Raise max_size to at least {self.mem_ctr + total} "
                f"({(self.mem_ctr + total) * self.camera_scene_memory[0].nbytes / 1e9:.1f} GB of frames) or point at a "
                f"smaller directory.")

        index = self.mem_ctr
        episodes = []  # (first row, qpos) of each shard, for the jittered copies
        # pool.map keeps input order, which is what lines results up with the counts.
        with ThreadPoolExecutor(WORKERS) as pool:
            loaded = pool.map(self._read, files)

            for camera, data in loaded:
                episodes.append((index, data['qpos'] if copies else None))
                index = self._store(index, camera, data)

        for copy in range(copies):
            for first, qpos in episodes:
                index = self._copy_episode(index, first, jitter.render_episode(qpos))
            print(f"Camera jitter copy {copy + 1}/{copies}: {index} rows, {time.time() - start:.0f}s", flush=True)

        self.mem_ctr = index

        elapsed = time.time() - start

        print(f"Loaded {total} steps from {path} in {elapsed:.1f}s, {self.mem_ctr} in all")

    def _copy_episode(self, index, first, camera):
        """Write the episode starting at row first again at index, with new frames; return the row one past it."""
        end = index + len(camera)
        for arena in (self.joint_pos_memory, self.action_memory, self.terminal_memory,
                      self.task_description_memory, self.action_ok_memory):
            arena[index:end] = arena[first:first + len(camera)]
        self.camera_scene_memory[index:end] = camera
        self.episode_end_memory[index:end] = end  # each shard is one episode
        return end

    def _store(self, index, camera, data):
        """Write one episode at index and return the row one past it."""
        end = index + len(camera)
        self.camera_scene_memory[index:end] = camera
        self.joint_pos_memory[index:end] = data['joint_pos']
        self.action_memory[index:end] = data['action']
        self.terminal_memory[index:end] = data['done']
        self.task_description_memory[index:end] = str(data['task_description'])
        self.episode_end_memory[index:end] = end  # each shard is one episode
        done = data['done'].astype(bool)
        if 'schema_version' in data:
            self.action_ok_memory[index:end] = ~(done | data['exclude_action'].astype(bool))
        return end

    def _read(self, filename):
        """Decompress one shard and reduce its frames, on a worker thread.

        Resizing here rather than in the caller keeps the expensive half
        parallel and frees the full-size frames sooner.
        """
        data = _open(filename)
        try:
            camera = frames.resize(data['camera_scene'],
                                   self.camera_scene_memory.shape[1])
        except ValueError as e:
            # resize only sees an array, so it cannot name the odd shard.
            raise ValueError(f"{filename}: {e}") from None
        return camera, data

    def sample_batch(self, batch_size, chunk_size=1):
        """Random usable steps, each with the chunk_size actions starting there. action_mask is False where a chunk runs past its episode or into frames kept out of the action loss."""
        # Done frames are drawn too, for the done head; action_mask keeps their actions out of the action loss.
        usable = self.action_ok_memory[:self.mem_ctr] | self.terminal_memory[:self.mem_ctr]
        batch = np.random.choice(np.flatnonzero(usable), batch_size)
        episode_end = self.episode_end_memory[batch][:, None]
        steps = batch[:, None] + np.arange(chunk_size)  # (batch, chunk) rows of the actions to predict
        action_mask = steps < episode_end
        steps = np.minimum(steps, episode_end - 1)  # masked steps still need a valid row to read
        action_mask &= self.action_ok_memory[steps]

        joints = self.joint_pos_memory[batch]
        state = {
            # NHWC uint8, which is what the VLM processor takes as-is.
            "camera_scene": self.camera_scene_memory[batch],
            "joint_pos": (joints + np.random.uniform(-self.joint_offset, self.joint_offset, joints.shape)).astype(np.float32),
            "row": batch,
        }

        return (state,
                self.action_memory[steps],  # (batch, chunk, actions)
                action_mask,
                # Task description text, not the id: the VLM reads the instruction.
                list(self.task_description_memory[batch]))
