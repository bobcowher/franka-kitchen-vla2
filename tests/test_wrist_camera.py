import numpy as np
import pytest

from franka_kitchen_data import frames
from franka_kitchen_data.dataset import Dataset, DatasetShard
from gym_robotics_custom import make_kitchen_env
from wrist_camera import WristJitter, WristMount, load_wrist_data

IMAGE_SIZE = 224


@pytest.fixture(scope="module")
def mount():
    return WristMount(fovy=90.0)


@pytest.fixture(scope="module")
def live(mount):
    """Frames and qpos from a live wrist-camera env under random actions."""
    env = make_kitchen_env(["microwave"], "rgb_array", 50, IMAGE_SIZE, wrist=mount)
    obs, _ = env.reset(seed=0)
    env.action_space.seed(0)
    camera, qpos = [obs["camera_scene"]], [env.unwrapped.data.qpos.copy()]
    for _ in range(12):
        obs, *_ = env.step(env.action_space.sample() * 0.5)
        camera.append(obs["camera_scene"])
        qpos.append(env.unwrapped.data.qpos.copy())
    env.close()
    return np.stack(camera), np.stack(qpos)


@pytest.fixture(scope="module")
def jitter(mount):
    jitter = WristJitter(mount, copies=2, image_size=IMAGE_SIZE, seed=0)
    yield jitter
    jitter.close()


def test_replay_matches_live(live, jitter):
    camera, qpos = live
    replay = jitter.render_episode(qpos, jitter=False)
    assert np.abs(replay.astype(int) - camera).mean() < 1.0
    # The wrist moved, so the view did too; a camera stuck in the world would fail this.
    assert np.abs(camera[-1].astype(int) - camera[0]).mean() > 10.0


def test_mount_error_moves_view(live, jitter):
    _, qpos = live
    nominal = jitter.render_episode(qpos[:1], jitter=False)
    knocked = jitter.render_episode(qpos[:1])
    assert np.abs(knocked.astype(int) - nominal).mean() > 1.0


def test_load_replaces_workspace_frames(live, jitter, tmp_path, monkeypatch):
    _, qpos = live
    monkeypatch.chdir(tmp_path)  # the writer saves under ./dataset
    shard = DatasetShard(len(qpos), frames.RENDER_SIZE, 9, "microwave", "microwave", n_qpos=qpos.shape[1])
    workspace = np.full((frames.RENDER_SIZE, frames.RENDER_SIZE, 3), 7, dtype=np.uint8)
    for t, q in enumerate(qpos):
        state = {"camera_scene": workspace, "joint_pos": q[:9], "joint_vel": np.zeros(9)}
        shard.store_transition(state, np.zeros(9), 0.0, False, q)
    shard.save_to_csv()

    data = Dataset(max_size=3 * len(qpos), image_size=IMAGE_SIZE, n_actions=9, n_joints=9)
    load_wrist_data(data, str(tmp_path / "dataset"), jitter)
    assert data.mem_ctr == 3 * len(qpos)
    stored = data.camera_scene_memory[:data.mem_ctr]
    assert not (stored == 7).all(axis=(1, 2, 3)).any(), "a workspace frame survived"
    nominal = jitter.render_episode(qpos, jitter=False)
    # Re-renders differ by 1/255 on a few pixels (GPU rounding), so not array_equal.
    diff = np.abs(stored[:len(qpos)].astype(int) - nominal)
    assert diff.max() <= 1 and diff.mean() < 0.01
