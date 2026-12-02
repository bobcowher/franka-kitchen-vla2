import glob
import os

import gymnasium as gym
import gymnasium_robotics  # noqa: F401  registers FrankaKitchen-v1
import mujoco
import numpy as np

from franka_kitchen_data import frames
from franka_kitchen_data.dataset import _open


class WristMount:
    """A camera bolted above the hand on panda0_link6: tilts with the wrist, doesn't roll with joint 7.

    Repurposes the model's unused left_cap camera, so the env's model needs no rebuild.
    """

    def __init__(self, fovy, offset=(0.0, -0.02, 0.12), target=(0.04, -0.315, 0.0), up=(0.0, 0.0, 1.0)):
        self.fovy = fovy  # degrees; frames are square, so horizontal too
        # Mount position and aim point in link6's frame, metres; the target sits 15 cm past the fingers.
        self.offset = np.array(offset)
        self.target = np.array(target)
        self.up = np.array(up)

    def quat(self, offset):
        """Orientation looking from offset at the target, as a quaternion in link6's frame."""
        forward = self.target - offset
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, self.up)
        right /= np.linalg.norm(right)
        # MuJoCo cameras look down -z with +y up.
        rotation = np.stack([right, np.cross(right, forward), -forward], axis=1)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.flatten())
        return quat

    def attach(self, model, offset=None, quat=None):
        """Bolt left_cap to link6 at this mount, or at the given pose; returns its camera id."""
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "left_cap")
        model.cam_bodyid[camera] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panda0_link6")
        model.cam_mode[camera] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        model.cam_fovy[camera] = self.fovy
        model.cam_pos[camera] = self.offset if offset is None else offset
        model.cam_quat[camera] = self.quat(self.offset) if quat is None else quat
        return camera


class WristJitter:
    """Re-renders demos from stored qpos through a WristMount, knocking the mount slightly off per episode.

    Stands in for CameraJitter in Dataset.load_data: copies, render_episode and close.
    """

    def __init__(self, mount, copies=2, image_size=frames.VLM_SIZE, render_size=frames.RENDER_SIZE,
                 position=0.01, angle=3.0, seed=0):
        self.mount = mount
        self.copies = copies  # re-rendered copies of each demo, each from its own mount error
        self.image_size = image_size
        # Uniform half-widths of mount error: metres per axis, degrees per axis.
        self.position = position
        self.angle = angle
        self.rng = np.random.default_rng(seed)
        self.env = gym.make("FrankaKitchen-v1", tasks_to_complete=["kettle"], render_mode="rgb_array")
        robot = self.env.unwrapped.robot_env
        self.renderer = robot.mujoco_renderer
        self.model, self.data = robot.model, robot.data
        robot.width = robot.height = self.renderer.width = self.renderer.height = render_size
        self.model.vis.global_.offwidth = self.model.vis.global_.offheight = render_size
        self.env.reset(seed=0)
        self.renderer.camera_id = mount.attach(self.model)

    def sample_mount(self):
        """A mount pose off the nominal one by up to position per axis and angle per axis."""
        offset = self.mount.offset + self.rng.uniform(-self.position, self.position, 3)
        tilt = np.radians(self.rng.uniform(-self.angle, self.angle, 3))
        error = np.zeros(4)
        mujoco.mju_axisAngle2Quat(error, tilt / np.linalg.norm(tilt), np.linalg.norm(tilt))
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, self.mount.quat(offset), error)
        return offset, quat

    def render_episode(self, qpos, jitter=True):
        """Frames for every step of qpos (T, nq) at image_size, from a sampled mount error or the nominal mount."""
        offset, quat = self.sample_mount() if jitter else (None, None)
        self.mount.attach(self.model, offset, quat)
        out = np.empty((len(qpos), self.image_size, self.image_size, 3), dtype=np.uint8)
        for t, q in enumerate(qpos):
            self.data.qpos[:] = q[:self.model.nq]
            self.data.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)
            out[t] = frames.resize(self.renderer.render("rgb_array"), self.image_size)
        return out

    def close(self):
        self.env.close()


def load_wrist_data(dataset, path, jitter):
    """load_data with wrist copies, then re-render the original rows from the nominal mount so no workspace frame is left."""
    start = row = dataset.mem_ctr
    dataset.load_data(path, jitter=jitter)
    # Same file order as load_data, which is what lines episodes up with rows.
    for filename in sorted(glob.glob(os.path.join(path, '**', '*.npz'), recursive=True)):
        camera = jitter.render_episode(_open(filename)['qpos'], jitter=False)
        dataset.camera_scene_memory[row:row + len(camera)] = camera
        row += len(camera)
    assert row - start == (dataset.mem_ctr - start) // (jitter.copies + 1), "originals and copies out of step"
