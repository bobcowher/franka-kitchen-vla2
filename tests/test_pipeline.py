"""End-to-end VLA pipeline tests on synthetic v2 shards and a fake env: no dataset download needed.

Loads SmolVLM2 from the HF cache, so it expects a GPU (or CPU with enough RAM). Run: pytest tests/
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from franka_kitchen_data import frames
from franka_kitchen_data.dataset import DatasetShard

from agent import Agent
from tasks import TASKS
from vlm import scale_grad

STEPS = 12
DONE_STEPS = 3


def write_v2_shard(root, task_key, rng, monkeypatch):
    """Write one synthetic v2 shard through DatasetShard so the reader is tested on the real format."""
    monkeypatch.chdir(root)
    task_name = task_key.replace(" ", "_")
    shard = DatasetShard(STEPS, frames.RENDER_SIZE, 9, task_name, TASKS[task_key])
    for t in range(STEPS):
        state = {
            "camera_scene": rng.integers(0, 256, (frames.RENDER_SIZE, frames.RENDER_SIZE, 3), dtype=np.uint8),
            "joint_pos": rng.uniform(-1.0, 1.0, 9).astype(np.float32),
            "joint_vel": np.zeros(9, dtype=np.float32),
        }
        shard.store_transition(
            state,
            rng.uniform(-1.0, 1.0, 9),
            reward=1.0 if t >= STEPS - DONE_STEPS else 0.0,
            done=t >= STEPS - DONE_STEPS,
            qpos=np.zeros(30),
            exclude_action=(t == 2),
        )
    shard.save_to_csv()


class FakeEnv:
    """Minimal ArmHomeWrapper/session-env contract for rollout() and run_command() tests."""

    def __init__(self, rng, image_size):
        self.rng = rng
        self.image_size = image_size
        self.action_space = SimpleNamespace(shape=(9,))
        self.home = np.zeros(9, dtype=float)
        self.tolerance = 0.02
        self.max_steps = 5
        self.unwrapped = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(30, dtype=float)))
        self.actions = []
        self.home_calls = 0

    def obs(self):
        return {
            "camera_scene": self.rng.integers(0, 256, (self.image_size, self.image_size, 3), dtype=np.uint8),
            "joint_pos": self.rng.uniform(-0.5, 0.5, 9).astype(np.float32),
        }

    def step(self, action):
        assert np.asarray(action).shape == (9,)
        self.actions.append(np.asarray(action).copy())
        return self.obs(), 0.0, False, False, {"step_task_completions": []}

    def home_actions(self):
        self.home_calls += 1
        yield np.zeros(9)


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    root = tmp_path_factory.mktemp("v2_shards")
    rng = np.random.default_rng(0)
    mp = pytest.MonkeyPatch()
    try:
        write_v2_shard(root, "hinge cabinet", rng, mp)
        write_v2_shard(root, "microwave", rng, mp)
    finally:
        mp.undo()
    return str(root / "dataset")


@pytest.fixture(scope="module")
def text_agent(shards):
    return Agent(data_path=shards, vision_lora=False)


@pytest.fixture(scope="module")
def vision_agent(shards):
    return Agent(data_path=shards, vision_lora=True)


def test_auto_sized_dataset_loads_v2_shards(text_agent):
    assert text_agent.dataset.mem_size == 2 * STEPS
    assert text_agent.dataset.mem_ctr == 2 * STEPS
    assert text_agent.dataset.terminal_memory[:text_agent.dataset.mem_ctr].sum() == 2 * DONE_STEPS
    # Step 2 (exclude_action) plus the 3 done frames are masked out of action_ok in each episode.
    assert (~text_agent.dataset.action_ok_memory[:text_agent.dataset.mem_ctr]).sum() == 2 * (DONE_STEPS + 1)

    eval_agent = Agent(eval=True)
    assert eval_agent.dataset.mem_size == 1


def test_vision_lora_trains_vision_connector_and_done_head(vision_agent):
    vision_agent.optimizer.zero_grad()
    losses = vision_agent._get_microbatch_loss(4)
    assert np.all(np.isfinite(losses))

    in_policy_opt = {id(p) for p in vision_agent.optimizer.param_groups[0]["params"]}
    vision_ups = {
        n: p for n, p in vision_agent.vlm.model.named_parameters()
        if n.endswith("up.weight") and n.startswith(("model.vision_model.", "model.connector."))
    }
    assert len(vision_ups) == 12 * 6 + 1  # 12 SigLIP blocks * 6 projections + 1 connector projection
    for name, param in vision_ups.items():
        assert param.grad is not None and param.grad.abs().sum() > 0 and id(param) in in_policy_opt, name

    assert vision_agent.vlm.model.done_head.output.weight.grad.abs().sum() > 0
    vision_agent.optimizer.zero_grad()


def test_vision_lora_starts_shared_weights_identically(shards):
    base = Agent(data_path=shards, vision_lora=False)
    with_vision = dict(Agent(data_path=shards, vision_lora=True).vlm.model.named_parameters())
    for name, param in base.vlm.model.named_parameters():
        if param.requires_grad:
            assert torch.equal(param, with_vision[name]), name


def test_image_hidden_states_reuse_matches_two_pass_and_is_joint_invariant(vision_agent):
    vlm = vision_agent.vlm
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 256, (frames.VLM_SIZE, frames.VLM_SIZE, 3), dtype=np.uint8) for _ in range(2)]
    prompts = [TASKS["microwave"], TASKS["top burner"]]
    joints = torch.zeros(2, 9, device=vlm.device)

    # Reused vision pass (VLM.forward)
    vlm.model.zero_grad()
    a1, d1 = vlm.forward(images, prompts, joints)
    (a1.pow(2).mean() + d1.pow(2).mean()).backward()
    g1 = {n: p.grad.detach().clone() for n, p in vlm.model.named_parameters() if p.requires_grad}

    # Separate vision passes
    vlm.model.zero_grad()
    out_a = vlm._backbone(images, vlm._add_joint_state(prompts, joints))
    a2 = out_a.logits[:, -1, :].float().view(2, vlm.chunk_size, vlm.num_actions)
    feat_d = vlm._backbone(images, prompts).hidden_states[-1][:, -1, :]
    d2 = vlm.model.done_head(scale_grad(feat_d, vlm.done_grad_scale)).squeeze(-1)
    (a2.pow(2).mean() + d2.pow(2).mean()).backward()
    g2 = {n: p.grad.detach().clone() for n, p in vlm.model.named_parameters() if p.requires_grad}
    vlm.model.zero_grad()

    torch.testing.assert_close(a1, a2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(d1, d2, atol=0.0, rtol=0.0)
    for name in g1:
        torch.testing.assert_close(g1[name], g2[name], atol=1e-5, rtol=1e-4)

    # Done must stay invariant when joints change, while actions respond.
    with torch.no_grad():
        a_j0, d_j0 = vlm.forward(images, prompts, joints)
        a_j1, d_j1 = vlm.forward(images, prompts, joints + 0.5)
    torch.testing.assert_close(d_j0, d_j1, atol=0.0, rtol=0.0)
    assert (a_j0 - a_j1).abs().max().item() > 0.0


def test_load_the_model_swaps_between_text_only_and_vision_lora_checkpoints(shards, tmp_path):
    rng = np.random.default_rng(2)
    obs = {
        "camera_scene": rng.integers(0, 256, (frames.VLM_SIZE, frames.VLM_SIZE, 3), dtype=np.uint8),
        "joint_pos": np.zeros(9, dtype=np.float32),
    }
    paths, expected = {}, {}
    for use_vision in (False, True):
        trained = Agent(data_path=shards, vision_lora=use_vision)
        with torch.no_grad():
            for name, param in trained.vlm.model.named_parameters():
                if name.endswith("up.weight"):
                    param.normal_(std=0.01)
        images, joint_pos = trained.process_observation(obs)
        expected[use_vision] = trained.vlm.predict(images, [TASKS["microwave"]], joint_pos)[0]
        paths[use_vision] = str(tmp_path / f"vision_{use_vision}.pth")
        trained.vlm.save_the_model(paths[use_vision])

    assert not torch.allclose(expected[False], expected[True], atol=1e-3)

    runner = Agent(eval=True)
    for use_vision in (False, True, False, True):
        runner.vlm.load_the_model(paths[use_vision])
        pred = runner.vlm.predict(images, [TASKS["microwave"]], joint_pos)[0]
        torch.testing.assert_close(pred, expected[use_vision])


def test_done_lr_decays_with_cosine_schedule(text_agent, monkeypatch):
    import agent as agent_mod

    seen_lrs = []
    monkeypatch.setattr(agent_mod, "SummaryWriter", lambda *a, **kw: SimpleNamespace(add_scalar=lambda *a, **kw: None))
    monkeypatch.setattr(text_agent, "_get_microbatch_loss", lambda bs: (
        seen_lrs.append((text_agent.optimizer.param_groups[0]["lr"], text_agent.optimizer.param_groups[1]["lr"]))
        or np.zeros(4)
    ))
    monkeypatch.setattr(text_agent.vlm, "save_the_model", lambda *a, **kw: None)
    monkeypatch.setattr(text_agent, "eval", lambda *a, **kw: None)
    monkeypatch.setattr(text_agent, "warmup_steps", 2)

    text_agent.train(epochs=10, batch_size=2)
    assert len(seen_lrs) == 10
    # Warmup climbs, then cosine decays both groups together preserving the 3:1 ratio.
    assert seen_lrs[0][1] < seen_lrs[1][1]
    assert seen_lrs[-1][1] < seen_lrs[1][1]
    for policy_lr, done_lr in seen_lrs:
        assert np.isclose(done_lr / policy_lr, text_agent.done_learning_rate / text_agent.learning_rate)


def test_rollout_and_run_command_stop_rules(text_agent, monkeypatch):
    # 1. Step limit when done never reaches threshold
    monkeypatch.setattr(text_agent, "max_episode_steps", 6)
    monkeypatch.setattr(text_agent, "done_threshold", 2.0)
    env = FakeEnv(np.random.default_rng(3), text_agent.image_size)
    _, fired, _, _ = text_agent.run_command(env, env.obs(), TASKS["microwave"])
    assert not fired and env.home_calls == 1
    assert len(env.actions) == 6 + 2  # 6 rollout steps + 1 home action + 1 final zero hold
    assert text_agent.vlm.model.training

    # 2. Immediate stop on done_patience consecutive replans
    monkeypatch.setattr(text_agent, "done_threshold", 0.0)
    env2 = FakeEnv(np.random.default_rng(4), text_agent.image_size)
    _, fired2, _, _ = text_agent.run_command(env2, env2.obs(), TASKS["microwave"])
    expected_rollout_steps = (text_agent.done_patience - 1) * text_agent.execute_steps
    assert fired2 and env2.home_calls == 1
    assert len(env2.actions) == expected_rollout_steps + 2
    assert text_agent.vlm.model.training
