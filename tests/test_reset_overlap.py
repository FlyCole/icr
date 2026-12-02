"""Reset overlap preserves the synchronous collection/update contract.

This executes the real EmbodiedRunner.run, EnvWorker interaction/bootstrap/
prefetch/publish methods, reward-context metadata, PBRS reward adapter and SAC
loss/update_one_epoch bodies. Only distributed transport, the native simulator,
HTTP inference and the large frozen decoder are replaced by deterministic tiny
fixtures. It is a scheduling/numerical contract test, not a native-render smoke.

The optional CUDA case uses the same production SAC losses with tiny Gaussian
20x32 heads, real CUDA Adam updates and CPU resets. It allocates no Motus/ICON
checkpoint and does not launch Ray or a reward service::

    RUN_RESET_OVERLAP_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=0 \\
      rlinf/bin/python -m pytest -q tests/test_reset_overlap.py
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import os
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

if os.environ.get("RUN_RESET_OVERLAP_GPU_TESTS") == "1":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from omegaconf import OmegaConf
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/rlinf")]

from icl_reward.http import ProgressPrediction
from icl_reward.rlinf_reward import RobometerHTTPRewardModel
from rlinf.data.schema.embodied_types import EnvOutput, EnvTransition
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.modules.gaussian_policy import GaussianPolicy
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.utils.env_helpers.reward_context import RewardEpisodeContext
from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy
from rlinf.workers.env.env_worker import EnvWorker


def snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(snapshot(item) for item in value)
    return copy.deepcopy(value)


def assert_exact(left, right, path="root"):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=path)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, err_msg=path)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            assert_exact(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)):
            assert_exact(a, b, f"{path}[{index}]")
    else:
        assert left == right, path


class Handle:
    def __init__(self, value=None, future=None):
        self.value, self.future = value, future

    def wait(self):
        return self.future.result(timeout=90) if self.future is not None else self.value


class TinyPolicy(nn.Module):
    """Frozen feature map, real 640-D Gaussian head and two tiny Q heads."""

    def __init__(self):
        super().__init__()
        self.decoder = nn.Linear(4, 4, bias=False).requires_grad_(False)
        self.actor = GaussianPolicy(4, 640, hidden_dims=(8,), action_horizon=1)
        self.critic = nn.Linear(644, 2)

    def forward(self, forward_type, obs, actions=None, **kwargs):
        features = self.decoder(obs["states"])
        if forward_type == ForwardType.SAC:
            action, logprob, _ = self.actor(features, sample=True)
            return action.reshape(-1, 20, 32), logprob, None
        if forward_type == ForwardType.SAC_Q:
            return self.critic(torch.cat((features, actions.flatten(1)), dim=1))
        raise AssertionError(forward_type)

    def clip_grad_norm_(self, max_norm):
        return nn.utils.clip_grad_norm_(self.parameters(), max_norm)


def tiny_sac(device):
    worker = object.__new__(EmbodiedSACFSDPPolicy)
    worker.cfg = OmegaConf.create({
        "actor": {"global_batch_size": 128, "micro_batch_size": 64,
                  "model": {"model_type": "openpi", "num_action_chunks": 20,
                            "num_q_heads": 2, "openpi": {"task": "dsrl"}},
                  "optim": {"clip_grad": 3.5}, "critic_optim": {"clip_grad": 10.0}},
        "algorithm": {"gamma": .999, "tau": .005, "bootstrap_type": "standard",
                      "agg_q": "mean", "actor_agg_q": "mean", "backup_entropy": False,
                      "sac_reward_aggregation": "sum", "target_update_freq": 1},
    })
    worker.device, worker._world_size = torch.device(device), 1
    worker.model = TinyPolicy().to(device)
    worker.target_model = copy.deepcopy(worker.model).requires_grad_(False)
    worker.torch_dtype, worker.use_dsrl = torch.float32, True
    worker.gradient_accumulation, worker.critic_actor_ratio = 2, 2
    worker.update_step, worker.critic_subsample_size = 0, 0
    worker.enable_drq, worker.target_model_initialized = False, True
    worker.sac_action_event_size = 640
    worker.entropy_temp = SimpleNamespace(alpha=.0005)
    worker.alpha_optimizer = None
    worker.optimizer = torch.optim.Adam(worker.model.actor.parameters(), lr=5e-5)
    worker.qf_optimizer = torch.optim.Adam(worker.model.critic.parameters(), lr=1e-4)
    worker.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(worker.optimizer, lambda _: 1.)
    worker.qf_lr_scheduler = torch.optim.lr_scheduler.LambdaLR(worker.qf_optimizer, lambda _: 1.)
    worker.worker_timer = lambda *a, **k: nullcontext()
    for name in ("forward_critic", "forward_actor"):
        setattr(worker, name, MethodType(inspect.unwrap(getattr(EmbodiedSACFSDPPolicy, name)), worker))

    def soft_update(self):
        with torch.no_grad():
            for target, online in zip(self.target_model.parameters(), self.model.parameters()):
                target.lerp_(online, .005)

    worker.soft_update_target_model = MethodType(soft_update, worker)
    return worker


class NativeFixture:
    """Four slots: early success, later success, timeout and timeout.

    Each episode keeps its native initial arm even when its live object crosses
    the center. Success padding repeats observations but has no valid actions.
    """

    def __init__(self, rank):
        self.rank, self.reset_index, self.chunk = rank, 0, 0
        self.resets, self.actions = [], []

    def observation(self, action_index):
        seeds = torch.arange(4) + self.rank * 1000 + self.reset_index * 4
        action_index = torch.as_tensor(action_index).expand(4)
        pixels = ((seeds + action_index) % 180 + 20).to(torch.uint8)
        return {
            "main_images": pixels[:, None, None, None].expand(4, 2, 2, 3).clone(),
            "states": torch.stack((seeds.float() / 1000, action_index.float() / 400,
                                   torch.arange(4).float() / 4, torch.ones(4)), dim=1),
            "task_descriptions": [f"task-seed-{seed}" for seed in seeds.tolist()],
            "context_object_key": ["left", "right", "left", "right"],
        }

    def reset(self):
        self.chunk = 0
        obs = self.observation(0)
        self.resets.append(snapshot(obs))
        return obs, {}

    def update_reset_state_ids(self):
        self.reset_index += 1

    def step(self, actions):
        self.actions.append(snapshot(actions))
        chunk = self.chunk
        self.chunk += 1
        ended = [7, 40, 400, 400]
        frames = []
        for offset in range(20):
            frames.append(self.observation(torch.minimum(
                torch.full((4,), chunk * 20 + offset + 1), torch.tensor(ended))))
        valid = torch.arange(20)[None, :] + chunk * 20 < torch.tensor(ended)[:, None]
        terminations = torch.zeros(4, 20, dtype=torch.bool)
        truncations = torch.zeros_like(terminations)
        rewards = torch.zeros(4, 20)
        for slot, stop in enumerate(ended):
            if chunk * 20 < stop <= (chunk + 1) * 20:
                if slot < 2:
                    terminations[slot, stop - chunk * 20 - 1:] = True
                    rewards[slot, -1] = 1.
                else:
                    truncations[slot, -1] = True
            elif stop <= chunk * 20:
                terminations[slot] = slot < 2
        info = {"valid_action_mask": valid, "episode": {
            "success_once": torch.tensor([1., 1., 0., 0.]),
            "episode_len": torch.tensor(ended),
        }}
        output = EnvOutput(obs=frames[-1], final_obs=frames[-1], env_infos=info,
                           transition=EnvTransition(rewards=rewards, terminations=terminations,
                                                    truncations=truncations,
                                                    dones=terminations | truncations))
        return output, {}, {"obs_list": frames, "valid_action_mask": valid}


class FixtureClient:
    def __init__(self):
        self.calls = []

    def predict(self, samples):
        self.calls.extend(snapshot([(sample.sample_id, sample.frames, sample.context_object_key,
                                     sample.task) for sample in samples]))
        return [ProgressPrediction(sample.frames[:, 0, 0, 0].astype(float) / 255,
                                   context_object_key=sample.context_object_key,
                                   context_demo_sha256=sample.context_object_key * 32)
                for sample in samples]


class World:
    def __init__(self, overlap, device, iterations=26):
        torch.manual_seed(8349)
        if device == "cuda":
            torch.cuda.manual_seed(8349)
        self.overlap, self.device, self.iterations = overlap, device, iterations
        self.actor = tiny_sac(device)
        self.initial_state = snapshot(self.actor.model.state_dict())
        self.policy = copy.deepcopy(self.actor.model).eval()
        self.version, self.policy_version, self.step = 0, -1, 0
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.abort = threading.Event()
        self.env_futures = []
        self.policy_queues = [queue.Queue(), queue.Queue()]
        self.action_queues = [queue.Queue(), queue.Queue()]
        self.reward_outputs = [queue.Queue(), queue.Queue()]
        self.reward_metadata = [[], []]
        self.transitions, self.policy_events, self.syncs = [], [], []
        self.losses, self.update_counts, self.prefetches = [], [], []
        self.lock = threading.Lock()
        self.workers, self.envs, self.models = [], [], []
        for rank in range(2):
            self._worker(rank)

    def _worker(self, rank):
        native = NativeFixture(rank)
        worker = object.__new__(EnvWorker)
        worker.cfg = OmegaConf.create({
            "env": {"train": {"auto_reset": False, "ignore_terminations": False,
                              "video_cfg": {"save_video": False}}},
            "rollout": {"group_name": "rollout"},
            "reward": {"group_name": "reward", "model": {"reward_mode": "progress_pbrs"}},
            "algorithm": {"gamma": .999, "bootstrap_type": "standard"},
            "actor": {"model": {"num_action_chunks": 20}},
        })
        worker.model_cfg = worker.cfg.actor.model
        worker.env_list, worker.stage_num = [native], 1
        worker.train_num_envs_per_stage, worker.train_batch_size = 4, 8
        worker.rollout_epoch, worker.n_train_chunk_steps = 1, 20
        worker._rank, worker._trajectory_step = rank, 0
        worker._accelerator_type = "NO_ACCEL"
        worker._prefetched_train_bootstrap = None
        worker.env_decoupled_mode = worker.enable_online_lerobot = worker.enable_rlt = False
        worker.collect_final_values, worker.include_reward_episode_context = False, True
        worker.train_enable_offload = False
        worker.reward_mode, worker.env_infos_reward_keys = "per_step", ["episode"]
        worker.train_reward_contexts = [RewardEpisodeContext(4, first_env_id=rank * 4)]
        worker.smooth_intervene = SimpleNamespace(
            remember_actions=lambda *a: None, on_chunk_done=lambda *a: False,
            is_active=lambda *a: False,
        )
        worker.worker_timer = lambda *a, **k: nullcontext()
        worker.env_interact_step = lambda actions, stage_id: native.step(actions)
        model = RobometerHTTPRewardModel(OmegaConf.create({
            "server_url": "http://fixture.invalid", "num_action_chunks": 20,
            "reward_mode": "progress_pbrs", "pbrs_beta": .3,
            "context_match_mode": "arm", "max_frames": 8,
        }))
        model.client.close()
        model.client = FixtureClient()

        def send_to(*, channel, data, **kwargs):
            if channel == "reward":
                self.reward_metadata[rank].append(snapshot(data))
                self.reward_outputs[rank].put(model.compute_reward(data))
            else:
                for part in data.env_parts:
                    if part is not None:
                        with self.lock:
                            self.transitions.append(snapshot(part))
                self.policy_queues[rank].put(data)

        def recv_from(*, tag, **kwargs):
            return self.get(self.reward_outputs[rank] if tag == "train_reward_obs" else
                            self.action_queues[rank])

        worker.send_to, worker.recv_from = send_to, recv_from
        self.workers.append(worker)
        self.envs.append(native)
        self.models.append(model)

    def env_interact(self, **kwargs):
        futures = [self.executor.submit(asyncio.run, worker.interact(**kwargs))
                   for worker in self.workers]
        self.env_futures = futures
        return Handle(future=self.executor.submit(lambda: [f.result(timeout=60) for f in futures]))

    def get(self, channel):
        while not self.abort.is_set():
            try:
                return channel.get(timeout=.1)
            except queue.Empty:
                for future in self.env_futures:
                    if future.done() and future.exception() is not None:
                        raise future.exception()
        raise RuntimeError("Fixture transport cancelled after an earlier failure")

    def generate(self, **kwargs):
        # One immutable, synchronized controller serves the entire collection.
        with torch.no_grad():
            for chunk in range(21):
                for rank in range(2):
                    item = self.get(self.policy_queues[rank])
                    key = item.sources[0].key if item.sources else None
                    self.policy_events.append((self.step, rank, chunk, self.policy_version, key,
                                               snapshot(item.obs)))
                    if not item.is_last:
                        obs = {"states": item.obs["states"].to(self.device)}
                        action, _, _ = self.policy(ForwardType.SAC, obs)
                        self.action_queues[rank].put(action.cpu())
        return Handle()

    def prefetch(self, **kwargs):
        self.prefetches.append(self.step)
        # Ray executes these methods on the same EnvWorker event loop. The
        # interaction method does not yield between its last publish and its
        # finish_rollout / trajectory-step increment. Preserve that actor RPC
        # ordering here rather than running two methods on one worker in
        # unrelated Python threads.
        def reset_after_interact(rank, worker):
            self.env_futures[rank].result(timeout=60)
            worker.prefetch_train_bootstrap(**kwargs)

        futures = [self.executor.submit(reset_after_interact, rank, worker)
                   for rank, worker in enumerate(self.workers)]
        return Handle(future=self.executor.submit(lambda: [f.result(timeout=60) for f in futures]))

    def sync(self):
        self.policy.load_state_dict(self.actor.model.state_dict())
        self.policy_version = self.version
        self.syncs.append((self.step, self.policy_version))

    def train(self):
        def update():
            # Production readiness is25 collections, independent of env count.
            if self.step + 1 < 25:
                self.update_counts.append((self.step, 0, 0))
                return {}
            current = sorted(
                [part for part in self.transitions if part.sources[0].key.step_id == self.step],
                key=lambda part: (part.sources[0].key.env_rank, part.sources[0].key.chunk_id),
            )
            # Terminal padding is excluded. Form batch128 from valid chunks.
            eligible = []
            for part in current:
                # The reward adapter returns exactly0 for padding; explicit
                # validity also comes from the fixture's native stop positions.
                chunk = part.sources[0].key.chunk_id
                for slot, stop in enumerate([7, 40, 400, 400]):
                    if chunk * 20 < stop:
                        eligible.append((part, slot))
            assert len(eligible) == 86
            chosen = [eligible[index % len(eligible)] for index in range(128)]
            states = torch.stack([torch.tensor([p.sources[0].key.env_rank,
                                                p.sources[0].key.chunk_id / 20, slot / 4, 1.])
                                  for p, slot in chosen])
            batch = {"curr_obs": {"states": states}, "next_obs": {"states": states + .01},
                     "actions": torch.zeros(128, 20, 32),
                     "rewards": torch.stack([p.transition.reward_model_output[slot] for p, slot in chosen]),
                     "terminations": torch.stack([p.transition.terminations[slot] for p, slot in chosen])}
            actor_updates = 0
            self.actor.model.train()
            for _ in range(20):
                self.actor.buffer_dataloader_iter = iter([batch])
                metrics = inspect.unwrap(EmbodiedSACFSDPPolicy.update_one_epoch)(self.actor)
                actor_updates += int("sac/actor_loss" in metrics)
                self.actor.update_step += 1
                self.losses.append(snapshot(metrics))
            self.version += 1
            self.update_counts.append((self.step, 20, actor_updates))
            return {}

        return Handle(future=self.executor.submit(update))

    def run(self):
        runner = object.__new__(EmbodiedRunner)
        runner.cfg = OmegaConf.create({"runner": {"use_training_pipeline": False}})
        runner.global_step, runner.max_steps = 0, self.iterations
        runner.weight_sync_interval, runner.overlap_env_bootstrap = 1, self.overlap
        runner.timer = lambda *a, **k: nullcontext()
        runner._should_profile_step = lambda step: False
        runner._maybe_eval_and_checkpoint = lambda step: {}
        runner._finish_run = lambda: None
        # Production metric collection waits for the env handle as well.
        runner._log_step_metrics = lambda **kwargs: kwargs["env_handle"].wait()
        runner.env_channel, runner.rollout_channel = "environment", "rollout"
        runner.reward_channel, runner.actor_channel = "reward", "actor"
        runner.reward = SimpleNamespace(compute_rewards=lambda **k: Handle())

        def set_step(value):
            self.step = value
            for worker in self.workers:
                worker.set_global_step(value)
            return Handle()

        runner.env = SimpleNamespace(set_global_step=set_step, interact=self.env_interact,
                                     prefetch_train_bootstrap=self.prefetch)
        runner.rollout = SimpleNamespace(set_global_step=lambda _: Handle(), generate=self.generate)
        runner.actor = SimpleNamespace(set_global_step=lambda _: Handle(),
                                        recv_rollout_trajectories=lambda **k: Handle(),
                                        compute_advantages_and_returns=lambda: Handle({}),
                                        run_training=self.train)
        runner.update_rollout_weights = self.sync
        try:
            runner.run()
        finally:
            self.abort.set()
            self.executor.shutdown(wait=True, cancel_futures=True)
        return self


def compare_runs(device):
    baseline = World(False, device).run()
    overlapped = World(True, device).run()
    assert_exact([env.resets for env in baseline.envs], [env.resets for env in overlapped.envs], "resets")
    assert all(len(env.resets) == 26 for env in overlapped.envs), "No reset after final iteration"
    assert overlapped.prefetches == list(range(25))
    assert baseline.prefetches == []
    assert all(worker._prefetched_train_bootstrap is None for worker in overlapped.workers)
    assert_exact(baseline.policy_events, overlapped.policy_events, "policy inputs/version/keys")
    assert_exact([env.actions for env in baseline.envs], [env.actions for env in overlapped.envs], "actions")
    # Thread completion order can differ; source keys define trajectory order.
    order = lambda part: (part.sources[0].key.step_id, part.sources[0].key.env_rank,
                          part.sources[0].key.chunk_id)
    before, after = sorted(baseline.transitions, key=order), sorted(overlapped.transitions, key=order)
    assert len(before) == len(after) == 26 * 2 * 20
    for left, right in zip(before, after):
        assert left.sources == right.sources
        assert_exact(vars(left.transition), vars(right.transition), "transition/mask/reward")
    first = before[0].transition
    # First success is after seven real actions: no terminal potential survives.
    torch.testing.assert_close(first.reward_model_output[0].sum(),
                               torch.tensor(1. - .3 * (20 / 255)), rtol=0, atol=1e-7)
    assert first.terminations[0].any()
    assert before[1].transition.reward_model_output[0].count_nonzero() == 0
    final = before[19].transition
    # Timeout retains the last REAL observation and bootstraps; no reset image
    # contributes to its potential. Slot2's seed is2, endpoint is action400.
    before_progress = ((2 + 380) % 180 + 20) / 255
    after_progress = ((2 + 400) % 180 + 20) / 255
    torch.testing.assert_close(final.reward_model_output[2].sum(),
                               torch.tensor(.3 * (.999**20 * after_progress - before_progress)),
                               rtol=0, atol=1e-7)
    assert final.truncations[2].any() and not final.terminations[2].any()
    assert_exact([model.client.calls for model in baseline.models],
                 [model.client.calls for model in overlapped.models], "causal prefixes/context/p0")
    assert_exact(baseline.reward_metadata, overlapped.reward_metadata,
                 "initial observation/PBRS discount/bootstrap/frame/padding masks")
    for rank, model in enumerate(overlapped.models):
        assert len(model.client.calls) == 26 * (43 + 4)
        reset_calls = [sample for sample in model.client.calls if sample[0].endswith(":reset")]
        assert len(reset_calls) == 26 * 4
        assert all(len(sample[1]) == 1 for sample in reset_calls)
        assert sum(sample[0] == f"{rank * 4}:chunk:1" for sample in model.client.calls) == 26
        assert not any(sample[0] == f"{rank * 4}:chunk:2" for sample in model.client.calls)
    assert_exact(baseline.update_counts, overlapped.update_counts, "update budget")
    assert baseline.update_counts[:24] == [(step, 0, 0) for step in range(24)]
    assert baseline.update_counts[24:] == [(24, 20, 10), (25, 20, 10)]
    assert baseline.syncs == [(step, 0 if step <= 24 else 1) for step in range(26)]
    assert all(event[3] == (0 if event[0] <= 24 else 1) for event in overlapped.policy_events)
    assert_exact(baseline.losses, overlapped.losses, "real SAC losses")
    assert_exact(snapshot(baseline.actor.model.state_dict()), snapshot(overlapped.actor.model.state_dict()), "updated weights")
    assert_exact(snapshot(baseline.actor.target_model.state_dict()), snapshot(overlapped.actor.target_model.state_dict()), "target EMA")
    assert_exact(snapshot(baseline.actor.optimizer.state_dict()), snapshot(overlapped.actor.optimizer.state_dict()), "actor Adam")
    assert_exact(snapshot(baseline.actor.qf_optimizer.state_dict()), snapshot(overlapped.actor.qf_optimizer.state_dict()), "critic Adam")
    assert any(not torch.equal(baseline.initial_state[name], tensor.cpu())
               for name, tensor in baseline.actor.model.state_dict().items() if name.startswith("actor."))
    assert_exact(baseline.initial_state["decoder.weight"],
                 baseline.actor.model.state_dict()["decoder.weight"].cpu(), "frozen decoder")
    return baseline, overlapped


def test_cpu_reset_overlap_preserves_collection_and_real_sac_updates():
    compare_runs("cpu")


@pytest.mark.skipif(os.environ.get("RUN_RESET_OVERLAP_GPU_TESTS") != "1",
                    reason="Set RUN_RESET_OVERLAP_GPU_TESTS=1 for bounded CUDA parity")
def test_cuda_reset_overlap_preserves_collection_and_real_sac_updates():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    try:
        compare_runs("cuda")
        peak = torch.cuda.max_memory_allocated()
        assert peak < 512 * 1024**2, "This is a bounded tiny-head test"
        print(f"Reset-overlap CUDA parity:26x8 attempts,40 critic/20 actor updates; peak_allocated={peak}")
    finally:
        torch.use_deterministic_algorithms(previous)


def test_prefetch_rejects_overwriting_an_unconsumed_reset():
    world = World(True, "cpu", iterations=1)
    try:
        worker = world.workers[0]
        worker.prefetch_train_bootstrap("rollout")
        assert len(world.envs[0].resets) == 1
        with pytest.raises(RuntimeError, match="already exists"):
            worker.prefetch_train_bootstrap("rollout")
        assert len(world.envs[0].resets) == 1
    finally:
        world.executor.shutdown(wait=True, cancel_futures=True)
