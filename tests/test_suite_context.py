"""Scene-correct text, immutable initial arm routes and train-only references."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from icl_reward.suite_context import cached_identity, initial_identity, refresh_instruction, required_arms
from test_icon_server import demo_module, config as config

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tested_suite_collector", ROOT / "scripts/collect_icon_suite_context.py")
collector = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = collector
SPEC.loader.exec_module(collector)


class Task:
    def __init__(self, arm="left", seed=100000):
        self.arm, self.ep_num = arm, seed
        self.instruction = None

    def get_info(self):
        return {"{a}": self.arm, "{A}": "001_bottle/base13"}

    def set_instruction(self, text):
        self.instruction = text


def test_initial_arm_stays_fixed_after_object_moves_and_changes_only_on_reset():
    sub = SimpleNamespace(task=Task(), reset_count=1)
    assert cached_identity("shake_bottle", sub)["context_object_key"] == "left"
    sub.task.arm = "right"
    assert cached_identity("shake_bottle", sub)["context_object_key"] == "left"
    sub.reset_count += 1
    assert cached_identity("shake_bottle", sub)["context_object_key"] == "right"


@pytest.mark.parametrize("x,arm", [(-0.12, "left"), (0.12, "right")])
def test_dump_arm_is_proven_by_initial_native_deskbin_pose(x, arm):
    task = SimpleNamespace(ep_num=100000, get_info=lambda: {"{A}": "063_tabletrashbin/base3"},
                           deskbin=SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[x, 0, 0.7])))
    value = initial_identity("dump_bin_bigbin", task)
    assert value["demonstration_arm"] == arm
    assert "{a}" not in value["native_task_info"]  # Do not invent native metadata.
    assert value["context_selection_evidence"]["initial_object_x"] == x


def test_microwave_has_one_audited_arm_and_unknown_tasks_fail_closed():
    assert required_arms("open_microwave") == ["left"]
    with pytest.raises(ValueError):
        initial_identity("open_microwave", Task("right"))
    with pytest.raises(ValueError):
        required_arms("unknown")


def test_instruction_uses_accepted_scene_not_stale_constructor_info_or_nominal_seed():
    task = Task("right", 100002)
    sub = SimpleNamespace(task=task, env_seed=100000, args={},
                          episode_info_list=[{"{a}": "left", "{A}": "stale/base0"}])

    def create():
        # A future instruction generator may consume the NumPy RNG; preserve it.
        np.random.rand(7)
        info = sub.episode_info_list[0]
        return f"{sub.env_seed}:{info['{a}']}:{info['{A}']}"

    sub.create_instruction = create
    np.random.seed(19)
    expected = np.random.get_state()
    assert refresh_instruction(sub) == "100002:right:001_bottle/base13"
    actual = np.random.get_state()
    assert actual[0] == expected[0] and np.array_equal(actual[1], expected[1])
    assert actual[2:] == expected[2:]
    assert sub.env_seed == 100000
    assert sub.args["instruction"] == task.instruction == sub.instruction


def save_demo(directory, task, arm, *, seed=100000, source="motus"):
    frames = np.stack([np.full((2, 3, 3), i, np.uint8) for i in range(9)])
    native = {"{a}": arm, "{A}": "001_bottle/base13"}
    extra = {}
    if task == "dump_bin_bigbin":
        native = {"{A}": "063_tabletrashbin/base3"}
        extra["context_selection_evidence"] = {
            "schema_version": 1, "task_name": task, "basis": "initial_deskbin_world_x",
            "initial_object_x": -0.1 if arm == "left" else 0.1,
            "native_task_info": native, "arm": arm}
    attempt = collector.helper.Attempt(seed, seed, "Perform the task", 8, True, "native_success", frames)
    metadata = collector.helper.save_demo(directory, attempt, {
        "policy_checkpoint": "/motus" if source == "motus" else "native_robotwin_expert:play_once",
        "context_source": source, "context_match_mode": "arm", "demonstration_arm": arm,
        "native_task_info": native, "episode_action_limit": 400, **extra,
    }, task=task)
    return {"demo_path": str(directory.name), "frames_sha256": metadata["frames_sha256"]}


@pytest.mark.parametrize("task", ["open_microwave", "dump_bin_bigbin"])
def test_server_bank_loads_audited_single_arm_or_native_pose_selection(tmp_path, config, task):
    entries = {arm: save_demo(tmp_path / arm, task, arm) for arm in required_arms(task)}
    data = {"schema_version": 1, "task_name": task, "match_mode": "arm", "demos": entries}
    if task == "open_microwave":
        data["required_arm_keys"] = ["left"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    bank = demo_module.ContextDemoBank.load(str(path), config)
    assert sorted(bank.demos) == required_arms(task)
    assert collector.validate_bank(path, task=task)["complete"]


def test_other_tasks_cannot_silently_use_single_arm_bank(tmp_path, config):
    entry = save_demo(tmp_path / "left", "shake_bottle", "left")
    path = tmp_path / "manifest.json"
    data = {"schema_version": 1, "task_name": "shake_bottle", "match_mode": "arm",
            "required_arm_keys": ["left"], "demos": {"left": entry}}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="audited only"):
        demo_module.ContextDemoBank.load(str(path), config)


def test_collector_rejects_heldout_context_and_corrupt_pixels(tmp_path):
    entry = save_demo(tmp_path / "left", "open_microwave", "left")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "task_name": "open_microwave",
                              "match_mode": "arm", "required_arm_keys": ["left"], "demos": {"left": entry}}))
    train, evaluation = tmp_path / "train.json", tmp_path / "eval.json"
    train.write_text(json.dumps({"open_microwave": {"success_seeds": [100001]}}))
    evaluation.write_text(json.dumps({"open_microwave": {"success_seeds": [100000]}}))
    with pytest.raises(ValueError, match="outside the training"):
        collector.validate_bank(path, train_seeds_path=train, eval_seeds_path=evaluation)
    (tmp_path / "left/frames.npy").write_bytes(b"bad pixels")
    with pytest.raises(ValueError, match="checksum"):
        collector.validate_bank(path)


def test_expert_uses_owner_thread_and_stops_at_native_success(tmp_path):
    frame_index, owner, hooks = 0, False, []
    task = Task()
    task.plan_success = True
    task.save_freq = None
    task._take_picture = lambda: hooks.append("original")

    def get_obs():
        assert owner
        return {"observation": {"head_camera": {"rgb": np.full((2, 3, 3), frame_index, np.uint8)}}}

    def play():
        nonlocal frame_index
        assert owner
        for frame_index in range(1, 10):
            task._take_picture()
        pytest.fail("First native success should stop expert execution")

    def run(function):
        nonlocal owner
        owner = True
        try:
            return function()
        finally:
            owner = False

    task.get_obs, task.play_once = get_obs, play
    task.check_success = lambda: frame_index >= 3
    env = SimpleNamespace(_suite_cpu_fixture=True, venv=SimpleNamespace(envs=[SimpleNamespace(task=task)], _run_on_env_thread=run),
        reset=lambda: ({"main_images": np.zeros((1, 2, 3, 3), np.uint8), "task_descriptions": ["Test"]}, {}))
    attempt = collector.expert_attempt(env, 100000, {100000}, lambda t: None)
    assert attempt.simulator_success and attempt.action_count == 3
    assert len(attempt.frames) == 4 and attempt.frames[-1, 0, 0, 0] == 3
    assert task.save_freq is None
    task._take_picture()
    assert hooks == ["original"]


def test_expert_full_qpos_keeps_inactive_arm_and_maps_native_joint_names():
    from icl_reward.suite_expert import full_current_qpos
    names = [f"joint{i}" for i in range(16)]
    native = np.arange(16, dtype=float) / 10
    order = names[8:] + names[:8]
    qpos = full_current_qpos(names, native, order)
    assert np.array_equal(qpos, np.r_[native[8:], native[:8]])
    assert np.count_nonzero(qpos) == 15
    with pytest.raises(ValueError, match="unknown"):
        full_current_qpos(names, native, ["missing"])


def test_expert_timeout_stops_only_the_owned_worker_group(tmp_path, monkeypatch):
    calls = []
    waits = 0

    class Child:
        pid = 987654321

        def wait(self, timeout=None):
            nonlocal waits
            waits += 1
            if waits == 1:
                raise collector.subprocess.TimeoutExpired("fixture", timeout)
            return 0

    monkeypatch.setattr(collector.subprocess, "Popen", lambda *a, **kw: Child())
    monkeypatch.setattr(collector.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    args = collector.parse_args(["--task", "shake_bottle", "--output", str(tmp_path),
        "--max-actions", "700", "--expert-attempt-timeout", "10"])
    assert collector.run_expert_child(args, 100000) == 124
    assert calls == [(987654321, collector.signal.SIGTERM)]
    assert collector._EXPERT_CHILD is None


@pytest.mark.parametrize("tries", [1, 3, 9])
def test_expert_pose_search_has_exact_native_retry_budget(tries):
    from icl_reward.suite_expert import plan_native_pose
    seen = []
    native = SimpleNamespace(plan_pose=lambda self, **kw: seen.append(kw) or {"status": "Fail"})
    planner = SimpleNamespace(planner_type="mplib_RRT")
    value = plan_native_pose(planner, native, np.arange(16), "target", "right", tries)
    assert value == {"status": "Fail"}
    assert seen[0]["try_times"] == tries + 1
    assert np.array_equal(seen[0]["now_qpos"], np.arange(16))
