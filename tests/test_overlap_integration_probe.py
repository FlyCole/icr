"""CPU checks of diagnostic-only hooks; no simulator, HTTP or GPU calls."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from icl_reward import overlap_integration_probe as probe


def events(path):
    return [json.loads(line) for source in path.glob("events_pid_*.jsonl")
            for line in source.read_text().splitlines()]


def test_observation_hashes_include_both_wrist_cameras_and_skip_none():
    head = np.zeros((1, 2, 2, 3), np.uint8)
    wrists = np.zeros((1, 2, 2, 2, 3), np.uint8)
    hashes = probe._observation_hashes({"main_images": head, "wrist_images": wrists})
    assert set(hashes) == {"main_images", "wrist_images"}
    changed = wrists.copy()
    changed[:, 1, 0, 0, 0] = 1
    assert hashes["wrist_images"] != probe._observation_hashes({"wrist_images": changed})["wrist_images"]
    assert probe._observation_hashes({"main_images": head, "wrist_images": None}) == {"main_images": hashes["main_images"]}
    assert probe._observation_hashes({"wrist_images": None}) == {}


def test_native_hooks_preserve_outputs_rng_and_detect_actual_prefetch_call(tmp_path):
    class Native:
        worker_info = SimpleNamespace(rank=0)
        venv = SimpleNamespace(envs=[SimpleNamespace(task=SimpleNamespace(ep_num=11))])
        _reset_count = 0

        def reset(self):
            self._reset_count += 1
            return {"main_images": np.zeros((1, 2, 2, 3), np.uint8),
                    "states": torch.zeros(1, 2), "task_descriptions": ["left"],
                    "context_object_key": ["left"]}, {"unchanged": True}

        def chunk_step(self, action):
            return [self.reset_output[0]], torch.ones(1), None, None, {}

    instance = Native()
    probe.install_native(Native, tmp_path)
    rng = torch.get_rng_state().clone()
    instance.reset_output = instance.reset()
    action = np.zeros((1, 20, 14), np.float32)
    output = instance.chunk_step(action)
    assert output[0][0] is instance.reset_output[0]

    def prefetch_train_bootstrap():
        return instance.reset()

    prefetch_train_bootstrap()
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    rows = events(tmp_path)
    assert [row["prefetched"] for row in rows if row["kind"] == "reset"] == [False, True]
    assert len([row for row in rows if row["kind"] == "first_chunk"]) == 1


def test_real_cpu_optimizer_hooks_do_not_change_updates(tmp_path):
    class SAC:
        def __init__(self):
            self._rank, self.version, self.update_step = 1, 0, 7
            self.actor = torch.nn.Parameter(torch.tensor([.7]))
            self.critic = torch.nn.Parameter(torch.tensor([.3]))
            self.optimizer = torch.optim.Adam([self.actor], lr=.01)
            self.qf_optimizer = torch.optim.Adam([self.critic], lr=.01)

        def update(self):
            self.actor.square().backward()
            self.critic.square().backward()
            self.qf_optimizer.step()
            self.optimizer.step()

    baseline = SAC()
    baseline.update()
    actual = SAC()
    before = len(probe._HANDLES)
    probe.install_optimizer_hooks(tmp_path)
    try:
        actual.update()
    finally:
        for handle in probe._HANDLES[before:]:
            handle.remove()
        del probe._HANDLES[before:]
    torch.testing.assert_close(baseline.actor, actual.actor, rtol=0, atol=0)
    torch.testing.assert_close(baseline.critic, actual.critic, rtol=0, atol=0)
    rows = events(tmp_path)
    assert [row["optimizer"] for row in rows] == ["critic", "actor"]
    assert all(row["rank"] == 1 and row["update_step"] == 7 and row["finished"] >= row["started"] for row in rows)


def test_driver_hook_preserves_original_result_and_completion(tmp_path, monkeypatch):
    from rlinf.scheduler.worker.worker_group import WorkerGroupFuncResult

    sentinel = object()
    monkeypatch.setattr(WorkerGroupFuncResult, "_wait_for_results", lambda self: sentinel)
    monkeypatch.setattr(probe, "_DRIVER_INSTALLED", False)
    probe.install_driver(tmp_path)
    result = object.__new__(WorkerGroupFuncResult)
    result._func_name, result._cls_name = "run_training", "EmbodiedSACFSDPPolicy"
    result._wait_error = None
    assert result._wait_for_results() is sentinel
    assert [row["kind"] for row in events(tmp_path)] == ["actor_phase_started", "actor_phase"]


def complete_rows():
    result = [{"kind": "actor_phase", "phase": step, "started": step * 10 + 1.,
               "finished": step * 10 + 9., "failed": False} for step in (0, 1)]
    for rank in (0, 1):
        for step in (0, 1):
            result.append({"kind": "reset", "rank": rank, "reset_index": step + 1,
                           "started": step * 2 + .1, "finished": step * 2 + 5.,
                           "prefetched": step == 1, "actual_seeds": [1, 2, 3, 4],
                           "instructions": ["same"] * 4, "context_keys": ["left"] * 4,
                           "observation_hashes": {"main_images": "rgb"}})
            result.append({"kind": "first_chunk", "rank": rank, "reset_index": step + 1,
                           "action_sha256": "actions", "observation_hashes": {"main_images": "next"}})
            for kind, count in (("critic", 20), ("actor", 10)):
                for _ in range(count):
                    result.append({"kind": "optimizer_step", "rank": rank, "global_step": step,
                                   "optimizer": kind, "started": 3., "finished": 3.1})
    return result


def test_validator_requires_actual_hooks_and_optimizer_schedule(tmp_path):
    path = tmp_path / "events_pid_1.jsonl"
    rows = complete_rows()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = probe.validate_receipts(tmp_path, True)
    assert result["passed"] and result["actual_optimizer_steps_per_rank"] == {"critic": 40, "actor": 20}
    assert all(row["reset_actor_phase_intersection_seconds"] > 0 for row in result["overlaps"])
    rows.pop()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(RuntimeError, match="Missing actual SAC"):
        probe.validate_receipts(tmp_path, True)


def test_missing_receipts_cannot_pass(tmp_path):
    with pytest.raises(RuntimeError, match="Missing two completed"):
        probe.validate_receipts(tmp_path, True)
