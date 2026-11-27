"""Bounded benchmark contracts without simulator initialization or GPU work."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tested_collection_benchmark", ROOT / "scripts/benchmark_motus_collection.py")
bench = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bench
SPEC.loader.exec_module(bench)


@pytest.mark.parametrize("envs,rounds", [(2, 16), (4, 8), (8, 4)])
def test_frozen_matched_budget_and_native_recipe(envs, rounds, tmp_path):
    settings = bench.arm.read_settings(bench.arm.CONTEXT_CONFIG)
    cfg = bench.resolved_config(settings, out=tmp_path, envs=envs, batch=2)
    assert cfg["env"]["train"]["total_num_envs"] == envs
    assert cfg["env"]["train"]["rollout_epoch"] == rounds
    assert envs * rounds == 32
    assert cfg["env"]["train"]["max_episode_steps"] == 400
    assert cfg["env"]["train"]["use_fixed_reset_state_ids"] is False
    assert cfg["runner"]["max_steps"] == 2
    assert cfg["runner"]["save_interval"] == -1
    assert cfg["runner"]["val_check_interval"] == -1
    assert cfg["algorithm"]["replay_buffer"]["min_buffer_size"] == 10**9
    assert cfg["algorithm"]["train_actor_steps"] == 10**9
    assert cfg["actor"]["model"]["openpi"]["dsrl_noise_action_chunk_size"] == 20
    assert cfg["reward"]["model"]["reward_mode"] == "progress_pbrs"
    assert cfg["reward"]["model"]["context_match_mode"] == "arm"
    assert cfg["reward"]["model"]["max_request_batch_size"] == 2
    assert cfg["cluster"]["component_placement"] == {"actor, env, rollout": "0-1", "reward": 0}


def test_summary_discards_warmup_and_keeps_nested_timers_separate():
    result = bench.summarize_series({"time/generate_rollouts": [500., 100.],
        "time/step": [501., 102.], "env/num_trajectories": [32., 32.],
        "time/env/get_reward_model_output": [50., 20.]}, warmup=1, timed=1)
    assert result["mean_collection_seconds"] == 100.
    assert result["attempts_per_hour"] == 1152.
    assert result["timing_series_seconds"]["time/env/get_reward_model_output"] == [20.]


@pytest.mark.parametrize("extra", [{"env/num_trajectories": [32., 8.]},
                                    {"train/sac/actor_loss": [0., 1.]}])
def test_summary_rejects_unmatched_attempts_or_accidental_updates(extra):
    series = {"time/generate_rollouts": [100., 100.], "time/step": [101., 101.],
              "env/num_trajectories": [32., 32.]}
    series.update(extra)
    with pytest.raises(RuntimeError):
        bench.summarize_series(series, warmup=1, timed=1)


@pytest.mark.parametrize("envs", [2, 4, 8])
def test_scene_streams_preserve_timed_32_attempts_across_layouts(envs):
    per_rank = envs // 2
    records = {}
    for rank in (0, 1):
        records[f"scenes_rank_{rank}"] = [
            {"reset_index": index // per_rank + 1,
             "requested_seeds": list(range(index, index + per_rank)),
             "actual_seeds": list(range(index, index + per_rank))}
            for index in range(0, 32, per_rank)]
    result = bench.scene_streams(records, warmup=1, timed=1)
    assert result["0"]["timed_requested"] == list(range(16, 32))
    assert result["1"]["timed_actual"] == list(range(16, 32))


def test_real_workload_requires_complete_native_chunk_receipts():
    rows = [{"rank": rank, "collection": 1, "valid_actions": [20] * 4,
             "valid_chunks": 4} for rank in (0, 1) for _ in range(80)]
    assert bench.real_workload(rows, envs=8, warmup=1, timed=1) == (12800, 640)
    with pytest.raises(RuntimeError, match="Missing or duplicated"):
        bench.real_workload(rows[:-1], envs=8, warmup=1, timed=1)


def test_native_chunk_hook_records_actions_and_collection_boundary(tmp_path):
    import torch
    from icl_reward.collection_benchmark import install_receipts

    mask = torch.tensor([[True, True, False], [True, False, False]])
    returned = ([], torch.tensor([[0., 0., 1.], [0., 0., 0.]]), None, None,
                [{"valid_action_mask": mask}])

    class NativeEnv:
        def __init__(self):
            self._reset_count = 0
            self.worker_info = SimpleNamespace(rank=1)
            self.num_envs = 2
            self.reset_state_ids = torch.tensor([123, 456])
            self.venv = SimpleNamespace(envs=[SimpleNamespace(task=SimpleNamespace(ep_num=123)),
                                             SimpleNamespace(task=SimpleNamespace(ep_num=456))])
            self.calls = 0

        def reset(self, env_idx=None, env_seeds=None):
            self._reset_count += 1
            return {"task_descriptions": ["left", "right"]}, {}

        def chunk_step(self, actions):
            self.calls += 1
            return returned

    install_receipts(NativeEnv, tmp_path, rollout_rounds=2)
    env = NativeEnv()
    for _ in range(4):
        env.reset()
        assert env.chunk_step(None) is returned
    records = [json.loads(line) for line in (tmp_path / "chunks_rank_1.jsonl").read_text().splitlines()]
    assert env.calls == 4
    assert [record["collection"] for record in records] == [0, 0, 1, 1]
    assert [record["reset_index"] for record in records] == [1, 2, 3, 4]
    assert all(record["valid_actions"] == [2, 1] for record in records)
    assert all(record["native_rewards"] == [1., 0.] for record in records)
    assert len((tmp_path / "scenes_rank_1.jsonl").read_text().splitlines()) == 4
