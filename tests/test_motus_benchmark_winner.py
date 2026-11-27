"""No-process/no-GPU checks for automatic benchmark-to-training selection."""

import copy
import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("tested_benchmark_winner", ROOT / "scripts/launch_motus_benchmark_winner.py")
winner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = winner
SPEC.loader.exec_module(winner)


def summary():
    results = [{"case": f"env{envs}_batch2", "total_envs": envs,
        "request_batch_size": 2, "rollout_rounds": 32 // envs, "controller_updates": 0,
        "warmup_collections": 1, "timed_collections": 1, "timed_attempts": 32,
        "episode_attempts": [32., 32.], "mean_collection_seconds": seconds,
        "timing_series_seconds": {"time/generate_rollouts": [seconds]},
        "timed_real_actions": 1000, "timed_valid_chunks": 60,
        "requested_scenes_match_reference": True,
        "rendering": {"passed": True}, "reward_trace": {"passed": True},
        "context_routing": {"passed": True}}
        for envs, seconds in ((2, 120.), (4, 80.), (8, 100.))]
    return {"complete": True, "results": results, "best": copy.deepcopy(results[1]),
            "ranking": ["env4_batch2", "env8_batch2", "env2_batch2"]}


def test_selects_actual_minimum_for_200_iteration_queue():
    selected = winner.validate_summary(summary())
    assert selected["total_envs"] == 4
    assert selected["rollout_rounds"] == 8


@pytest.mark.parametrize("field,value", [("complete", False), ("ranking", []), ("best", {})])
def test_rejects_incomplete_or_inconsistent_winner(field, value):
    data = summary()
    data[field] = value
    with pytest.raises(RuntimeError):
        winner.validate_summary(data)


@pytest.mark.parametrize("field,value", [("controller_updates", 1), ("request_batch_size", 4),
    ("episode_attempts", [8., 8.]), ("timed_real_actions", 0),
    ("requested_scenes_match_reference", False), ("rendering", {"passed": False})])
def test_rejects_changed_protocol_or_failed_proof(field, value):
    data = summary()
    data["results"][0][field] = value
    with pytest.raises(RuntimeError):
        winner.validate_summary(data)


def test_reused_pid_never_counts_as_completed_benchmark():
    expected = {"pid": 123, "start": 999}
    assert not winner.process_matches(expected, None)
    assert not winner.process_matches(expected, {"pid": 123, "start": 999, "state": "Z"})
    assert winner.process_matches(expected, {"pid": 123, "start": 999, "state": "S"})
    with pytest.raises(RuntimeError, match="reused"):
        winner.process_matches(expected, {"pid": 123, "start": 1001, "state": "S"})
