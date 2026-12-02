"""Selecting stored history frames preserves legacy inputs and chunk rewards."""

from __future__ import annotations

from collections.abc import Sequence
import copy

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from icl_reward import http
from icl_reward.http import ProgressPrediction, sample_prefix, sample_prefix_history
from icl_reward import rlinf_reward


def frame(index):
    """Distinct pixels identify frames beyond uint8's first 256 values."""
    result = np.arange(4 * 7 * 3, dtype=np.uint8).reshape(4, 7, 3)
    result[0, 0] = (index % 256, index // 256, (index * 37) % 256)
    return result


@pytest.mark.parametrize("length", [1, 2, 7, 8, 9, 19, 20, 21, 40, 41, 101, 201, 401, 601, 1501])
@pytest.mark.parametrize("maximum", [2, 8, 16])
def test_sampled_pixels_match_legacy_for_all_prefix_boundaries(length, maximum):
    history = [frame(index) for index in range(length)]
    expected = sample_prefix(np.stack(history), maximum)
    actual = sample_prefix_history(history, maximum)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.uint8
    assert actual.flags.c_contiguous
    assert actual.flags.owndata
    np.testing.assert_array_equal(actual[0], history[0])
    np.testing.assert_array_equal(actual[-1], history[-1])


def test_noncontiguous_frames_and_output_ownership():
    history = [frame(index)[:, ::-1] for index in range(21)]
    expected = sample_prefix(np.stack(history), 8)
    actual = sample_prefix_history(history, 8)
    np.testing.assert_array_equal(actual, expected)
    actual[0] = 255
    assert not np.all(history[0] == 255)
    snapshot = actual.copy()
    history[-1][:] = 0
    np.testing.assert_array_equal(actual, snapshot)


class IndexedHistory(Sequence):
    """Reject the full-history conversions that caused unnecessary pixel copies."""

    def __init__(self, length):
        self.length = length
        self.accesses = []

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        assert isinstance(index, (int, np.integer))
        self.accesses.append(int(index))
        return frame(index)

    def __iter__(self):
        raise AssertionError("Do not iterate over the full stored history")

    def __array__(self, *args, **kwargs):
        raise AssertionError("Do not materialize the full stored history")


def test_only_selected_frames_are_accessed_or_stacked(monkeypatch):
    history = IndexedHistory(1501)
    expected_indices = np.linspace(0, 1500, 8, dtype=int).tolist()
    original_stack = np.stack
    stacked_lengths = []

    def bounded_stack(arrays, *args, **kwargs):
        stacked_lengths.append(len(arrays))
        assert len(arrays) <= 8
        return original_stack(arrays, *args, **kwargs)

    monkeypatch.setattr(http.np, "stack", bounded_stack)
    actual = sample_prefix_history(history, 8)
    assert history.accesses == expected_indices
    assert stacked_lengths == [8]
    expected = original_stack([frame(index) for index in expected_indices])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("maximum", [-1, 0, 1])
def test_reject_invalid_maximum(maximum):
    with pytest.raises(ValueError, match="at least 2"):
        sample_prefix_history([frame(0)], maximum)


def test_reject_empty_history():
    with pytest.raises(ValueError, match="nonempty"):
        sample_prefix_history([], 8)


@pytest.mark.parametrize("bad_frame", [np.zeros((4, 7), dtype=np.uint8), np.zeros((4, 7, 4), dtype=np.uint8)])
def test_reject_invalid_selected_frame_shape(bad_frame):
    with pytest.raises(ValueError, match="RGB frames"):
        sample_prefix_history([bad_frame], 8)


def test_reject_non_uint8_selected_pixels():
    with pytest.raises(ValueError, match="uint8 RGB"):
        sample_prefix_history([frame(0).astype(np.float32)], 8)


class PrefixScorer:
    """No weights, sockets, simulator or GPU are involved in the parity test."""

    def __init__(self):
        self.samples = []

    def predict(self, samples):
        self.samples.extend(copy.deepcopy(samples))
        return [
            ProgressPrediction(
                progress=sample.frames[:, 0, 0, 0].astype(np.float32) / 255,
                context_object_key=sample.context_object_key,
                context_demo_sha256=("a" if sample.context_object_key == "left" else "b") * 64,
            )
            for sample in samples
        ]


def payload(starts, valid, counts, done, *, offsets, native=(0.0, 0.0)):
    dense = np.stack([
        np.stack([frame(offset + index + 1) for index in range(20)])
        for offset in offsets
    ])
    initial = np.stack([frame(offset) for offset in offsets])
    endpoint = np.stack([
        dense[index, count - 1] if count else initial[index]
        for index, count in enumerate(counts)
    ])
    mask = np.arange(20)[None, :] < np.asarray(counts)[:, None]
    # Every excluded padding frame is visibly different from the real endpoint.
    dense[~mask] = 255
    return {
        "main_images": endpoint,
        "task_descriptions": ["handover microphone", "handover microphone"],
        "context_object_key": ["left", "right"],
        "reward_env_id": np.array([11, 29]),
        "reward_episode_start": np.array(starts, dtype=bool),
        "reward_valid": np.array(valid, dtype=bool),
        "reward_initial_observation": {
            "main_images": initial,
            "context_object_key": ["left", "right"],
        },
        "dones": np.array(done, dtype=bool),
        "reward_observation_frames": dense,
        "reward_frame_mask": mask,
        "reward_simulator_success": np.asarray(native) > 0,
        "reward_native_reward": np.asarray(native),
        "reward_discount": np.full(2, 0.999**20),
        "reward_bootstrap_mask": ~(np.asarray(native) > 0),
    }


def run_trace(sampler, reward_mode, context_mode, monkeypatch):
    monkeypatch.setattr(rlinf_reward, "sample_prefix_history", sampler)
    model = rlinf_reward.RobometerHTTPRewardModel(OmegaConf.create({
        "server_url": "http://127.0.0.1:1",
        "reward_mode": reward_mode,
        "context_match_mode": context_mode,
        "num_action_chunks": 20,
        "max_frames": 8,
        "pbrs_beta": 0.3,
    }))
    model.client.close()
    model.client = PrefixScorer()
    chunks = [
        payload([True, True], [True, True], [20, 20], [False, False], offsets=[0, 70]),
        payload([False, False], [True, True], [6, 20], [True, False], offsets=[20, 90], native=[1.0, 0.0]),
        payload([False, False], [False, True], [0, 13], [True, True], offsets=[26, 110]),
        payload([True, True], [True, True], [20, 20], [False, False], offsets=[150, 180]),
    ]
    rewards, videos = [], []
    for chunk in chunks:
        rewards.append(model.compute_reward(chunk))
        videos.append(copy.deepcopy(model.get_video_info()))
    return rewards, videos, model.client.samples, model._episodes


def assert_nested_equal(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    elif isinstance(actual, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


@pytest.mark.parametrize("reward_mode", ["progress", "progress_delta", "single_stage", "progress_pbrs"])
@pytest.mark.parametrize("context_mode", ["fixed", "arm"])
def test_chunk_rewards_prefixes_context_and_terminal_handling_match_legacy(
    reward_mode, context_mode, monkeypatch
):
    def legacy(history, maximum):
        return sample_prefix(np.stack(history), maximum)

    expected = run_trace(legacy, reward_mode, context_mode, monkeypatch)
    actual = run_trace(sample_prefix_history, reward_mode, context_mode, monkeypatch)
    for actual_reward, expected_reward in zip(actual[0], expected[0], strict=True):
        assert torch.equal(actual_reward, expected_reward)
    assert actual[0][2][0].count_nonzero().item() == 0, "Padding must remain unscored"
    for actual_video, expected_video in zip(actual[1], expected[1], strict=True):
        assert_nested_equal(actual_video, expected_video)
    assert len(actual[2]) == len(expected[2])
    for actual_sample, expected_sample in zip(actual[2], expected[2], strict=True):
        assert actual_sample.sample_id == expected_sample.sample_id
        assert actual_sample.task == expected_sample.task
        assert actual_sample.context_object_key == expected_sample.context_object_key
        np.testing.assert_array_equal(actual_sample.frames, expected_sample.frames)
    reset_samples = [sample for sample in actual[2] if sample.sample_id.endswith(":reset")]
    assert len(reset_samples) == (4 if reward_mode in {"progress_delta", "progress_pbrs"} else 0)
    assert all(len(sample.frames) == 1 for sample in reset_samples)
    assert actual[3].keys() == expected[3].keys()
    for env_id, episode in actual[3].items():
        assert episode.progress == expected[3][env_id].progress
        assert episode.context_demo_sha256 == expected[3][env_id].context_demo_sha256
        np.testing.assert_array_equal(np.stack(episode.frames), np.stack(expected[3][env_id].frames))
