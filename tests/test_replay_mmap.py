"""File backing must preserve cache values, eviction and checkpoint payloads."""

from __future__ import annotations

import copy

import pytest
import torch

from icl_reward import replay_mmap
from rlinf.data.storage.replay.buffer import TrajectoryCache, clone_dict_of_tensors


def trajectory(length, offset):
    return {
        "images": torch.arange(length * 12, dtype=torch.uint8).reshape(length, 2, 2, 3) + offset,
        "state": {"positions": torch.arange(length * 2, dtype=torch.float64).reshape(length, 2) + offset},
        "rewards": torch.arange(length, dtype=torch.float32) + offset,
        "valid": torch.arange(length) % 2 == 0,
        "label": "preserved",
    }


def assert_equal(expected, actual):
    assert expected.keys() == actual.keys()
    for key, value in expected.items():
        if isinstance(value, dict):
            assert_equal(value, actual[key])
        elif isinstance(value, torch.Tensor):
            assert torch.equal(value, actual[key])
        else:
            assert value == actual[key]


def test_mmap_preserves_cache_eviction_growth_and_checkpoint(tmp_path, monkeypatch):
    original = TrajectoryCache._alloc_buffer_like
    monkeypatch.setattr(replay_mmap, "_DIRECTORY", None)
    baseline = TrajectoryCache(2)
    payloads = [(0, trajectory(2, 0)), (1, trajectory(3, 10)), (2, trajectory(2, 20))]
    expected = []
    for index, payload in payloads:
        baseline.put(index, payload)
        expected.append({i: copy.deepcopy(baseline.get(i)) for i in baseline.cache})
    try:
        replay_mmap.install_cache_allocator(tmp_path)
        actual = TrajectoryCache(2)
        for position, (index, payload) in enumerate(payloads):
            actual.put(index, payload)
            assert actual.cache == ({0: 0} if position == 0 else {0: 0, 1: 1} if position == 1 else {1: 1, 2: 0})
            for key, value in expected[position].items():
                assert_equal(value, actual.get(key))
        assert actual.get(0) is None
        buffers = actual.get_buffer()
        assert all(v.device.type == "cpu" for v in buffers.values() if isinstance(v, torch.Tensor))
        assert list(tmp_path.glob("cache-*.bin"))
        checkpoint = tmp_path / "replay.pt"
        # Production _save_trajectory clones cache views before serialization.
        # Keep that path: an un-cloned view would serialize unused cache slots.
        saved = clone_dict_of_tensors(actual.get(2))
        assert saved["images"].untyped_storage().nbytes() == saved["images"].numel()
        torch.save(saved, checkpoint)
        assert_equal(expected[-1][2], torch.load(checkpoint, weights_only=False))
        actual.clear()
        assert actual.get_buffer() is None
        assert actual.cache == {}
    finally:
        TrajectoryCache._alloc_buffer_like = original


def test_mmap_installation_is_idempotent_and_rejects_directory_change(tmp_path, monkeypatch):
    original = TrajectoryCache._alloc_buffer_like
    monkeypatch.setattr(replay_mmap, "_DIRECTORY", None)
    other = tmp_path / "other"
    other.mkdir()
    try:
        replay_mmap.install_cache_allocator(tmp_path)
        allocator = TrajectoryCache._alloc_buffer_like
        replay_mmap.install_cache_allocator(tmp_path)
        assert TrajectoryCache._alloc_buffer_like is allocator
        with pytest.raises(RuntimeError, match="different directory"):
            replay_mmap.install_cache_allocator(other)
    finally:
        TrajectoryCache._alloc_buffer_like = original
