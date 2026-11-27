"""Bound inference memory without mixing or altering episode prefixes."""

from __future__ import annotations

import numpy as np
import pytest

from icl_reward.http import ProgressPrediction, ProgressSample, RobometerClient


@pytest.mark.parametrize("limit", [None, 1, 2])
def test_request_limit_preserves_frames_context_and_result_order(monkeypatch, limit):
    client = RobometerClient("http://127.0.0.1:1", max_request_batch_size=limit)
    samples = [
        ProgressSample(
            np.full((2 if i % 3 else 1, 2, 2, 3), i, dtype=np.uint8),
            "move can into pot", str(i), "left" if i % 2 else "right",
        )
        for i in range(8)
    ]
    requests = []

    def predict_batch(batch):
        requests.append(batch)
        return [
            ProgressPrediction(
                np.full(len(s.frames), int(s.sample_id) / 10, dtype=np.float32),
                context_object_key=s.context_object_key,
                context_demo_sha256=("a" if s.context_object_key == "left" else "b") * 64,
            )
            for s in batch
        ]

    monkeypatch.setattr(client, "_predict_batch", predict_batch)
    try:
        predictions = client.predict(samples)
    finally:
        client.close()
    assert [round(p.endpoint, 2) for p in predictions] == [i / 10 for i in range(8)]
    assert [p.context_object_key for p in predictions] == [s.context_object_key for s in samples]
    assert sorted(int(s.sample_id) for batch in requests for s in batch) == list(range(8))
    for batch in requests:
        assert len({s.frames.shape for s in batch}) == 1
        assert len(batch) <= (limit or len(samples))
        for s in batch:
            assert s is samples[int(s.sample_id)]
    if limit is None:
        assert sorted(map(len, requests)) == [3, 5]


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2"])
def test_request_limit_rejects_invalid_values(limit):
    with pytest.raises(ValueError, match="max_request_batch_size"):
        RobometerClient("http://127.0.0.1:1", max_request_batch_size=limit)
