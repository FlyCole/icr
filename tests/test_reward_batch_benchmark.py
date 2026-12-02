"""CPU-only checks for the optional request-size diagnostic."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/benchmark_reward_replicas.py"
SPEC = importlib.util.spec_from_file_location("request_batch_benchmark", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def samples(counts):
    return [SimpleNamespace(frames=np.zeros((count, 2, 2, 3), np.uint8)) for count in counts]


@pytest.mark.parametrize("batch,uniform,mixed", [
    (2, [2, 2, 2, 2], [2, 2, 2, 2]),
    (4, [4, 4], [2, 2, 4]),
    (8, [8], [2, 2, 4]),
])
def test_exact_shape_group_counts_and_batch8_parallelism(batch, uniform, mixed):
    assert MODULE.request_group_sizes(samples([8] * 8), batch) == uniform
    sizes = MODULE.request_group_sizes(samples([1, 2, 8, 1, 2, 8, 8, 8]), batch)
    assert sizes == mixed and sum(sizes) == 8
    assert min(2, len(uniform)) == (1 if batch == 8 else 2)


def prediction(values, key="left", digest="a" * 64):
    return SimpleNamespace(progress=np.array(values, np.float32), success=None,
                           context_object_key=key, context_demo_sha256=digest)


def test_numerical_differences_are_reported_separately_from_bitwise_equality():
    expected = [prediction([.25, .5])]
    assert MODULE.compare_predictions(expected, expected)["bitwise_equal"]
    tiny = MODULE.compare_predictions(expected, [prediction([.25, .5000005])])
    assert tiny["passed"] and not tiny["bitwise_equal"]
    changed = MODULE.compare_predictions(expected, [prediction([.25, .51])])
    assert not changed["passed"] and changed["max_abs_difference"] > .009


@pytest.mark.parametrize("actual", [prediction([.2], "right"), prediction([.2], digest="b" * 64)])
def test_context_routing_mismatch_remains_a_hard_failure(actual):
    with pytest.raises(AssertionError, match="Selected context identity"):
        MODULE.compare_predictions([prediction([.2])], [actual])


def test_cuda_oom_classification_survives_chained_transport_error():
    oom = RuntimeError("CUDA out of memory. Tried to allocate 2GiB")
    wrapped = RuntimeError("500 Internal Server Error")
    wrapped.__cause__ = oom
    assert MODULE.is_cuda_oom(wrapped)
    assert not MODULE.is_cuda_oom(RuntimeError("500 Internal Server Error"))
    assert not MODULE.is_cuda_oom(MemoryError("CPU allocation failed"))


def test_checkout_root_and_default_cap_are_unchanged(monkeypatch, tmp_path):
    assert (MODULE.ROOT / "src/icl_reward/http.py").is_file()
    monkeypatch.setattr("sys.argv", [str(SOURCE), "--method", "icon", "--checkpoint", str(tmp_path),
                                  "--context-bank", str(tmp_path / "manifest.json"),
                                  "--output", str(tmp_path / "new.json")])
    assert MODULE.arguments().request_batch_sizes == [2]
