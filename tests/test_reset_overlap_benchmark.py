"""CPU safety/proof gates for the bounded native overlap diagnostic."""

import copy
import importlib.util
import subprocess
from pathlib import Path

import pytest


FILE = Path(__file__).resolve().parents[1] / "scripts/benchmark_reset_overlap.py"
SPEC = importlib.util.spec_from_file_location("reset_overlap_benchmark_test", FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def case():
    return {"rows": [{
        "cycle": cycle, "warmup": cycle == 0, "requested_seed": 30 + cycle,
        "actual_seed": 30 + cycle, "instruction": f"native scene {cycle}",
        "native_info": {"object": "can", "{a}": "left"},
        "context": {"context_object_key": "left"}, "object_poses": {"can": [.1, .2]},
        "render_pci": "0000:f1:00.0", "state": [0.] * 14,
        "cameras": {"head": {"sha256": "a"}, "left": {"sha256": "b"}},
        "rng_before": {"torch": "x"}, "rng_after": {"torch": "y"},
        "reset_seconds": 3., "pair_seconds": 5.,
        "sac": {"online_state_sha256": "same", "seconds": 2.},
    } for cycle in range(3)]}


def test_exact_scene_rng_pixels_and_matched_sac_are_required():
    baseline, overlap = case(), case()
    overlap["rows"][1]["pair_seconds"] = 3.5
    result = MODULE.compare_results(baseline, overlap)
    assert result["status"] == "passed"
    assert result["comparisons"][1]["observed_pair_seconds_saved"] == 1.5


@pytest.mark.parametrize("field,value,proof", [
    ("actual_seed", 901, "identity_exact"),
    ("instruction", "wrong accepted scene", "identity_exact"),
    ("context", {"context_object_key": "right"}, "identity_exact"),
    ("object_poses", {"can": [.2, .1]}, "identity_exact"),
    ("state", [.01] + [0.] * 13, "state_exact"),
    ("cameras", {"head": {"sha256": "changed"}, "left": {"sha256": "b"}}, "pixels_exact"),
    ("rng_before", {"torch": "different"}, "rng_before_exact"),
    ("rng_after", {"torch": "different"}, "rng_after_exact"),
    ("sac", {"online_state_sha256": "changed", "seconds": 2.}, "sac_weights_exact"),
])
def test_proof_mismatch_is_reported_without_claiming_pass(field, value, proof):
    baseline, overlap = case(), copy.deepcopy(case())
    overlap["rows"][1][field] = value
    result = MODULE.compare_results(baseline, overlap)
    assert result["status"] == "mismatch"
    assert result["comparisons"][1][proof] is False


def test_incomplete_scene_receipts_cannot_pass():
    incomplete = case()
    incomplete["rows"].pop()
    with pytest.raises(ValueError):
        MODULE.compare_results(case(), incomplete)
    assert MODULE.compare_results(incomplete, incomplete)["status"] == "mismatch"


def test_owned_child_cleanup_is_bounded_and_does_not_signal_other_pids():
    class Child:
        def __init__(self):
            self.calls = []

        def poll(self):
            return None

        def terminate(self):
            self.calls.append("terminate")

        def kill(self):
            self.calls.append("kill")

        def wait(self, *, timeout):
            self.calls.append(("wait", timeout))
            if "kill" not in self.calls:
                raise subprocess.TimeoutExpired("owned fixture", timeout)

    child = Child()
    MODULE.stop_owned(child)
    assert child.calls == ["terminate", ("wait", 5), "kill", ("wait", 5)]


@pytest.mark.parametrize("flag,value", [("--timeout", "181"), ("--sac-blocks", "21")])
def test_oversized_diagnostic_is_rejected_before_gpu_import(tmp_path, flag, value):
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    result = subprocess.run([
        __import__("sys").executable, str(FILE), "--checkout-root", str(tmp_path),
        "--saved-config", str(config), "--output", str(tmp_path / "unused"), flag, value,
    ], text=True, capture_output=True)
    assert result.returncode == 2
    assert not (tmp_path / "unused").exists()

