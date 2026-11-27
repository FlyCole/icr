"""Held-out scene provenance and resumable native-expert filtering, without CUDA."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "suite_seed_validator", ROOT / "scripts/prepare_motus_suite_seeds.py")
seeds = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seeds)


def proof(seed, *, setup=True, success=True, actual=None):
    return {"setup_demo_success": setup, "play_once_success": success,
            "actual_seed": seed if actual is None else actual, "cost_time": 0.01}


def run(tmp_path, checker, **options):
    return seeds.validate_candidates(
        task="test", candidates=[100, 101, 102], training=[0, 1, 2],
        output=tmp_path / "eval.json", state_dir=tmp_path / "state",
        identity={"task": "test", "fixed_input_hash": "fixture"},
        checker=checker, target=3, max_attempts=options.pop("max_attempts", 10), **options)


def test_only_explicit_native_expert_successes_survive_and_scene_identity_matches(tmp_path):
    def check(seed):
        if seed == 100:
            return proof(seed, setup=False)
        if seed == 101:
            return proof(seed, success=False)
        if seed == 102:
            return proof(seed, actual=103)
        return proof(seed)

    receipt = run(tmp_path, check)
    assert receipt["passed"] is True
    assert receipt["provenance"] == "native_expert_verified"
    assert receipt["accepted_seeds"] == [103, 104, 105]
    assert receipt["checks_completed"] == 6
    frozen = json.loads((tmp_path / "eval.json").read_text())
    assert frozen["test"]["success_seeds"] == [103, 104, 105]
    assert receipt["output_sha256"] == seeds.sha256_file(tmp_path / "eval.json")


def test_interrupted_inflight_scene_is_not_retried_and_partial_proofs_resume(tmp_path):
    checked = []

    def interrupted(seed):
        checked.append(seed)
        if seed == 101:
            raise KeyboardInterrupt()
        return proof(seed)

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, interrupted)
    state = json.loads((tmp_path / "state/state.json").read_text())
    assert state["accepted_seeds"] == [100]
    assert state["next_candidate_index"] == 2
    resumed = []

    def check(seed):
        resumed.append(seed)
        return proof(seed)

    receipt = run(tmp_path, check)
    assert resumed == [102, 103]
    assert receipt["accepted_seeds"] == [100, 102, 103]


def test_no_output_or_passing_receipt_when_candidate_budget_is_exhausted(tmp_path):
    with pytest.raises(RuntimeError, match="Only 0/3"):
        run(tmp_path, lambda seed: proof(seed, success=False), max_attempts=3)
    assert not (tmp_path / "eval.json").exists()
    assert not (tmp_path / "eval.validation.json").exists()
    assert json.loads((tmp_path / "state/state.json").read_text())["phase"] == "attempt_limit"


def test_training_overlap_is_excluded_even_when_extending_candidate_pool():
    assert seeds.candidate_stream([100, 101], {101, 102, 104}, 4) == [100, 103, 105, 106]


def test_upstream_path_preserves_exact_first_150_and_rejects_different_candidates(tmp_path):
    upstream = tmp_path / "upstream.json"
    values = list(range(1000, 1260))
    upstream.write_text(json.dumps({"shake_bottle": {"success_seeds": values}}))
    assert seeds.upstream_scenes("shake_bottle", values[:150], [1, 2], upstream_path=upstream) == values[:150]
    assert seeds.upstream_scenes("shake_bottle", values[1:151], [1], upstream_path=upstream) is None
    with pytest.raises(ValueError, match="overlap"):
        seeds.upstream_scenes("shake_bottle", values, [1001], upstream_path=upstream)


def test_resume_input_drift_and_forged_accepted_proof_are_rejected(tmp_path):
    with pytest.raises(RuntimeError):
        run(tmp_path, lambda seed: proof(seed, success=False), max_attempts=3)
    state_path = tmp_path / "state/state.json"
    state = json.loads(state_path.read_text())
    state["identity"]["fixed_input_hash"] = "changed"
    state_path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match="inputs changed"):
        run(tmp_path, lambda seed: proof(seed))
    state["identity"]["fixed_input_hash"] = "fixture"
    state["checks"] = [{**proof(100, success=False), "requested_seed": 100, "accepted": True}]
    state["accepted_seeds"] = [100]
    state_path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match="no valid expert proof"):
        run(tmp_path, lambda seed: proof(seed))


def test_completed_frozen_table_is_never_silently_replaced(tmp_path):
    (tmp_path / "eval.json").write_text(json.dumps({"test": {"success_seeds": [999]}}))
    with pytest.raises(RuntimeError, match="replace a different frozen"):
        run(tmp_path, lambda seed: proof(seed))


def test_completed_receipt_is_read_without_rewriting_frozen_files(tmp_path):
    output = tmp_path / "eval.json"
    training = tmp_path / "train.json"
    accepted = list(range(1000, 1150))
    output.write_text(json.dumps({"test": {"success_seeds": accepted}}))
    training.write_text(json.dumps({"test": {"success_seeds": [0, 1]}}))
    receipt = {"passed": True, "episodes": 150, "task": "test", "identity": {"test": "hash"},
               "accepted_seeds": accepted, "output_sha256": seeds.sha256_file(output)}
    receipt_path = output.with_suffix(".validation.json")
    receipt_path.write_text(json.dumps(receipt))
    before = (output.stat().st_mtime_ns, receipt_path.stat().st_mtime_ns)
    args = SimpleNamespace(output=output, train_seeds=training, task="test")
    assert seeds.completed_receipt(args, {"test": "hash"}) == receipt
    assert before == (output.stat().st_mtime_ns, receipt_path.stat().st_mtime_ns)
    output.write_text(json.dumps({"test": {"success_seeds": accepted[1:] + [1150]}}))
    with pytest.raises(RuntimeError, match="no longer matches"):
        seeds.completed_receipt(args, {"test": "hash"})


@pytest.mark.parametrize("value", [True, 1, None, "true"])
def test_native_outcomes_must_be_explicit_booleans(value):
    if value is True:
        assert seeds.seed_result(100, {**proof(100), "setup_demo_success": value})["accepted"]
    else:
        with pytest.raises(ValueError, match="explicit setup/expert boolean"):
            seeds.seed_result(100, {**proof(100), "setup_demo_success": value})
