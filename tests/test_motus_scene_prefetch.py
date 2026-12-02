import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import evaluate_motus_repeats as repeats
    import motus_scene_prefetch as prefetch
    import prepare_motus_suite_seeds as validator
finally:
    sys.path.pop(0)


def proof(seed):
    return {"setup_demo_success": True, "play_once_success": seed % 3 != 0,
            "actual_seed": seed + 1 if seed == 1006 else seed}


@contextmanager
def simulated_expert():
    scratch = Path(os.environ["ICR_TEST_EXPERT_SCRATCH"])

    def check(seed):
        (scratch / f"started-{seed}").write_text(str(os.getpid()))
        # Make the later candidate finish first using a handshake, independent
        # of interpreter startup time or how this host schedules the two PIDs.
        if str(seed) == os.getenv("ICR_TEST_BLOCK_SEED"):
            done = scratch / f"done-{seed + 1}"
            deadline = time.monotonic() + 8
            while not done.exists():
                if time.monotonic() >= deadline:
                    raise RuntimeError("The next scene never ran concurrently")
                time.sleep(0.02)
        if str(seed) == os.getenv("ICR_TEST_CRASH_SEED"):
            os._exit(21)
        (scratch / f"done-{seed}").write_text(str(os.getpid()))
        return proof(seed)

    yield check


@pytest.fixture
def fake_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("ICR_TEST_EXPERT_SCRATCH", str(tmp_path))
    monkeypatch.setattr(prefetch, "_worker_command",
                        lambda settings: [sys.executable, "-u", str(Path(__file__).resolve()), "--test-expert"])
    return tmp_path


def settings(tmp_path, label):
    task = "shake_bottle"
    for name, seeds in (("training", [5]), ("candidates", list(range(1000, 1160)))):
        (tmp_path / f"{name}.json").write_text(json.dumps({task: {"success_seeds": seeds}}))
    state_dir = tmp_path / label
    state_dir.mkdir()
    return validator.parse_args(["--task", task, "--max-actions", "700", "--max-attempts", "160",
        "--train-seeds", str(tmp_path / "training.json"), "--candidate-eval", str(tmp_path / "candidates.json"),
        "--state-dir", str(state_dir), "--output", str(state_dir / "held_out.json")])


def scalar_scan(args, target, checker):
    return validator.validate_candidates(
        task=args.task, candidates=validator.read_seeds(args.candidate_eval, args.task),
        training=validator.read_seeds(args.train_seeds, args.task), state_dir=args.state_dir,
        output=args.output, identity=repeats.validation_identity(validator, args, target),
        checker=checker, target=target, max_attempts=args.max_attempts, max_seconds=args.max_seconds)


def test_parallel_completion_order_preserves_scalar_proofs_and_receipt(fake_workers, monkeypatch):
    scalar = settings(fake_workers, "scalar")
    parallel = settings(fake_workers, "parallel")
    target = 5
    expected = scalar_scan(scalar, target, proof)
    monkeypatch.setenv("ICR_TEST_BLOCK_SEED", "1000")
    result = repeats._run_parallel_validation_scan(validator, parallel, target, 2)

    # Seed 1000 waited for 1001's result from a separate process.
    assert (fake_workers / "done-1001").read_text() != (fake_workers / "done-1000").read_text()
    got = repeats.read(parallel.state_dir / "state.json")
    reference = repeats.read(scalar.state_dir / "state.json")
    assert any(not row["accepted"] for row in got["checks"])
    assert next(row for row in got["checks"] if row["requested_seed"] == 1006)["accepted"] is False
    assert got["checks"] == reference["checks"]
    assert result["accepted_seeds"] == expected["accepted_seeds"]
    assert parallel.output.read_bytes() == scalar.output.read_bytes()
    assert repeats.validation_receipt(validator, parallel, result["identity"], target) == result


def test_prefetch_resumes_existing_scalar_state_at_its_saved_cursor(fake_workers, monkeypatch):
    args = settings(fake_workers, "resume")
    def interrupt(seed):
        if seed == 1002:
            raise KeyboardInterrupt
        return proof(seed)

    with pytest.raises(KeyboardInterrupt):
        scalar_scan(args, 4, interrupt)
    assert repeats.read(args.state_dir / "state.json")["next_candidate_index"] == 3
    result = repeats._run_parallel_validation_scan(validator, args, 4, 2)
    assert result["accepted_seeds"] == [1000, 1001, 1003, 1004]
    assert not any((fake_workers / f"started-{seed}").exists() for seed in range(1000, 1003))

    def unexpected_pool(*args, **kwargs):
        pytest.fail("A completed set must not start extra workers")
    monkeypatch.setattr(prefetch, "OrderedExpertPool", unexpected_pool)
    assert repeats._run_parallel_validation_scan(validator, args, 4, 2)["accepted_seeds"] == result["accepted_seeds"]


def test_dead_expert_cannot_be_recorded_as_a_failed_scene_and_sibling_is_reaped(fake_workers, monkeypatch):
    args = settings(fake_workers, "crash")
    monkeypatch.setenv("ICR_TEST_BLOCK_SEED", "1000")
    monkeypatch.setenv("ICR_TEST_CRASH_SEED", "1000")
    with pytest.raises(prefetch.ExpertPoolError):
        repeats._run_parallel_validation_scan(validator, args, 2, 2)
    state = repeats.read(args.state_dir / "state.json")
    assert not state["checks"] and not state["accepted_seeds"]
    assert not args.output.exists()
    for seed in (1000, 1001):
        pid = int((fake_workers / f"started-{seed}").read_text())
        assert not Path(f"/proc/{pid}").exists()


if __name__ == "__main__" and sys.argv[1:] == ["--test-expert"]:
    prefetch.serve_expert_pipe(simulated_expert)
