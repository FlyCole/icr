import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import evaluate_motus_repeats as repeats
    import prepare_motus_suite_seeds as validator
finally:
    sys.path.pop(0)


@pytest.fixture
def settings(tmp_path):
    task = "shake_bottle"
    for name, seeds in (("training", [1]), ("candidates", list(range(1000, 1160)))):
        (tmp_path / f"{name}.json").write_text(json.dumps({task: {"success_seeds": seeds}}))
    return validator.parse_args(["--task", task, "--max-actions", "700", "--max-attempts", "160",
        "--train-seeds", str(tmp_path / "training.json"), "--candidate-eval", str(tmp_path / "candidates.json"),
        "--state-dir", str(tmp_path / "work"), "--output", str(tmp_path / "held_out.json")])


def native_success(seed):
    return dict(actual_seed=seed, setup_demo_success=True, play_once_success=True)


def test_full_target_reuses_the_original_identity_receipt_and_worker(settings, monkeypatch):
    identity = repeats.validation_identity(validator, settings, 150)
    assert identity == validator.state_identity(settings)
    receipt, worker = Mock(), Mock()
    monkeypatch.setattr(validator, "completed_receipt", receipt)
    monkeypatch.setattr(validator, "worker", worker)
    assert repeats.validation_receipt(validator, settings, identity, 150) is receipt.return_value
    assert repeats._run_validation_scan(validator, settings, 150) is worker.return_value
    receipt.assert_called_once_with(settings, identity)
    worker.assert_called_once_with(settings)


def test_short_target_resumes_native_proofs_and_rejects_tampering(settings, monkeypatch):
    settings.state_dir.mkdir()
    target = 3
    identity = repeats.validation_identity(validator, settings, target)
    assert repeats.validation_receipt(validator, settings, identity, target) is None

    def interrupted(seed):
        if seed == 1001:
            raise KeyboardInterrupt()
        return native_success(seed)

    first = Mock(side_effect=interrupted)
    second = Mock(side_effect=native_success)
    monkeypatch.setattr(validator, "NativeExpertChecker", Mock(side_effect=[first, second]))
    with pytest.raises(KeyboardInterrupt):
        repeats._run_validation_scan(validator, settings, target)
    first.close.assert_called_once()
    saved = repeats.read(settings.state_dir / "state.json")
    assert saved["identity"] == identity and saved["accepted_seeds"] == [1000]
    result = repeats._run_validation_scan(validator, settings, target)
    assert result["accepted_seeds"] == [1000, 1002, 1003]
    second.close.assert_called_once()
    assert repeats.validation_receipt(validator, settings, identity, target) == result
    for incompatible in (2, 150):
        with pytest.raises((RuntimeError, ValueError)):
            repeats.validation_receipt(validator, settings, repeats.validation_identity(validator, settings, incompatible),
                                       incompatible)
    state_path = settings.state_dir / "state.json"
    saved = repeats.read(state_path)
    saved["checks"][0]["actual_seed"] += 1
    validator.atomic_json(state_path, saved)
    with pytest.raises(RuntimeError, match="native proofs"):
        repeats.validation_receipt(validator, settings, identity, target)


def test_watchdog_native_worker_uses_target_from_its_environment(settings, monkeypatch):
    monkeypatch.setenv("ICR_REPEAT_VALIDATION_TARGET", "52")
    worker = Mock()
    monkeypatch.setattr(repeats, "run_native_worker", worker)
    argv = ["--native-worker", "--task", settings.task, "--max-actions", str(settings.max_actions),
            "--train-seeds", str(settings.train_seeds), "--candidate-eval", str(settings.candidate_eval),
            "--state-dir", str(settings.state_dir), "--output", str(settings.output)]
    repeats.scene_validator_main(argv)
    args, target = worker.call_args.args
    assert args.task == settings.task and target == 52
