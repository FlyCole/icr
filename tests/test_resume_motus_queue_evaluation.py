"""Recovery validates an unevaluated final policy without repeating training."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "tested_motus_evaluation_recovery", ROOT / "scripts/resume_motus_queue_evaluation.py"
)
recovery = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = recovery
SPEC.loader.exec_module(recovery)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))


def file_pin(path):
    stat = path.stat()
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@pytest.fixture
def previous_queue(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    out = root / "outputs/completed_training"
    configurations = recovery.queue.resolved_configs(
        out=out,
        task="move_can_pot",
        methods=("icon", "robometer"),
        low_gpu_memory=True,
        reward_mode="progress_pbrs",
        pbrs_beta=0.3,
    )
    inference = root / "src/icl_reward/inference.py"
    inference.parent.mkdir(parents=True)
    inference.write_text("unchanged inference source\n")
    control = root / "scripts/run_motus_click_bell_noise20_queue.py"
    control.parent.mkdir(parents=True)
    control.write_text("old queue source\n")
    (control.parent / "resume_motus_queue_evaluation.py").write_text("recovery source\n")
    manifest = {
        "passed": True,
        "task": "move_can_pot",
        "ordered_methods": ["icon", "robometer"],
        "configurations": configurations,
        "source_model_context_pins": {
            str(inference): file_pin(inference),
            str(control): file_pin(control),
        },
        "reward_mode": "progress_pbrs",
        "pbrs_beta": 0.3,
        "progress_penalty_weight": 0.1,
        "low_gpu_memory": True,
        "fresh_training": True,
    }
    status = {
        "stage": "failed",
        "task": "move_can_pot",
        "method": "robometer",
        "queue": ["icon", "robometer"],
        "completed_stages": [
            "icon/smoke", "icon/train", "icon/eval",
            "robometer/smoke", "robometer/train",
        ],
        "supervisor_pid": 999999999,
        "child_pid": None,
        "owned_icon_pid": None,
        "owned_robometer_pid": None,
        "global_step": 400,
        "max_steps": 400,
        "child_returncode": 0,
        "reward_mode": "progress_pbrs",
        "pbrs_beta": 0.3,
        "progress_penalty_weight": 0.1,
        "low_gpu_memory": True,
        "error": "owned reward-service cleanup timed out",
    }
    write_json(out / "queue_run/experiment_manifest.json", manifest)
    write_json(out / "experiment_status.json", status)
    completed = {
        "task": "move_can_pot", "method": "icon",
        "episodes": 150, "successes": 65, "success_rate": 65 / 150,
    }
    write_json(out / "move_can_pot/icon_run/evaluation.json", completed)
    write_json(out / "queue_run/completed_evaluations.json", {
        "task": "move_can_pot", "results": [completed]
    })
    checkpoint = recovery.queue.checkpoint_path("robometer", out=out, task="move_can_pot")
    weights = checkpoint / "actor/model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"unit-test checkpoint; never loaded")
    proof = {
        "checkpoint": str(checkpoint),
        "critic_updates": 7520, "actor_updates": 3760,
        "controller_replicas_identical": True,
        "full_weights_and_replay_present": True,
    }
    write_json(out / "move_can_pot/robometer_run/checkpoint_validation.json", proof)
    training = out / "move_can_pot/robometer_train/tensorboard/config.yaml"
    training.parent.mkdir(parents=True, exist_ok=True)
    training.write_text(yaml.safe_dump(configurations["robometer"]["train"]))
    calls = []

    def verify_checkpoint(method, **kwargs):
        calls.append((method, kwargs))
        if not weights.is_file():
            raise RuntimeError("Missing full noise20 inference checkpoint")
        return copy.deepcopy(proof)

    monkeypatch.setattr(recovery.queue, "verify_checkpoint", verify_checkpoint)
    return {
        "root": root, "out": out, "manifest": manifest, "status": status,
        "checkpoint": checkpoint, "weights": weights,
        "inference": inference, "control": control, "calls": calls,
    }


def validate(previous_queue):
    return recovery.validate_plan(
        previous_queue["out"], method="robometer", root=previous_queue["root"]
    )


def test_valid_plan_is_read_only_and_preserves_completed_icon(previous_queue):
    root = previous_queue["root"]
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    plan = validate(previous_queue)
    assert plan
    assert previous_queue["calls"]
    after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert after == before
    assert not (previous_queue["out"] / "move_can_pot/robometer_eval").exists()


def test_active_stage_cannot_be_recovered(previous_queue):
    status = previous_queue["status"]
    status["stage"] = "robometer/train"
    write_json(previous_queue["out"] / "experiment_status.json", status)
    with pytest.raises(RuntimeError):
        validate(previous_queue)


def test_missing_final_checkpoint_is_rejected(previous_queue):
    previous_queue["weights"].unlink()
    with pytest.raises(RuntimeError, match="checkpoint"):
        validate(previous_queue)


@pytest.mark.parametrize("kind", ["directory", "log", "result"])
def test_an_existing_evaluation_is_not_overwritten(previous_queue, kind):
    out = previous_queue["out"]
    if kind == "directory":
        (out / "move_can_pot/robometer_eval").mkdir()
    elif kind == "log":
        (out / "move_can_pot/robometer_eval.log").write_text("prior evaluation")
    else:
        write_json(out / "move_can_pot/robometer_run/evaluation.json", {"episodes": 150})
    with pytest.raises(RuntimeError):
        validate(previous_queue)


def test_changed_inference_source_is_rejected(previous_queue):
    previous_queue["inference"].write_text("modified inference source\n")
    with pytest.raises(RuntimeError):
        validate(previous_queue)


def test_allowlisted_queue_control_change_is_not_an_inference_change(previous_queue):
    previous_queue["control"].write_text("queue shutdown timeout fix\n")
    assert validate(previous_queue)


def test_unfinished_training_cannot_be_turned_into_final_evaluation(previous_queue):
    status = previous_queue["status"]
    status["completed_stages"].remove("robometer/train")
    write_json(previous_queue["out"] / "experiment_status.json", status)
    with pytest.raises(RuntimeError):
        validate(previous_queue)


def test_already_recorded_eval_stage_is_rejected(previous_queue):
    status = previous_queue["status"]
    status["completed_stages"].append("robometer/eval")
    write_json(previous_queue["out"] / "experiment_status.json", status)
    with pytest.raises(RuntimeError):
        validate(previous_queue)


def test_missing_completed_icon_result_is_rejected(previous_queue):
    (previous_queue["out"] / "move_can_pot/icon_run/evaluation.json").unlink()
    with pytest.raises((RuntimeError, FileNotFoundError)):
        validate(previous_queue)


def test_modified_saved_evaluation_recipe_is_rejected(previous_queue):
    manifest = previous_queue["manifest"]
    manifest["configurations"]["robometer"]["eval"]["rollout"]["model"]["openpi"]["action_chunk"] = 16
    write_json(previous_queue["out"] / "queue_run/experiment_manifest.json", manifest)
    with pytest.raises(RuntimeError):
        validate(previous_queue)


def test_existing_queue_summary_cannot_be_recovered(previous_queue):
    write_json(previous_queue["out"] / "summary.json", {"evaluations": []})
    with pytest.raises(RuntimeError, match="summary"):
        validate(previous_queue)


def test_only_final_queue_method_can_be_recovered(previous_queue):
    manifest = previous_queue["manifest"]
    manifest["ordered_methods"] = ["robometer", "icon"]
    write_json(previous_queue["out"] / "queue_run/experiment_manifest.json", manifest)
    with pytest.raises(RuntimeError, match="final method"):
        validate(previous_queue)


def test_mismatched_original_checkpoint_proof_is_rejected(previous_queue):
    write_json(previous_queue["out"] / "move_can_pot/robometer_run/checkpoint_validation.json", {
        "checkpoint": "/unrelated/global_step_400", "full_weights_and_replay_present": True
    })
    with pytest.raises(RuntimeError, match="proof"):
        validate(previous_queue)


def test_recovery_executes_only_evaluation_and_preserves_original_evidence(previous_queue, monkeypatch):
    out = previous_queue["out"]
    plan = validate(previous_queue)
    icon_receipt = out / "move_can_pot/icon_run/evaluation.json"
    manifest = out / "queue_run/experiment_manifest.json"
    prior_icon = icon_receipt.read_bytes()
    prior_manifest = manifest.read_bytes()
    monkeypatch.setattr(recovery, "validate_plan", lambda *_args, **_kwargs: copy.deepcopy(plan))
    monkeypatch.setattr(recovery.queue.deferred, "source_consumers", lambda *_args: [])
    monkeypatch.setattr(recovery.queue.base, "require_storage", lambda **_kwargs: None)
    settings = SimpleNamespace(
        task="move_can_pot", methods=("robometer",), method="robometer",
        output_root=out, penalty_weight=0.1, low_gpu_memory=True,
        reward_mode="progress_pbrs", pbrs_beta=0.3, smoke_only=False,
    )
    supervisor = recovery.EvaluationRecovery(settings)
    executed = []

    def run_stage(method, stage):
        executed.append((method, stage))
        assert stage == "eval", "Recovery must never train or run another smoke"
        supervisor.state["completed_stages"].append(f"{method}/{stage}")

    def unexpected_service():
        raise AssertionError("Evaluation must not start a reward server")

    monkeypatch.setattr(supervisor, "run_stage", run_stage)
    monkeypatch.setattr(supervisor, "start_icon", unexpected_service)
    monkeypatch.setattr(supervisor, "start_robometer", unexpected_service)
    result = {
        "task": "move_can_pot", "method": "robometer", "episodes": 150,
        "successes": 75, "success_rate": 0.5,
    }
    monkeypatch.setattr(recovery.queue, "evaluation_result", lambda *_args, **_kwargs: result)
    supervisor._execute_locked()

    assert executed == [("robometer", "eval")]
    assert icon_receipt.read_bytes() == prior_icon
    assert manifest.read_bytes() == prior_manifest
    receipts = list((out / "queue_run").glob("evaluation_recovery_*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["prior_state"]["stage"] == "failed"
    assert receipt["prior_state"]["error"] == previous_queue["status"]["error"]
    assert receipt["training_restarted"] is False
    assert receipt["reward_server_required"] is False
    summary = json.loads((out / "summary.json").read_text())
    assert summary["ordered_methods"] == ["icon", "robometer"]
    assert summary["evaluations"] == plan["preceding_results"] + [result]
    assert summary["resumed_evaluation_only"] is True
    status = json.loads((out / "experiment_status.json").read_text())
    assert status["stage"] == "complete"
    assert status["error"] is None
    assert "robometer/eval" in status["completed_stages"]
