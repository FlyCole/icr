"""Resume an unstarted final evaluation after a completed Motus queue training.

Uses the original resolved evaluation recipe and completed checkpoint. Never
restarts training, starts a reward service, or overwrites existing evaluation
outputs. The original failure and approved control-plane source changes are
preserved in a separate recovery receipt. --check-only performs no writes.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import run_motus_click_bell_noise20_queue as queue

ROOT = Path(__file__).resolve().parents[1]
CONTROL_PLANE_FILES = (
    "scripts/run_motus_click_bell_noise20_queue.py",
    "scripts/run_motus_noise20_experiment.py",
)


def validate_plan(out: Path, method="robometer", *, root=ROOT):
    out = Path(out).absolute()
    manifest_path = out / "queue_run/experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    state = json.loads((out / "experiment_status.json").read_text())
    if state.get("stage") not in {"failed", "stopped"}:
        raise RuntimeError("Recovery requires a failed/stopped queue, not an active or completed run")
    methods = manifest["ordered_methods"]
    task = manifest["task"]
    if not methods or methods[-1] != method:
        raise RuntimeError("This recovery handles only the queue's final method evaluation")
    completed = state.get("completed_stages", [])
    if f"{method}/train" not in completed or f"{method}/eval" in completed:
        raise RuntimeError("Final training must be completed and evaluation must be unstarted")
    run = queue.stage_path(method, "run", out=out, task=task)
    evaluation = queue.stage_path(method, "eval", out=out, task=task)
    if evaluation.exists() or evaluation.with_suffix(".log").exists() or (run / "evaluation.json").exists():
        raise RuntimeError("Evaluation output already exists; refusing to overwrite it")
    if (out / "summary.json").exists():
        raise RuntimeError("Queue summary already exists")
    checkpoint = queue.checkpoint_path(method, out=out, task=task)
    saved_proof = json.loads((run / "checkpoint_validation.json").read_text())
    if Path(saved_proof["checkpoint"]) != checkpoint or not saved_proof.get("full_weights_and_replay_present"):
        raise RuntimeError("Original checkpoint validation proof is missing or mismatched")
    proof = queue.verify_checkpoint(method, out=out, task=task)
    if not proof.get("controller_replicas_identical"):
        raise RuntimeError("Completed checkpoint has inconsistent controller replicas")
    previous = json.loads((out / "queue_run/completed_evaluations.json").read_text())
    results = previous["results"]
    if [row["method"] for row in results] != methods[:-1]:
        raise RuntimeError("Completed preceding evaluations do not match queue order")
    for row in results:
        recorded = json.loads((queue.stage_path(row["method"], "run", out=out, task=task) / "evaluation.json").read_text())
        if row != recorded:
            raise RuntimeError("Preceding completed evaluation differs from its saved receipt")

    pins, changes = {}, {}
    allowed = {str(root / name) for name in CONTROL_PLANE_FILES}
    for name, identity in manifest["source_model_context_pins"].items():
        current = queue.base.file_identity(Path(name), hash_contents="sha256" in identity)
        if current != identity:
            if name not in allowed:
                raise RuntimeError(f"Original inference/source/model/context pin changed: {name}")
            changes[name] = {"original": identity, "recovery": current}
        pins[name] = current
    for name in (root / "scripts/resume_motus_queue_evaluation.py", root / "scripts/run_motus_click_bell_noise20_queue.py"):
        pins[str(name)] = queue.base.file_identity(name)

    reward_mode = manifest.get("reward_mode", "single_stage")
    beta = manifest.get("pbrs_beta", queue.PBRS_BETA)
    penalty = manifest.get("progress_penalty_weight", queue.PENALTY_WEIGHT)
    lowmem = manifest.get("low_gpu_memory", False)
    config = queue.context.compose_config(
        queue.config_name(method, evaluation=True, task=task, reward_mode=reward_mode),
        queue.stage_overrides(method, "eval", out=out, task=task,
                              penalty_weight=penalty, low_gpu_memory=lowmem,
                              reward_mode=reward_mode, pbrs_beta=beta),
    )
    if config != manifest["configurations"][method]["eval"]:
        raise RuntimeError("Evaluation recipe differs from the original resolved launch manifest")
    queue.verify_config(config, method, "eval", out=out, task=task,
                        penalty_weight=penalty, low_gpu_memory=lowmem,
                        reward_mode=reward_mode, pbrs_beta=beta)
    if config["reward"]["use_reward_model"]:
        raise RuntimeError("Final evaluation must not start reward-model inference")
    return {
        "output_root": str(out), "method": method, "task": task,
        "reward_mode": reward_mode, "pbrs_beta": beta,
        "progress_penalty_weight": penalty, "low_gpu_memory": lowmem,
        "checkpoint": str(checkpoint), "checkpoint_validation": proof,
        "evaluation_config": config, "prior_state": state,
        "preceding_results": results, "ordered_methods": methods,
        "pins": pins, "control_plane_changes": changes,
        "original_manifest": str(manifest_path),
        "original_manifest_sha256": queue.base.file_identity(manifest_path)["sha256"],
        "training_restarted": False, "reward_server_required": False,
    }


class EvaluationRecovery(queue.QueueSupervisor):
    def _execute_locked(self):
        plan = validate_plan(self.out, self.method)
        consumers = queue.deferred.source_consumers({
            "repo_root": str(ROOT),
            "stage_root": str(ROOT / "outputs/staged_rollout_defaults_20261105/repo"),
        })
        if consumers:
            raise RuntimeError("Another source-consuming GPU job is active: " + json.dumps(consumers))
        queue.base.require_storage(out=self.out)
        self.pins = plan["pins"]
        self.state = copy.deepcopy(plan["prior_state"])
        self.state.update(
            supervisor_pid=os.getpid(), method=self.method, child_pid=None,
            child_session=None, child_returncode=None, owned_icon_pid=None,
            owned_robometer_pid=None, error=None, cleanup_errors=[],
            resumed_evaluation_only=True, global_step=0,
        )
        self.owns_run = True
        self.state["recovery_started_at_utc"] = queue.noise.utc_now()
        name = "evaluation_recovery_" + queue.noise.utc_now().replace(":", "-") + ".json"
        receipt = self.run_dir / name
        with receipt.open("x") as handle:
            json.dump(dict(plan, supervisor_pid=os.getpid(), started_at_utc=queue.noise.utc_now()), handle, indent=2)
        self.state["recovery_receipt"] = str(receipt)
        self.status(f"{self.method}/eval_recovery", log_path=None)
        self.run_stage(self.method, "eval")
        result = queue.evaluation_result(
            self.method, out=self.out, task=self.task, penalty_weight=self.penalty_weight,
            low_gpu_memory=self.low_gpu_memory, **self.reward_options(),
        )
        queue.base.write_json(
            queue.stage_path(self.method, "run", out=self.out, task=self.task) / "evaluation.json", result
        )
        results = plan["preceding_results"] + [result]
        queue.base.write_json(self.run_dir / "completed_evaluations.json", {"task": self.task, "results": results})
        queue.base.write_json(self.out / "summary.json", {
            "task": self.task, "progress_penalty_weight": self.penalty_weight,
            "ordered_methods": plan["ordered_methods"], "low_gpu_memory": self.low_gpu_memory,
            **self.reward_options(), "evaluations": results,
            "resumed_evaluation_only": True, "recovery_receipt": str(receipt),
        })
        self.status("complete", evaluations=results, child_pid=None, owned_icon_pid=None,
                    owned_robometer_pid=None, error=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--method", choices=queue.SUPPORTED_METHODS, default="robometer")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.check_only:
        plan = validate_plan(args.output_root, args.method)
        print(json.dumps({key: value for key, value in plan.items()
                          if key not in {"pins", "evaluation_config", "prior_state", "preceding_results"}}, indent=2))
        return 0
    manifest = json.loads((args.output_root / "queue_run/experiment_manifest.json").read_text())
    settings = argparse.Namespace(
        task=manifest["task"], methods=(args.method,), method=args.method,
        output_root=args.output_root, penalty_weight=manifest.get("progress_penalty_weight", .1),
        low_gpu_memory=manifest.get("low_gpu_memory", False),
        reward_mode=manifest.get("reward_mode", "single_stage"),
        pbrs_beta=manifest.get("pbrs_beta", .3), smoke_only=False,
    )
    return EvaluationRecovery(settings).main()


if __name__ == "__main__":
    raise SystemExit(main())
