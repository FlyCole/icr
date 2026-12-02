#!/usr/bin/env python3
"""Resume the refined batch with a final-evaluation gate before Robometer."""

import json
import math

from resume_motus_after_handover_skip import AfterHandoverSkip, continuation


BASELINES = ("motus", "simulator")
COMPARISON = (*BASELINES, "icon")


def gate_decision(task, results, *, baselines=BASELINES):
    """Compare successful episodes from same-task, completed 150-scene evaluations."""
    comparison = (*baselines, "icon")
    counts = {}
    for row in results:
        method = row["method"]
        if row["task"] != task or method not in comparison:
            continue
        n = row.get("successes")
        rate = row.get("success_rate")
        if (method in counts or row.get("stage") != "eval" or row.get("passed") is not True
            or row.get("episodes") != 150 or type(n) is not int or not 0 <= n <= 150
            or not isinstance(rate, (float, int)) or not math.isclose(n / 150, rate, rel_tol=0, abs_tol=1e-6)):
            raise ValueError(f"Invalid or duplicate final evaluation for {task}/{method}")
        counts[method] = n
    missing = [method for method in comparison if method not in counts]
    decision = "incomplete"
    if not missing:
        decision = "skip" if any(counts["icon"] < counts[m] for m in baselines) else "run"
    return {"decision": decision, "successes": counts, "missing": missing}


class IconGatedSuite(AfterHandoverSkip):
    def __init__(self, args, manifest):
        self._verified_task = None
        self._held_out_sha = None
        super().__init__(args, manifest)
        self.state["icon_gate_decisions"] = {}

    def ensure_seeds(self, task):
        path = super().ensure_seeds(task)
        self._verified_task = task
        self._held_out_sha = continuation.sha(path)
        return path

    def execution_plan(self):
        # Construction and preflight enumerate this before any task's seeds have
        # been verified. Their plan and storage budget include every candidate.
        return tuple((task, self._eligible_methods(task, methods)) for task, methods in super().execution_plan())

    def _eligible_methods(self, task, methods):
        for method in methods:
            # Suite.execute requests the next method only after publishing the
            # previous final result. No reward service starts before this yield.
            if method == "robometer" and self._verified_task == task and not self._allow_robometer(task):
                continue
            yield method

    def _allow_robometer(self, task):
        record = gate_decision(task, self.results)
        directory = continuation.suite.task_directory(self.out, task, self.tasks)
        path = directory / "icon_gate.json"
        record.update(task=task, episodes=150, held_out_sha256=self._held_out_sha,
                      eval_receipt_sha256={m: continuation.sha(directory / m / "eval/completed.json")
                                           for m in record["successes"]})
        decision = record["decision"]
        # A previously completed Robometer evaluation still follows the suite's
        # original checkpoint and evaluation validation path on resume.
        keep_completed = (directory / "robometer/eval/completed.json").is_file()
        if keep_completed and not (directory / "robometer/train/completed.json").is_file():
            raise RuntimeError(f"Existing Robometer evaluation lacks its training receipt: {task}")
        if keep_completed and decision != "run":
            record["retained_existing_evaluation"] = True
        if path.exists():
            previous = continuation.read_json(path)
            if previous != record and previous["decision"] != "incomplete":
                raise RuntimeError(f"Final ICON gate evidence changed: {path}")
        else:
            previous = None
        if previous != record:
            directory.mkdir(parents=True, exist_ok=True)
            continuation.suite.base.write_json(path, record)
        self.state["icon_gate_decisions"][task] = record
        if decision == "run" or keep_completed:
            return True
        name = f"{task}/robometer"
        if name not in self.state["skipped_methods"]:
            self.state["skipped_methods"].append(name)
        stage = "skipped_by_icon_gate" if decision == "skip" else "missing_gate_prerequisites"
        self.status(f"{name}/{stage}", global_step=None)
        return False


def main(argv=None, *, suite_class=IconGatedSuite):
    args = continuation.parse_args(argv)
    if args.prepare_only or not (args.resume or args.check_only):
        raise SystemExit("Use --resume or --check-only on the existing continuation")
    for name in ("continuation_manifest.json", "experiment_status.json", "source_pins.json"):
        if not (args.output_root / name).is_file():
            raise RuntimeError(f"Missing existing continuation file: {name}")
    manifest = continuation.prepare_continuation(args.output_root, args.source_suite)
    instance = suite_class(args, manifest)
    if args.check_only:
        print(json.dumps(instance.preflight(), indent=2))
    else:
        instance.execute()


if __name__ == "__main__":
    main()
