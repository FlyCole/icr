#!/usr/bin/env python3
"""Resume the refined batch after its recorded handover Robometer skip."""

import json

import continue_motus_task_suite as continuation


class AfterHandoverSkip(continuation.ContinuationSuite):
    def __init__(self, args, manifest):
        super().__init__(args, manifest)
        receipt = self.out / "manual_skip_handover_mic.json"
        skip = continuation.read_json(receipt)
        expected = {
            "action": "user_requested_skip_task",
            "task": "handover_mic",
            "method": "robometer",
            "output_root": str(self.out),
            "continuation_manifest_sha256": continuation.sha(self.out / "continuation_manifest.json"),
        }
        if any(skip.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Handover skip receipt does not match this continuation: {receipt}")
        completed = [row["method"] for row in self.results if row["task"] == "handover_mic"]
        if completed != ["motus", "simulator", "icon"]:
            raise RuntimeError("Expected the three completed handover evaluations in the source results")
        self.state.update(
            skipped_methods=["handover_mic/robometer"],
            skip_receipt=str(receipt),
            skip_receipt_sha256=continuation.sha(receipt),
            execution_plan=[{"task": task, "methods": list(methods)} for task, methods in self.execution_plan()],
        )

    def execution_plan(self):
        plan = super().execution_plan()
        if plan[0] != ("handover_mic", ("robometer",)):
            raise RuntimeError("Unexpected handover methods in the original continuation plan")
        return plan[1:]


def main(argv=None):
    args = continuation.parse_args(argv)
    if args.prepare_only or not (args.resume or args.check_only):
        raise SystemExit("Use --resume or --check-only on the existing continuation")
    for name in ("continuation_manifest.json", "experiment_status.json", "source_pins.json"):
        if not (args.output_root / name).is_file():
            raise RuntimeError(f"Missing existing continuation file: {name}")
    manifest = continuation.prepare_continuation(args.output_root, args.source_suite)
    instance = AfterHandoverSkip(args, manifest)
    if args.check_only:
        print(json.dumps(instance.preflight(), indent=2))
    else:
        instance.execute()


if __name__ == "__main__":
    main()
