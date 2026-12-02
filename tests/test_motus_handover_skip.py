import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import resume_motus_after_handover_skip as recovery
finally:
    sys.path.pop(0)


@pytest.fixture
def stopped_batch(tmp_path, monkeypatch):
    original = recovery.continuation
    args = SimpleNamespace(output_root=tmp_path)
    rows = [{"task": task, "method": method, "recipe_sha256": "retained"} for task, method in original.COMPLETED]
    manifest = {"source_suite": str(tmp_path.parent), "source_validation": {"completed_results": rows}}
    path = tmp_path / "continuation_manifest.json"
    path.write_text(json.dumps(manifest))
    receipt = tmp_path / "manual_skip_handover_mic.json"
    receipt.write_text(json.dumps({
        "action": "user_requested_skip_task", "task": "handover_mic", "method": "robometer",
        "output_root": str(tmp_path), "continuation_manifest_sha256": original.sha(path),
    }))

    def base_init(instance, args):
        instance.out = args.output_root
        instance.state = {}

    monkeypatch.setattr(original.suite.Suite, "__init__", base_init)
    return args, manifest, receipt


def test_resume_keeps_completed_rows_and_only_skips_remaining_handover(stopped_batch):
    args, manifest, receipt = stopped_batch
    instance = recovery.AfterHandoverSkip(args, manifest)
    assert instance.execution_plan() == recovery.continuation.PLAN[1:]
    assert instance.state["execution_plan"][0]["task"] == "click_alarmclock"
    assert instance.state["skipped_tasks"] == ["shake_bottle_horizontally"]
    assert instance.state["skipped_methods"] == ["handover_mic/robometer"]
    assert instance.state["skip_receipt_sha256"] == recovery.continuation.sha(receipt)
    assert len(instance.results) == 15
    assert [row["method"] for row in instance.results if row["task"] == "handover_mic"] == ["motus", "simulator", "icon"]


@pytest.mark.parametrize("key", ["action", "output_root", "task", "method", "continuation_manifest_sha256"])
def test_resume_refuses_foreign_or_mismatched_receipt(stopped_batch, key):
    args, manifest, receipt = stopped_batch
    record = json.loads(receipt.read_text())
    record[key] = "changed"
    receipt.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="skip receipt"):
        recovery.AfterHandoverSkip(args, manifest)
