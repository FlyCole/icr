"""Reproduction archives preserve pixels and cannot overwrite a live experiment."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import pytest


PATH = Path(__file__).resolve().parents[1] / "reproducibility/task_suites/reproduce.py"
SPEC = importlib.util.spec_from_file_location("task_suite_reproduction", PATH)
repro = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repro)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(repro.json_bytes(value))


@pytest.fixture
def archive(tmp_path):
    old = tmp_path / "old"
    out = old / "outputs/experiments/example"
    write_json(out / "prepared_manifest.json", {"tasks": ["shake_bottle", "open_microwave"]})
    write_json(out / "source_pins.json", {str(old / "policy.py"): {"sha256": "example"}})
    write_json(out / "benchmark/selection.json", {"selected_envs": 8, "selected_rollout_rounds": 1})
    write_json(out / "inputs/seeds/train.json", {"shake_bottle": {"success_seeds": [1, 2]}})
    write_json(out / "inputs/seeds/eval.json", {"shake_bottle": {"success_seeds": [100, 101]}})
    accepted = {"shake_bottle": {"success_seeds": [100, 101]}}
    write_json(out / "inputs/seeds/validated/shake_bottle.json", accepted)
    table = out / "inputs/seeds/validated/shake_bottle.json"
    write_json(table.with_suffix(".validation.json"), {"output": str(table), "output_sha256": repro.sha256(table.read_bytes()),
               "identity": {"inputs": {str(old / "policy.py"): "source", str(out / "inputs/seeds/train.json"): "train"}},
               "accepted_seeds": [100, 101]})
    bank = out / "inputs/contexts/shake_bottle"
    # Bytes stand for an opaque exact NPY array; the utility must not parse or
    # resample frames, and must deduplicate identical arrays across references.
    pixels = b"\x93NUMPY\0" + bytes(range(256)) * 300
    demos = {}
    for arm in ("left", "right"):
        demo = bank / arm / "demo_000"
        demo.mkdir(parents=True)
        (demo / "frames.npy").write_bytes(pixels)
        write_json(demo / "metadata.json", {"policy_checkpoint": str(old / "checkpoints/Motus"),
                   "frames_sha256": repro.sha256(pixels), "demonstration_arm": arm, "split": "train"})
        demos[arm] = {"demo_path": f"{arm}/demo_000", "frames_sha256": repro.sha256(pixels),
                      "metadata_sha256": repro.sha256((demo / "metadata.json").read_bytes())}
    write_json(bank / "manifest.json", {"complete": True, "demos": demos})
    write_json(out / "tasks/01_shake_bottle/motus/eval/completed.json",
               {"passed": True, "method": "motus", "episodes": 150, "successes": 42, "success_rate": .28})
    config = out / "configurations/shake_bottle/icon.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model_path: " + str(old / "checkpoints/Motus") + "\n")
    # These large/unwanted artifacts must never be walked into the snapshot.
    for relative in ("tasks/01_shake_bottle/icon/train/process.log", "tasks/01_shake_bottle/icon/train/weights.bin",
                     "tasks/01_shake_bottle/icon/train/replay/chunks.npy"):
        p = out / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"excluded")
    write_json(old / "reproducibility/artifacts_manifest.json", {"models": [{"repo_id": "motus", "revision": "abc"}]})
    target = tmp_path / "snapshot"
    manifest = repro.snapshot(old, out, target)
    return old, out, target, manifest, pixels


def test_snapshot_deduplicates_and_records_pending_without_logs(archive):
    _, _, directory, manifest, pixels = archive
    assert len(list((directory / "blobs").iterdir())) == 1
    assert manifest["context_raw_bytes"] == 2 * len(pixels)
    assert manifest["context_gzip_bytes"] < len(pixels)
    assert manifest["selected_training_envs"] == 8
    assert manifest["availability"]["shake_bottle"]["completed_evaluations"][0]["successes"] == 42
    assert manifest["availability"]["open_microwave"]["pending"] == ["validated_held_out", "context_bank"]
    paths = [e["path"] for e in manifest["entries"]]
    assert any(p.endswith("completed.json") for p in paths)
    assert not any(p.endswith((".log", ".bin", "chunks.npy")) for p in paths)
    assert repro.load_snapshot(directory)[0] == manifest


def test_restore_rebases_paths_preserves_pixels_and_skips_old_state(archive, tmp_path):
    old, _, directory, _, pixels = archive
    fresh = tmp_path / "fresh"
    output = fresh / "outputs/new_reproduction"
    plan = repro.restore_small(directory, fresh, output)
    assert not fresh.exists()  # Plan is read-only.
    assert plan["conflicts"] == 0
    applied = repro.restore_small(directory, fresh, output, apply=True)
    assert applied["applied"]
    assert not (output / "source_pins.json").exists()
    assert not (output / "tasks").exists()
    assert not (output / "configurations").exists()
    bank = output / "inputs/contexts/shake_bottle"
    manifest = json.loads((bank / "manifest.json").read_text())
    for arm in ("left", "right"):
        demo = bank / arm / "demo_000"
        assert (demo / "frames.npy").read_bytes() == pixels
        metadata = (demo / "metadata.json").read_bytes()
        assert str(old).encode() not in metadata
        assert json.loads(metadata)["policy_checkpoint"] == str(fresh / "checkpoints/Motus")
        assert manifest["demos"][arm]["metadata_sha256"] == repro.sha256(metadata)
        assert manifest["demos"][arm]["frames_sha256"] == repro.sha256(pixels)
    receipt = json.loads((output / "inputs/seeds/validated/shake_bottle.validation.json").read_text())
    assert receipt["output"] == str(output / "inputs/seeds/validated/shake_bottle.json")
    assert str(fresh / "policy.py") in receipt["identity"]["inputs"]
    assert receipt["output_sha256"] == repro.sha256((output / "inputs/seeds/validated/shake_bottle.json").read_bytes())
    again = repro.restore_small(directory, fresh, output, apply=True)
    assert all(e["status"] == "identical" for e in again["entries"])


def test_conflict_preflight_writes_nothing(archive, tmp_path):
    _, _, directory, _, _ = archive
    root, output = tmp_path / "fresh", tmp_path / "fresh/outputs/new"
    collision = output / "inputs/seeds/train.json"
    write_json(collision, {"changed": True})
    with pytest.raises(RuntimeError, match="overwrite"):
        repro.restore_small(directory, root, output, apply=True)
    assert json.loads(collision.read_text()) == {"changed": True}
    assert not (output / "inputs/contexts").exists()


def test_restore_refuses_active_status_and_lock(archive, tmp_path):
    import fcntl
    _, _, directory, _, _ = archive
    root, output = tmp_path / "fresh", tmp_path / "fresh/outputs/new"
    write_json(output / "experiment_status.json", {"stage": "icon/train", "supervisor_pid": 999999999})
    with pytest.raises(RuntimeError, match="suite is active"):
        repro.restore_small(directory, root, output, apply=True)
    (output / "experiment_status.json").unlink()
    lock = root / "outputs/.motus_gpu_experiment.lock"
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Active suite lock"):
            repro.restore_small(directory, root, output, apply=True)
    assert not (output / "inputs").exists()


def test_corrupt_compressed_frames_fail_before_writes(archive, tmp_path):
    _, _, directory, _, _ = archive
    blob = next((directory / "blobs").iterdir())
    blob.write_bytes(blob.read_bytes()[:-3] + b"bad")
    root, output = tmp_path / "fresh", tmp_path / "fresh/outputs/new"
    with pytest.raises(ValueError, match="payload checksum"):
        repro.restore_small(directory, root, output, apply=True)
    assert not root.exists()


def test_path_traversal_and_symlink_escape_rejected(archive, tmp_path):
    _, _, directory, manifest, _ = archive
    manifest["entries"][0]["path"] = "../escape"
    (directory / "manifest.json").write_bytes(repro.json_bytes(manifest))
    with pytest.raises(ValueError, match="Unsafe relative"):
        repro.load_snapshot(directory)
    root = tmp_path / "root"
    root.mkdir()
    (root / "outside").symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        repro.safe_path(root, "outside/file")


def test_snapshot_destination_is_immutable(archive):
    old, out, directory, _, _ = archive
    with pytest.raises(FileExistsError):
        repro.snapshot(old, out, directory)
