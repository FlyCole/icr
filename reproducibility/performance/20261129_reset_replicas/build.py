#!/usr/bin/env python3
"""Build and disposable-test the cumulative patch; never apply to the live checkout."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import difflib
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[2]
FILES = (
    "scripts/benchmark_reset_overlap.py",
    "scripts/benchmark_reward_replicas.py",
    "scripts/run_motus_task_suite.py",
    "scripts/verify_reward_replica_pbrs.py",
    "src/icl_reward/http.py",
    "src/icl_reward/rlinf_reward.py",
    "tests/test_context_preprocessing_cache.py",
    "tests/test_motus_performance_options.py",
    "tests/test_reset_overlap.py",
    "tests/test_reset_overlap_benchmark.py",
    "tests/test_reward_history_sampling.py",
    "tests/test_reward_replica_client.py",
    "third_party/robometer_v2/robometer/data/collators/context_preprocessing_cache.py",
    "third_party/robometer_v2/robometer/data/collators/rbm_heads.py",
)


def sha(data):
    return hashlib.sha256(data).hexdigest() if data is not None else None


def read(path):
    return path.read_bytes() if path.exists() else None


def build(baseline, candidate):
    previous = BUNDLE.parent / "20261129_context_cache/manifest.json"
    previous_manifest = json.loads(previous.read_text())
    if not set(previous_manifest["base_files"]) <= set(FILES):
        raise RuntimeError("Cumulative bundle omits a previous history/preprocessing file")
    excluded = {"third_party/robotwin/task_config/_eval_step_limit.yml"}
    unexpected = []
    for path in candidate.rglob("*"):
        if (not path.is_file() or path.suffix not in {".py", ".yaml", ".yml", ".json"}
            or "__pycache__" in path.parts or ".pytest_cache" in path.parts):
            continue
        name = path.relative_to(candidate).as_posix()
        if name not in FILES and name not in excluded and read(baseline / name) != path.read_bytes():
            unexpected.append(name)
    if unexpected:
        raise RuntimeError("Unlisted candidate changes; review bundle closure: " + ", ".join(sorted(unexpected)))
    original = {name: read(baseline / name) for name in FILES}
    changed = {name: (candidate / name).read_bytes() for name in FILES}
    for name, expected in previous_manifest["base_files"].items():
        if sha(original[name]) != expected:
            raise RuntimeError(f"Previous baseline identity differs: {name}")
    pieces = []
    for name in FILES:
        before, after = original[name], changed[name]
        if before == after:
            raise RuntimeError(f"Expected a changed cumulative file: {name}")
        if not after.endswith(b"\n") or (before is not None and not before.endswith(b"\n")):
            raise RuntimeError(f"Builder requires newline-terminated UTF-8 text: {name}")
        pieces.extend(difflib.unified_diff(
            [] if before is None else before.decode().splitlines(keepends=True),
            after.decode().splitlines(keepends=True),
            fromfile="/dev/null" if before is None else f"a/{name}", tofile=f"b/{name}",
        ))
    patch = "".join(pieces).encode()
    # Detect source edits during snapshotting, including the separately owned benchmark.
    for name in FILES:
        if read(baseline / name) != original[name] or read(candidate / name) != changed[name]:
            raise RuntimeError(f"Source changed while building; wait for source freeze: {name}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()
    manifest = {
        "schema_version": 2, "base_commit": commit,
        "deployment": "pending; active pinned production sources are unchanged",
        "cumulative": True,
        "supersedes_bundle": "reproducibility/performance/20261129_context_cache",
        "previous_manifest_sha256": sha(previous.read_bytes()),
        "application_order": "Apply this bundle directly to its original baseline; do not first apply the older bundle.",
        "file_count": len(FILES), "existing_files_modified": sum(value is not None for value in original.values()),
        "new_files": sum(value is None for value in original.values()),
        "excluded_test_fixture": "third_party/robotwin/task_config/_eval_step_limit.yml already exists in a complete checkout",
        "base_files": {name: sha(value) for name, value in original.items()},
        "candidate_files": {name: sha(value) for name, value in changed.items()},
        "patch_sha256": sha(patch),
    }
    (BUNDLE / "changes.patch").write_bytes(patch)
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_disposable(baseline, manifest):
    records = []
    with tempfile.TemporaryDirectory(prefix="cumulative_patch_") as temporary:
        temporary = Path(temporary)

        def fixture(name):
            target = temporary / name
            bundle = target / "reproducibility/performance/20261129_reset_replicas"
            bundle.mkdir(parents=True)
            for filename in ("apply.py", "manifest.json", "changes.patch"):
                shutil.copy2(BUNDLE / filename, bundle / filename)
            for relative, expected in manifest["base_files"].items():
                if expected is not None:
                    destination = target / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(baseline / relative, destination)
            return target, bundle

        def hashes(target):
            return {name: sha(read(target / name)) for name in FILES}

        def run(name, target, bundle, *, apply=False, expected_code=0):
            command = [sys.executable, str(bundle / "apply.py"), *( ["--apply"] if apply else [])]
            result = subprocess.run(command, cwd=target, text=True, capture_output=True, timeout=30)
            record = {"case": name, "returncode": result.returncode, "expected_returncode": expected_code,
                      "stdout": result.stdout, "stderr": result.stderr}
            records.append(record)
            if result.returncode != expected_code:
                raise RuntimeError(json.dumps(record, indent=2))
            return result

        target, bundle = fixture("dry_run")
        before = hashes(target)
        run("dry_run_preserves_sources", target, bundle)
        assert hashes(target) == before

        target, bundle = fixture("held_lock")
        lock_path = target / "outputs/.motus_gpu_experiment.lock"
        lock_path.parent.mkdir()
        with lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run("active_queue_lock_refused", target, bundle, apply=True, expected_code=2)
        assert hashes(target) == manifest["base_files"]

        first = next(name for name in FILES if manifest["base_files"][name] is not None)
        target, bundle = fixture("changed_source")
        path = target / first
        path.write_bytes(path.read_bytes() + b"# disposable source mutation\n")
        before = hashes(target)
        run("changed_baseline_refused", target, bundle, apply=True, expected_code=1)
        assert hashes(target) == before

        target, bundle = fixture("changed_patch")
        path = bundle / "changes.patch"
        path.write_bytes(path.read_bytes() + b"# disposable patch mutation\n")
        run("changed_patch_digest_refused", target, bundle, apply=True, expected_code=1)
        assert hashes(target) == manifest["base_files"]

        target, bundle = fixture("symlink_escape")
        path = target / first
        outside = temporary / "outside.py"
        shutil.copy2(path, outside)
        path.unlink()
        path.symlink_to(outside)
        before = hashes(target)
        run("symlink_escape_refused", target, bundle, apply=True, expected_code=1)
        assert hashes(target) == before

        target, bundle = fixture("apply")
        run("apply_and_candidate_hashes_match", target, bundle, apply=True)
        assert hashes(target) == manifest["candidate_files"]
        run("reapply_refused", target, bundle, apply=True, expected_code=1)
        assert hashes(target) == manifest["candidate_files"]

    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
              "scope": "Disposable fixtures only; live checkout and its lock were not used",
              "file_count": len(FILES), "patch_sha256": manifest["patch_sha256"],
              "cases": records}
    (BUNDLE / "patch_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--validate", action="store_true", help="Also exercise application and refusal guards in temporary fixtures")
    args = parser.parse_args()
    manifest = build(args.baseline, args.candidate)
    validation = validate_disposable(args.baseline, manifest) if args.validate else None
    print(json.dumps({"bundle": str(BUNDLE), "file_count": manifest["file_count"],
                      "patch_sha256": manifest["patch_sha256"],
                      "disposable_validation_passed": validation is not None and validation["passed"]}, indent=2))


if __name__ == "__main__":
    main()
