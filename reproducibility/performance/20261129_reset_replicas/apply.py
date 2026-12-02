#!/usr/bin/env python3
"""Check/apply the cumulative performance patch after the queue releases its lock."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess


BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[2]


def digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Apply after validating; default only checks")
    args = parser.parse_args()
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    patch = BUNDLE / "changes.patch"
    if digest(patch) != manifest["patch_sha256"]:
        parser.exit(1, "Patch digest does not match manifest.\n")
    if (set(manifest["base_files"]) != set(manifest["candidate_files"])
        or len(manifest["base_files"]) != manifest["file_count"]):
        parser.exit(1, "Manifest file lists do not agree.\n")
    lock_path = ROOT / "outputs/.motus_gpu_experiment.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Skipped: the production queue holds the experiment lock. No source changed.\n")
        for name, expected in manifest["base_files"].items():
            relative = Path(name)
            path = ROOT / relative
            if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(ROOT.resolve()):
                parser.exit(1, f"Unsafe patch path: {name}\n")
            if digest(path) != expected:
                parser.exit(1, f"Source differs from the tested baseline: {name}. No source changed.\n")
        command = ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)]
        subprocess.run(command + ["--dry-run"], cwd=ROOT, check=True)
        if args.apply:
            subprocess.run(command, cwd=ROOT, check=True)
            for name, expected in manifest["candidate_files"].items():
                if digest(ROOT / name) != expected:
                    parser.exit(1, f"Post-apply digest mismatch: {name}\n")
            print("Applied. Refresh vendor_patches before the next backup commit.")
        else:
            print("Patch checks passed. Add --apply to install while the queue remains stopped.")


if __name__ == "__main__":
    main()
