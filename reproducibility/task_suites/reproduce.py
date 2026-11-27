#!/usr/bin/env python3
"""Archive a task suite's small inputs; verify or restore them without launching jobs.

Only snapshot writes below its new destination. restore-small needs --apply and
never copies historical status, source pins, configurations, or completed stages
into the new execution directory. All operations use the Python standard library.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

CANONICAL_ROOT = "/home/yifei/icr"
DEFAULT_OUTPUT = "outputs/experiments/motus_50tasks/batch01_20261125"
DEFAULT_SNAPSHOT = Path(__file__).parent / "batch01_20261125"
MAX_SMALL_BYTES = 160 * 1024 * 1024


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def safe_path(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or not name.parts or any(p in {"..", "."} for p in name.parts):
        raise ValueError(f"Unsafe relative path: {relative}")
    root = Path(root).absolute()
    path = root.joinpath(*name.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes destination: {relative}")
    return path


def stable_read(path):
    """Do not capture a torn live JSON file or changing reference array."""
    path = Path(path)
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        data = handle.read()
        after = os.fstat(handle.fileno())
    current = path.stat()
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if identity(before) != identity(after) or identity(before) != identity(current):
        raise RuntimeError(f"Source changed while reading; retry snapshot: {path}")
    return data


def git_identity(root):
    def run(*args):
        try:
            result = subprocess.run(["git", "-C", str(root), *args], check=True,
                                    capture_output=True, text=True)
            return result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"head": run("rev-parse", "HEAD"), "submodules": run("submodule", "status"),
            "tracked_changes": run("status", "--porcelain", "--untracked-files=no")}


def source_files(root, output):
    """Explicit allowlist: no logs, weights, environments, videos, or replay."""
    files = {}
    def add(path, scope="suite", runtime=False):
        path = Path(path)
        if path.is_file():
            base = output if scope == "suite" else root
            relative = path.relative_to(base).as_posix()
            files[(scope, relative)] = (path, runtime)
    for name in ("prepared_manifest.json", "source_pins.json", "results.json", "results.csv",
                 "launch_preflight.json", "experiment_status.json", "detached_launch.json",
                 "upstream_vector_env.py", "README.md"):
        add(output / name)
    for p in (output / "configurations").rglob("*.yaml"):
        add(p)
    for p in (output / "inputs/seeds").rglob("*.json"):
        add(p, runtime=True)
    # These contain accepted/rejected native expert receipts, not verbose logs.
    for p in (output / "inputs/seed_validation").rglob("*"):
        if p.is_file() and p.suffix in {".json", ".jsonl"}:
            add(p)  # The accepted final split/validation is the restorable input.
    prepared = json.loads(stable_read(output / "prepared_manifest.json"))
    for task in prepared["tasks"]:
        if task == "move_can_pot":
            bank = root / "data/context_demos/motus/move_can_pot/arm_bank"
            scope = "repo"
        else:
            bank, scope = output / "inputs/contexts" / task, "suite"
        for p in bank.rglob("*"):
            if p.name in {"frames.npy", "metadata.json", "manifest.json"}:
                add(p, scope, runtime=True)
            elif p.name in {"collection_status.json", "attempts.jsonl"}:
                add(p, scope)
    # Completed proofs are immutable, small and independently useful. Native
    # renderer/service identities substantiate those proofs without their logs.
    for directory in (output / "benchmark", output / "tasks"):
        for p in directory.rglob("*"):
            if not p.is_file():
                continue
            if p.name in {"selection.json", "partial.json", "completed.json", "identity.json",
                          "robometer_fingerprint.json", "replay_cache_cleanup.json"}:
                add(p)
            elif any(x in p.parts for x in ("render_receipts", "collection_receipts")) and p.suffix in {".json", ".jsonl"}:
                add(p)
    add(root / "reproducibility/artifacts_manifest.json", "repo")
    return prepared, files


def snapshot(root, output, destination):
    root, output, destination = map(lambda p: Path(p).absolute(), (root, output, destination))
    if destination.exists():
        raise FileExistsError("Use a new immutable snapshot directory: " + str(destination))
    prepared, sources = source_files(root, output)
    # Bound material kept in Git before copying any arrays. Large models are
    # references in the existing artifact manifest, never snapshot payloads.
    context_bytes = sum(p.stat().st_size for p, _ in sources.values() if p.suffix == ".npy")
    if context_bytes > MAX_SMALL_BYTES:
        raise RuntimeError(f"Context arrays total {context_bytes} bytes; use a separately verified external bundle")
    destination.mkdir(parents=True)
    entries = []
    for (scope, relative), (path, runtime) in sorted(sources.items()):
        data = stable_read(path)
        digest = sha256(data)
        if path.suffix == ".npy":
            payload = "blobs/" + digest + ".npy.gz"
            encoded, encoding = gzip.compress(data, compresslevel=6, mtime=0), "gzip"
        else:
            payload = f"files/{scope}/{relative}"
            encoded, encoding = data, "identity"
        target = safe_path(destination, payload)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != encoded:
            raise RuntimeError("Deduplicated payload collision")
        if not target.exists():
            target.write_bytes(encoded)
        entries.append({"scope": scope, "path": relative, "source": str(path),
                        "runtime_input": runtime, "sha256": digest, "size": len(data),
                        "payload": payload, "encoding": encoding,
                        "payload_sha256": sha256(encoded), "payload_size": len(encoded)})
    availability = {}
    for task in prepared["tasks"]:
        bank = root / "data/context_demos/motus/move_can_pot/arm_bank/manifest.json" if task == "move_can_pot" else output / "inputs/contexts" / task / "manifest.json"
        table = output / "inputs/seeds/validated" / f"{task}.json"
        receipt = table.with_suffix(".validation.json")
        context = json.loads(stable_read(bank)) if bank.exists() else None
        evaluations = []
        for p in (output / "tasks").glob(f"*_{task}/*/eval/completed.json"):
            d = json.loads(stable_read(p))
            if d.get("passed"):
                evaluations.append({k: d.get(k) for k in ("method", "episodes", "successes", "success_rate")})
        availability[task] = {"validated_held_out": table.exists() and receipt.exists(),
                              "context_complete": bool(context and context.get("complete")),
                              "context_arms": sorted(context.get("demos", {})) if context else [],
                              "completed_evaluations": evaluations,
                              "pending": [name for name, ready in (("validated_held_out", table.exists() and receipt.exists()),
                                          ("context_bank", bool(context and context.get("complete")))) if not ready]}
    selection = output / "benchmark/selection.json"
    winner = json.loads(stable_read(selection)) if selection.exists() else {}
    # Preserve both logical symlink path and physical source path for rebasing.
    manifest = {"schema_version": 1, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                "canonical_repo_root": str(root), "source_output_root": str(output),
                "physical_output_root": str(output.resolve()),
                "default_output_relative": output.relative_to(root).as_posix(),
                "git": git_identity(root), "tasks": prepared["tasks"],
                "selected_training_envs": winner.get("selected_envs"),
                "selected_rollout_rounds": winner.get("selected_rollout_rounds"),
                "resolved_configuration_count": sum(e["path"].startswith("configurations/") for e in entries),
                "context_raw_bytes": context_bytes,
                "context_gzip_bytes": sum({e["payload"]: e["payload_size"] for e in entries if e["encoding"] == "gzip"}.values()),
                "availability": availability, "entries": entries,
                "external_artifacts": "files/repo/reproducibility/artifacts_manifest.json",
                "scope": "Small inputs and historical evidence only. No weights, simulator assets, logs, environments, replay, or trained controllers. Future contexts/validated splits marked pending are not yet frozen.",
                "restore_contract": "Restore seeds and exact context frames only; rebase textual runtime paths and metadata hash references. Prepare a fresh run separately with --train-envs 8; never restore historical completed stages/status/source pins into it."}
    (destination / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def load_snapshot(directory):
    directory = Path(directory).absolute()
    manifest = json.loads(stable_read(directory / "manifest.json"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported task-suite snapshot schema")
    payloads = {}
    seen = set()
    for entry in manifest["entries"]:
        key = entry["scope"], entry["path"]
        if entry["scope"] not in {"suite", "repo"} or key in seen:
            raise ValueError("Duplicate or invalid scoped destination")
        seen.add(key)
        safe_path(directory, entry["path"])
        raw = stable_read(safe_path(directory, entry["payload"]))
        if len(raw) != entry["payload_size"] or sha256(raw) != entry["payload_sha256"]:
            raise ValueError("Snapshot payload checksum differs: " + entry["payload"])
        if entry["encoding"] == "gzip":
            if entry["size"] > MAX_SMALL_BYTES:
                raise ValueError("Snapshot array exceeds small restore limit")
            # A bounded read also rejects decompression bombs and trailing data.
            import io
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as handle:
                data = handle.read(entry["size"] + 1)
        elif entry["encoding"] == "identity":
            data = raw
        else:
            raise ValueError("Unknown payload encoding")
        if len(data) != entry["size"] or sha256(data) != entry["sha256"]:
            raise ValueError("Uncompressed snapshot checksum differs: " + entry["path"])
        payloads[key] = data
    return manifest, payloads


def rebase(data, manifest, root, output):
    if b"\0" in data:
        return data
    text = data.decode("utf-8")
    replacements = {
        manifest["source_output_root"]: str(output),
        manifest["physical_output_root"]: str(output),
        manifest["canonical_repo_root"]: str(root),
        "/media/yifei/workspace_nvme/icr_motus/checkpoints": str(root / "checkpoints"),
    }
    for old, new in sorted(replacements.items(), key=lambda p: len(p[0]), reverse=True):
        text = text.replace(old, new)
    return text.encode()


def runtime_payloads(manifest, payloads, root, output):
    result = {}
    for entry in manifest["entries"]:
        if not entry["runtime_input"]:
            continue
        base = root if entry["scope"] == "repo" else output
        path = safe_path(base, entry["path"])
        raw = payloads[(entry["scope"], entry["path"])]
        result[path] = raw if entry["path"].endswith(".npy") else rebase(raw, manifest, root, output)
    # Canonical metadata path relocation changes its byte hash. Update the bank
    # integrity reference, preserving the original bytes/hashes in this archive.
    for path, raw in list(result.items()):
        if path.name != "manifest.json":
            continue
        bank = json.loads(raw)
        changed = False
        for demo in bank.get("demos", {}).values():
            metadata = safe_path(path.parent, demo["demo_path"]) / "metadata.json"
            if "metadata_sha256" in demo and metadata in result:
                new_hash = sha256(result[metadata])
                if demo["metadata_sha256"] != new_hash:
                    demo["metadata_sha256"], changed = new_hash, True
        if changed:
            result[path] = json_bytes(bank)
    return result


def refuse_active(root, output):
    """Check status and kernel lock without changing/removing either file."""
    import fcntl
    for path in {output / "experiment_status.json", root / "outputs/experiments/motus_50tasks/batch01_20261125/experiment_status.json"}:
        if not path.exists():
            continue
        state = json.loads(stable_read(path))
        stage = str(state.get("stage", ""))
        terminal = stage in {"complete", "failed", "interrupted"} or stage.endswith(("_failed", "_interrupted"))
        alive = False
        for key in ("supervisor_pid", "child_pid", "owned_reward_pid"):
            pid = state.get(key)
            if isinstance(pid, int) and pid > 0:
                process = Path(f"/proc/{pid}/cmdline")
                try:
                    alive |= str(root).encode() in process.read_bytes()
                except OSError:
                    pass
        if not terminal and (alive or time.time() - path.stat().st_mtime < 300):
            raise RuntimeError("Refusing restore while suite is active: " + str(path))
    for path in (root / "outputs/.motus_gpu_experiment.lock", output / ".queue.lock", output / ".suite.lock"):
        if path.exists():
            with path.open("rb") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("Active suite lock: " + str(path)) from exc
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)


def restore_plan(snapshot_dir, root, output):
    root, output = Path(root).absolute(), Path(output).absolute()
    manifest, payloads = load_snapshot(snapshot_dir)
    data = runtime_payloads(manifest, payloads, root, output)
    entries = []
    originals = {}
    for entry in manifest["entries"]:
        if entry["runtime_input"]:
            base = root if entry["scope"] == "repo" else output
            originals[safe_path(base, entry["path"])] = entry["sha256"]
    for path, raw in sorted(data.items()):
        existing = path.exists()
        status = "create" if not existing else "identical" if path.is_file() and stable_read(path) == raw else "conflict"
        entries.append({"destination": str(path), "status": status,
                        "original_sha256": originals[path],
                        "restored_sha256": sha256(raw), "path_rebased": originals[path] != sha256(raw),
                        "size": len(raw)})
    return {"snapshot": str(Path(snapshot_dir).absolute()), "root": str(root), "output_root": str(output),
            "selected_training_envs": manifest["selected_training_envs"],
            "pending": {task: state["pending"] for task, state in manifest["availability"].items() if state["pending"]},
            "entries": entries, "conflicts": sum(e["status"] == "conflict" for e in entries)}, data


def restore_small(snapshot_dir, root, output, *, apply=False):
    plan, payloads = restore_plan(snapshot_dir, root, output)
    if not apply:
        return plan
    refuse_active(Path(root).absolute(), Path(output).absolute())
    if plan["conflicts"]:
        raise RuntimeError("Refusing to overwrite different existing inputs; inspect the restore plan")
    for entry in plan["entries"]:
        path = Path(entry["destination"])
        if entry["status"] == "identical":
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive create is intentional: another writer cannot be overwritten
        # after the plan/preflight. Symlink escaping was checked by safe_path.
        safe_path(path.parent, path.name)
        with path.open("xb") as handle:
            handle.write(payloads[path])
    plan["applied"] = True
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "verify", "plan", "restore-small"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.absolute()
    output = (args.output_root or root / DEFAULT_OUTPUT).absolute()
    if args.command == "snapshot":
        result = snapshot(root, output, args.snapshot)
        result = {k: result[k] for k in ("captured_at_utc", "resolved_configuration_count", "context_raw_bytes", "context_gzip_bytes", "availability")}
    elif args.command == "verify":
        manifest, payloads = load_snapshot(args.snapshot)
        result = {"verified": True, "files": len(payloads), "selected_training_envs": manifest["selected_training_envs"], "availability": manifest["availability"]}
    else:
        if args.apply and args.command != "restore-small":
            parser.error("--apply is only valid with restore-small")
        result = restore_small(args.snapshot, root, output, apply=args.apply)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
