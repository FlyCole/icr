"""Read a completed collection benchmark, optionally launch its 200-step queue.

Default behavior is read-only. --wait --launch watches the exact running
benchmark process, refuses failed/incomplete results, and starts a fresh
ICON/train/eval then Robometer/train/eval queue after resource cleanup.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "outputs/diagnostics/motus_collection_scaling_20261123/benchmark"
QUEUE = ROOT / "scripts/run_motus_collection_queue.py"
SPEC = importlib.util.spec_from_file_location("winner_collection_helpers", QUEUE)
production = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = production
SPEC.loader.exec_module(production)
base, noise = production.base, production.noise


def read_json(path):
    return json.loads(Path(path).read_text())


def validate_summary(summary):
    if summary.get("complete") is not True:
        raise RuntimeError("Collection benchmark is not complete")
    results = summary.get("results", [])
    expected = {f"env{envs}_batch2" for envs in (2, 4, 8)}
    if len(results) != 3 or {item.get("case") for item in results} != expected:
        raise RuntimeError("Winner requires exactly the three completed batch-2 baseline layouts")
    for item in results:
        envs = item.get("total_envs")
        timed = item.get("timed_collections", 0)
        warmup = item.get("warmup_collections", 0)
        seconds = item.get("mean_collection_seconds", float("nan"))
        if (envs not in (2, 4, 8) or item["case"] != f"env{envs}_batch2"
            or item.get("request_batch_size") != 2 or item.get("rollout_rounds") != 32 // envs
            or item.get("controller_updates") != 0 or warmup < 1 or timed < 1
            or item.get("timed_attempts") != 32 * timed
            or item.get("episode_attempts") != [32.] * (warmup + timed)
            or not math.isfinite(seconds) or seconds <= 0
            or item.get("timed_real_actions", 0) <= 0 or item.get("timed_valid_chunks", 0) <= 0
            or item.get("requested_scenes_match_reference") is not True
            or any(item.get(key, {}).get("passed") is not True
                   for key in ("rendering", "reward_trace", "context_routing"))):
            raise RuntimeError("Benchmark result does not prove frozen matched 32-attempt collection: " + str(item.get("case")))
        times = item.get("timing_series_seconds", {}).get("time/generate_rollouts", [])
        if len(times) != timed or abs(sum(times) / timed - seconds) > 1e-6:
            raise RuntimeError("Benchmark collection timing summary is inconsistent")
    ranked = sorted(results, key=lambda item: item["mean_collection_seconds"])
    if summary.get("best") != ranked[0] or summary.get("ranking") != [item["case"] for item in ranked]:
        raise RuntimeError("Recorded winner is not the minimum measured end-to-end collection time")
    return ranked[0]


def process_matches(expected, current):
    """A reused numeric PID is an error, never evidence of benchmark completion."""
    if current is not None and expected.get("start") != current.get("start"):
        raise RuntimeError("Benchmark supervisor PID was reused; refusing automatic launch")
    return current is not None and current.get("state") != "Z"


def benchmark_identity(root):
    state = read_json(root / "experiment_status.json")
    pid = state.get("supervisor_pid")
    recorded = int((root / "benchmark_run/experiment.pid").read_text())
    if type(pid) is not int or pid != recorded:
        raise RuntimeError("Benchmark status and recorded supervisor PID differ")
    info = noise.process_info(pid)
    if info is not None and info["state"] != "Z":
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if not any(Path(part.decode(errors="replace")).name == "benchmark_motus_collection.py"
                   for part in argv if part):
            raise RuntimeError("Recorded live benchmark PID does not run the benchmark entrypoint")
    elif state.get("stage") != "complete":
        raise RuntimeError("Benchmark supervisor exited without complete status")
    return state, info or {"pid": pid, "start": None, "state": "exited"}


def resources_released():
    for port in (8002, 8000):
        base.require_port_free(port)
    with (ROOT / "outputs/.motus_gpu_experiment.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle, fcntl.LOCK_UN)


def await_benchmark(args, identity):
    deadline = time.monotonic() + args.wait_timeout_seconds
    while True:
        state = read_json(args.benchmark_root / "experiment_status.json")
        if state.get("supervisor_pid") != identity["pid"]:
            raise RuntimeError("Benchmark supervisor identity changed while waiting")
        if state.get("stage") in ("failed", "stopped") or state.get("cleanup_errors"):
            raise RuntimeError("Benchmark did not finish cleanly: " + json.dumps(state))
        current = noise.process_info(identity["pid"])
        if identity["start"] is None:
            if current is not None and current.get("state") != "Z":
                raise RuntimeError("An already-exited benchmark PID is now live again")
            live = False
        else:
            live = process_matches(identity, current)
        if not live:
            if state.get("stage") != "complete":
                raise RuntimeError("Benchmark supervisor exited without complete status")
            if state.get("child_pid") or state.get("owned_icon_pid"):
                raise RuntimeError("Completed benchmark still claims owned GPU workers/services")
            summary = read_json(args.benchmark_root / "summary.json")
            winner = validate_summary(summary)
            try:
                resources_released()
            except (OSError, RuntimeError):
                if not args.wait or time.monotonic() >= deadline:
                    raise
            else:
                return state, summary, winner
        elif not args.wait:
            return state, None, None
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for the owned benchmark and resource cleanup")
        print(f"[{noise.utc_now()}] waiting: {state.get('stage')} step={state.get('global_step')}", flush=True)
        time.sleep(5)


def validate_inputs(args, summary):
    manifest_path = args.benchmark_root / "benchmark_run/experiment_manifest.json"
    manifest = read_json(manifest_path)
    if (manifest.get("benchmark_only") is not True or manifest.get("controller_frozen") is not True
        or manifest.get("readiness") != 10**9 or manifest.get("episode_attempts_per_collection") != 32):
        raise RuntimeError("Benchmark manifest does not prove frozen 32-attempt collection")
    base.verify_pins(manifest["source_model_context_pins"])
    pins = {str(manifest_path): base.file_identity(manifest_path),
            str(args.benchmark_root / "summary.json"): base.file_identity(args.benchmark_root / "summary.json")}
    for result in summary["results"]:
        path = args.benchmark_root / "cases" / result["case"] / "result.json"
        saved = read_json(path)
        for field in ("case", "mean_collection_seconds", "total_envs", "rollout_rounds",
                      "request_batch_size", "controller_updates", "timed_real_actions"):
            if saved.get(field) != result.get(field):
                raise RuntimeError("Summary differs from validated case result: " + str(path))
        pins[str(path)] = base.file_identity(path)
    return pins


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK)
    parser.add_argument("--output-root", type=Path, help="Fresh production output directory, required with --launch")
    parser.add_argument("--receipt-root", type=Path, help="Fresh watcher/selection receipt directory")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--launch", action="store_true", help="After proof/cleanup, start the 200-collection queue")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--wait-timeout-seconds", type=float, default=10800)
    args = parser.parse_args(argv)
    args.benchmark_root = args.benchmark_root.absolute()
    if args.launch and args.check_only:
        parser.error("--launch and --check-only are mutually exclusive")
    if args.launch and args.output_root is None:
        parser.error("--launch requires an explicit fresh --output-root")
    if not math.isfinite(args.wait_timeout_seconds) or args.wait_timeout_seconds <= 0:
        parser.error("wait-timeout-seconds must be finite and positive")
    state, identity = benchmark_identity(args.benchmark_root)
    launch_pins = {str(path): base.file_identity(path) for path in (Path(__file__), QUEUE)}
    receipt_root = None
    if args.launch:
        args.output_root = args.output_root.absolute()
        if not args.output_root.is_dir():
            raise RuntimeError("Prepare the fresh production output directory before starting the watcher")
        receipt_root = (args.receipt_root or args.benchmark_root.parent / "winner_launch").absolute()
        receipt_root.mkdir(parents=True, exist_ok=False)
        base.write_json(receipt_root / "watcher.json", {"pid": os.getpid(),
            "identity": noise.process_info(os.getpid()), "benchmark_identity": identity,
            "production_output": str(args.output_root), "launch_source_pins": launch_pins,
            "argv": sys.argv, "created_at_utc": noise.utc_now()})
    try:
        state, summary, winner = await_benchmark(args, identity)
        if winner is None:
            print(json.dumps({"ready": False, "benchmark_stage": state.get("stage"),
                              "benchmark_identity": identity}, indent=2))
            return 0
        input_pins = validate_inputs(args, summary)
        selection = {"ready": True, "selected_case": winner["case"],
            "train_envs": winner["total_envs"], "rollout_rounds": winner["rollout_rounds"],
            "iterations": 200, "episode_attempts_per_collection": 32,
            "ordered_methods": ["icon", "robometer"], "request_batch_size": 2,
            "mean_collection_seconds": winner["mean_collection_seconds"],
            "benchmark_identity": identity, "benchmark_input_pins": input_pins,
            "matching_limit": summary.get("matching_limit"), "selected_at_utc": noise.utc_now()}
        if not args.launch:
            print(json.dumps(selection, indent=2))
            return 0
        base.verify_pins(launch_pins)
        resources_released()
        command = [str(ROOT / "rlinf/bin/python"), "-u", str(QUEUE),
                   "--train-envs", str(winner["total_envs"]), "--iterations", "200",
                   "--output-root", str(args.output_root)]
        preflight_log = receipt_root / "production_preflight.log"
        with preflight_log.open("x") as handle:
            subprocess.run([*command, "--check-only"], cwd=ROOT, stdin=subprocess.DEVNULL,
                           stdout=handle, stderr=subprocess.STDOUT, timeout=300, check=True)
        base.verify_pins(launch_pins)
        base.verify_pins(input_pins)
        base.write_json(receipt_root / "selection.json", selection)
        with (args.output_root / "supervisor.log").open("x") as handle:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        queue_receipt = {"pid": child.pid, "identity": noise.process_info(child.pid),
            "argv": command, "production_output": str(args.output_root),
            "selected_case": winner["case"], "launched_at_utc": noise.utc_now()}
        base.write_json(receipt_root / "queue_launch.json", queue_receipt)
        print(json.dumps(queue_receipt, indent=2), flush=True)
        # Wait only for ownership/status acknowledgement; leave the queue running.
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError(f"Production queue exited at startup ({child.returncode}); see supervisor.log")
            status = args.output_root / "experiment_status.json"
            if status.exists() and read_json(status).get("supervisor_pid") == child.pid:
                queue_receipt["status_acknowledged"] = True
                base.write_json(receipt_root / "queue_launch.json", queue_receipt)
                return 0
            time.sleep(2)
        raise TimeoutError("Launched queue did not acknowledge ownership in 300 seconds; inspect its PID/log")
    except Exception as error:
        if receipt_root is not None:
            base.write_json(receipt_root / "failed.json", {"error": str(error), "time_utc": noise.utc_now()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
