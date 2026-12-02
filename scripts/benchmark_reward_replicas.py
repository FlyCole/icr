#!/usr/bin/env python3
"""Bounded real-checkpoint HTTP parity and throughput test of two reward replicas.

Owns one temporary loopback service on an ephemeral port. Does not contact or
modify production services, Ray, replay buffers or policy checkpoints. Run this
explicit diagnostic with available memory; it can share the GPUs when authorized.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time


# Locate the checkout when this diagnostic is run from a copied staging folder.
ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "src/icl_reward/http.py").is_file()
            and (parent / "scripts/verify_reward_replica_pbrs.py").is_file())


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("icon", "robometer"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--context-bank", type=Path, required=True,
                        help="Validated arm bank; also supplies real query RGB for Robometer")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--request-batch-sizes", type=int, nargs="+", choices=(2, 4, 8), default=[2],
                        help="Request caps for the same eight logical samples; default preserves batch2")
    parser.add_argument("--rlinf-python", type=Path, help="RLInf interpreter for CPU PBRS adapter verification")
    parser.add_argument("--memory-fraction", type=float, default=0.22)
    parser.add_argument("--minimum-free-gib", type=float, default=24)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 2 or not 0 < args.memory_fraction <= 0.25:
        parser.error("Use a fresh report, >=2 repeats and memory fraction in (0,.25]")
    if len(set(args.request_batch_sizes)) != len(args.request_batch_sizes):
        parser.error("Request batch sizes must be unique")
    return args


def request_group_sizes(samples, request_batch_size):
    """Mirror the client's exact-shape grouping without serializing payloads."""
    groups = {}
    for sample in samples:
        groups[sample.frames.shape] = groups.get(sample.frames.shape, 0) + 1
    return [min(request_batch_size, count - start) for count in groups.values()
            for start in range(0, count, request_batch_size)]


def compare_predictions(expected, actual, atol=1e-6):
    """Return numerical evidence; context/head/shape mismatches remain errors."""
    import numpy as np
    if len(expected) != len(actual):
        raise AssertionError("Prediction row count changed")
    difference, bitwise, numerical = 0.0, True, True
    for first, second in zip(expected, actual, strict=True):
        if (first.context_object_key, first.context_demo_sha256) != (second.context_object_key, second.context_demo_sha256):
            raise AssertionError("Selected context identity changed")
        for name in ("progress", "success"):
            left, right = getattr(first, name), getattr(second, name)
            if left is None or right is None:
                if left is not None or right is not None:
                    raise AssertionError("Output head changed")
                continue
            if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
                raise AssertionError("Output shape changed or contained nonfinite predictions")
            bitwise &= bool(np.array_equal(left, right))
            difference = max(difference, float(np.abs(left - right).max(initial=0)))
            numerical &= bool(np.allclose(left, right, rtol=0, atol=atol))
    return {"passed": numerical, "bitwise_equal": bitwise, "max_abs_difference": difference,
            "atol": atol, "rtol": 0}


def is_cuda_oom(error):
    """Classify actual CUDA allocation failures, including chained errors."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        message = str(error).lower()
        if "outofmemoryerror" in type(error).__name__.lower() or ("cuda" in message and "out of memory" in message):
            return True
        error = error.__cause__ or error.__context__
    return False


def gpu_snapshot():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=5,
    )
    return [dict(zip(("index", "used_mib", "total_mib", "util_percent"),
                     [int(value.strip()) for value in row]))
            for row in csv.reader(io.StringIO(result.stdout))]


def main():
    args = arguments()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/rlinf"),
                    str(ROOT / ("third_party/robometer_v2" if args.method == "icon" else "third_party/robometer"))]
    import numpy as np
    import torch
    import uvicorn
    from loguru import logger
    from icl_reward.http import ProgressSample, RobometerClient
    from robometer.configs.eval_configs import EvalServerConfig
    from robometer.evals import eval_server as module

    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 2:
        raise RuntimeError("This diagnostic requires exactly two visible GPUs")
    before = gpu_snapshot()
    if any((row["total_mib"] - row["used_mib"]) / 1024 < args.minimum_free_gib for row in before):
        raise RuntimeError("Insufficient initial free GPU memory for the bounded replicas")
    for device in range(2):
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device=device)

    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": args.method, "pid": os.getpid(), "source_root": str(ROOT),
        "checkpoint": str(args.checkpoint.resolve()), "context_bank": str(args.context_bank.resolve()),
        "gpu_memory_fraction_limit_per_device": args.memory_fraction,
        "request_batch_sizes": args.request_batch_sizes, "reference_request_batch_size": 2,
        "cross_batch_numeric_tolerance": {"atol": 1e-6, "rtol": 0},
        "cross_batch_limit": "Batch-dependent bf16 differences are measured, not silently accepted as exact parity.",
        "production_services_contacted": False, "policy_training_performed": False,
        "shared_gpu_test": True,
        "timing_limit": "Local HTTP latency for this diagnostic; other GPU consumers are captured in before/during device snapshots. Results are not a production training speedup guarantee.",
        "baseline_limit": "Both model copies remain resident; one-active-replica baseline restricts the GPU pool to GPU0.",
        "gpu_before": before, "gpu_samples": [], "cases": [], "pbrs_parity": {}, "passed": False,
    }
    report_lock = threading.RLock()

    def save():
        with report_lock:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temp = args.output.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temp.replace(args.output)

    save()
    stop_monitor = threading.Event()

    def monitor():
        while not stop_monitor.wait(2):
            try:
                rows = gpu_snapshot()
                with report_lock:
                    report["gpu_samples"].append({"time": time.monotonic(), "gpus": rows})
                    if any(row["used_mib"] / row["total_mib"] > 0.92 for row in rows):
                        report["error"] = "Diagnostic stopped because total device memory exceeded 92%"
                        save()
                        os._exit(86)  # Exit only this explicitly owned diagnostic process.
            except (OSError, subprocess.SubprocessError):
                pass

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    service = http_server = http_thread = None
    sock = None
    try:
        options = dict(model_path=str(args.checkpoint), num_gpus=2, max_workers=2)
        if args.method == "icon":
            options.update(context_match_mode="arm", context_demo_bank_path=str(args.context_bank),
                           context_demo_path=None, context_kv_cache=True,
                           context_kv_cache_max_entries=8, context_kv_cache_max_mib=1024)
        service = module.MultiGPUEvalServer(**options)
        report["service_identity"] = service.get_service_info() if hasattr(service, "get_service_info") else {}

        events, event_lock = [], threading.Lock()
        active = 0
        original_helper = module.process_batch_helper

        def observed_helper(*values, **kwargs):
            nonlocal active
            device = str(values[4])
            began = time.monotonic()
            with event_lock:
                active += 1
                event = {"gpu": device, "start": began, "active_at_start": active,
                         "job": values[6], "samples": len(values[5])}
                events.append(event)
            try:
                with torch.cuda.device(device):
                    return original_helper(*values, **kwargs)
            except BaseException as error:
                event["error"] = f"{type(error).__name__}: {error}"
                event["cuda_oom"] = is_cuda_oom(error)
                raise
            finally:
                with event_lock:
                    active -= 1
                    event["end"] = time.monotonic()

        module.process_batch_helper = observed_helper
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(64)
        config = EvalServerConfig(model_path=str(args.checkpoint), num_gpus=2, max_workers=2,
                                  server_url="127.0.0.1", server_port=port)
        app = module.create_app(config, multi_gpu_server=service)
        http_server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off"))
        http_thread = threading.Thread(target=http_server.run, kwargs={"sockets": [sock]}, daemon=True)
        http_thread.start()
        deadline = time.monotonic() + 20
        while not http_server.started:
            if not http_thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("Owned temporary HTTP service did not start")
            time.sleep(0.02)
        url = f"http://127.0.0.1:{port}"
        report["private_service_url"] = url
        report["production_ports_untouched"] = port not in (8000, 8002)
        if not report["production_ports_untouched"]:
            raise RuntimeError("Refusing a production service port")

        bank = json.loads(args.context_bank.read_text())
        keys = sorted(bank["demos"])
        demos, instructions, shas = {}, {}, {}
        for key in keys:
            entry = bank["demos"][key]
            demo_dir = Path(entry["demo_path"])
            if not demo_dir.is_absolute():
                demo_dir = args.context_bank.parent / demo_dir
            frames_path = demo_dir / "frames.npy" if demo_dir.is_dir() else demo_dir
            metadata = json.loads(frames_path.with_name("metadata.json").read_text())
            if hashlib.sha256(frames_path.read_bytes()).hexdigest() != metadata["frames_sha256"]:
                raise RuntimeError("Query/context demonstration digest mismatch")
            demos[key] = np.load(frames_path, mmap_mode="r", allow_pickle=False)
            instructions[key] = metadata["task_instruction"]
            shas[key] = metadata["frames_sha256"]

        # Model copies and their private caches stay owned by this service.
        replicas = [service.gpu_pool.get_nowait() for _ in range(2)]
        replicas.sort(key=lambda item: item["gpu_id"])

        def pool_size(count):
            if service._active_jobs:
                raise RuntimeError("Cannot change test routing with requests outstanding")
            while not service.gpu_pool.empty():
                service.gpu_pool.get_nowait()
            for item in replicas[:count]:
                service.gpu_pool.put_nowait(item)

        def make_samples(counts):
            result = []
            for row, count in enumerate(counts):
                key = keys[row % len(keys)]
                endpoint = max(0, (len(demos[key]) - 1) * (row + 2) // 10)
                frames = np.ascontiguousarray(demos[key][np.linspace(0, endpoint, count, dtype=int)])
                result.append(ProgressSample(frames, instructions[key], f"replica:{row}:{count}",
                                             key if args.method == "icon" else None))
            return result

        def check_context(samples, predictions):
            if args.method == "icon":
                for sample, prediction in zip(samples, predictions, strict=True):
                    if prediction.context_demo_sha256 != shas[sample.context_object_key]:
                        raise AssertionError("Wrong selected demonstration returned")

        def release_owned_unused_memory():
            if service._active_jobs:
                raise RuntimeError("Cannot clean owned allocations while a request is outstanding")
            for cache in getattr(service, "context_kv_caches", {}).values():
                cache.clear()
            gc.collect()
            for device in range(2):
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()

        for name, counts in (("reset_1_frame", [1] * 8), ("endpoint_8_frames", [8] * 8),
                             ("mixed_prefix_lengths", [1, 2, 8, 1, 2, 8, 8, 8])):
            samples = make_samples(counts)
            pool_size(2)
            warm_client = RobometerClient(url, max_request_batch_size=2, max_concurrent_requests=2)
            try:
                warm_client.predict(samples)
                reference = warm_client.predict(samples)
                check_context(samples, reference)
            finally:
                warm_client.close()
            for request_batch_size in args.request_batch_sizes:
                sizes = request_group_sizes(samples, request_batch_size)
                case = {"name": name, "request_batch_size": request_batch_size,
                        "query_frame_counts": counts, "logical_samples": 8,
                        "actual_request_group_sizes": sizes, "requests_per_prediction": len(sizes),
                        "modes": {}, "status": "running"}
                first_case_event = len(events)
                same_batch_baseline = None
                try:
                    pool_size(2)
                    warm_client = RobometerClient(url, max_request_batch_size=request_batch_size,
                                                  max_concurrent_requests=2)
                    try:
                        warm_client.predict(samples)
                        warm_output = warm_client.predict(samples)
                        check_context(samples, warm_output)
                        case["warm_cross_batch_comparison"] = compare_predictions(reference, warm_output)
                    finally:
                        warm_client.close()
                    for mode, replica_count, concurrency in (("one_replica", 1, 1), ("two_replicas", 2, 2)):
                        pool_size(replica_count)
                        client = RobometerClient(url, max_request_batch_size=request_batch_size,
                                                 max_concurrent_requests=concurrency)
                        times, comparisons, cross_batch = [], [], []
                        first_event = len(events)
                        try:
                            for _ in range(args.repeats):
                                began = time.perf_counter()
                                output = client.predict(samples)
                                times.append(time.perf_counter() - began)
                                check_context(samples, output)
                                if same_batch_baseline is None:
                                    same_batch_baseline = output
                                comparison = compare_predictions(same_batch_baseline, output)
                                if not comparison["passed"]:
                                    raise AssertionError("Same-request-batch one/two-replica numerical parity failed")
                                comparisons.append(comparison)
                                cross_batch.append(compare_predictions(reference, output))
                        finally:
                            client.close()
                        mode_events = events[first_event:]
                        expected_parallelism = min(replica_count, len(sizes))
                        observed_gpus = sorted({event["gpu"] for event in mode_events})
                        peak = max(event["active_at_start"] for event in mode_events)
                        if expected_parallelism == 2 and (observed_gpus != ["cuda:0", "cuda:1"] or peak != 2):
                            raise AssertionError("Eligible two-replica requests did not use both GPUs concurrently")
                        case["modes"][mode] = {"seconds": times, "median_seconds": statistics.median(times),
                            "min_seconds": min(times), "max_seconds": max(times),
                            "samples_per_second": 8 / statistics.median(times),
                            "observed_gpus": observed_gpus, "peak_concurrent_requests": peak,
                            "expected_max_concurrent_requests": expected_parallelism,
                            "parallelism_limit": "One compatible batch8 request cannot use two replicas concurrently"
                                if len(sizes) == 1 else "Requests are grouped by exact frame shape",
                            "comparisons": comparisons, "cross_batch_comparisons": cross_batch}
                    case["status"] = "completed"
                    case["measured_latency_speedup"] = (case["modes"]["one_replica"]["median_seconds"]
                        / case["modes"]["two_replicas"]["median_seconds"])
                except Exception as error:
                    failed_events = events[first_case_event:]
                    if not (is_cuda_oom(error) or any(event.get("cuda_oom") for event in failed_events)):
                        raise
                    case.update(status="skipped_cuda_oom", feasible=False,
                                error=f"{type(error).__name__}: {error}",
                                server_errors=[event["error"] for event in failed_events if event.get("cuda_oom")])
                report["cases"].append(case)
                save()
                print(json.dumps({"case": name, "request_batch_size": request_batch_size,
                    "status": case["status"], "speedup": case.get("measured_latency_speedup"),
                    "request_group_sizes": sizes}), flush=True)
                if case["status"] == "skipped_cuda_oom":
                    release_owned_unused_memory()

        # Keep model serving and RLInf in their original, separate Python
        # environments. The CPU-only worker uses the real adapter/critic helper;
        # the owned HTTP service and both GPU models remain in this process.
        interpreter = args.rlinf_python or (args.checkpoint.resolve().parents[1] / "rlinf/bin/python")
        if not interpreter.is_file():
            raise RuntimeError("Pass --rlinf-python pointing to the RLInf interpreter")
        traces = []
        with tempfile.TemporaryDirectory(prefix="pbrs-parity-", dir=args.output.parent) as trace_dir:
            for concurrency in (1, 2):
                pool_size(concurrency)
                trace_file = Path(trace_dir) / f"trace{concurrency}.pt"
                child_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
                child_env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT / "third_party/rlinf")))
                subprocess.run([str(interpreter), str(ROOT / "scripts/verify_reward_replica_pbrs.py"),
                    "--url", url, "--context-bank", str(args.context_bank), "--method", args.method,
                    "--concurrency", str(concurrency), "--output", str(trace_file)],
                    env=child_env, check=True, timeout=120)
                traces.append(torch.load(trace_file, map_location="cpu", weights_only=False))
        first_rewards, first_infos = traces[0]["rewards"], traces[0]["infos"]
        second_rewards, second_infos = traces[1]["rewards"], traces[1]["infos"]
        max_reward_difference = 0.0
        for first, second in zip(first_rewards, second_rewards, strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=1e-6)
            max_reward_difference = max(max_reward_difference, float((first - second).abs().max()))
        for first, second in zip(first_infos, second_infos, strict=True):
            if first.keys() != second.keys():
                raise AssertionError("PBRS video metadata fields changed")
            for key, value in first.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, second[key], rtol=0, atol=1e-6, equal_nan=True)
                elif isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
                    np.testing.assert_allclose(value, second[key], rtol=0, atol=1e-6, equal_nan=True)
                elif isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(value, second[key])
                elif value != second[key]:
                    raise AssertionError(f"PBRS metadata changed: {key}")
        discount = 0.999**20
        residuals = []
        for row, chunks in ((0, 2), (1, 2), (4, 3), (5, 3)):
            shaped = sum(discount**index * float(first_rewards[index][row].sum()) for index in range(chunks))
            sparse = discount**(chunks - 1)
            p0 = float(first_infos[0]["previous_progress"][row])
            residuals.append(abs(shaped - sparse + 0.3 * p0))
        if max(residuals) > 1e-6:
            raise AssertionError("Nonbootstrapped PBRS return failed to telescope")
        report["pbrs_parity"] = {
            "passed": True, "eight_episodes": True, "chunks": 3,
            "success_partial_chunk": True, "bootstrapped_timeout": True,
            "padding_skipped": True, "endpoint_reuse_and_context_metadata_equal": True,
            "reward_max_abs_difference": max_reward_difference,
            "rewards_bitwise_equal": all(torch.equal(a, b) for a, b in zip(first_rewards, second_rewards, strict=True)),
            "nonbootstrapped_return_max_residual": max(residuals),
        }
        pool_size(2)
        report["cache_after"] = service.get_service_info() if hasattr(service, "get_service_info") else {}
        report["cuda_memory"] = {str(device): {
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
        } for device in range(2)}
        report["helper_events"] = events
        report["benchmark_completed"] = True
        report["all_requested_cases_feasible"] = all(case["status"] == "completed" for case in report["cases"])
        comparisons = [comparison for case in report["cases"] for mode in case["modes"].values()
                       for comparison in mode["cross_batch_comparisons"]]
        report["all_numerically_equal_across_request_batch_sizes"] = bool(comparisons) and all(row["passed"] for row in comparisons)
        report["all_bitwise_equal_across_request_batch_sizes"] = bool(comparisons) and all(row["bitwise_equal"] for row in comparisons)
        report["cross_batch_max_abs_difference"] = max((row["max_abs_difference"] for row in comparisons), default=0.)
        report["passing_contract"] = "Completed benchmark and same-batch replica/PBRS checks; cross-batch numerics/feasibility reported separately"
        report["passed"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        if is_cuda_oom(error):
            report["status"] = "infeasible_cuda_oom"
            report["benchmark_completed"] = False
        else:
            raise
    finally:
        if http_server is not None:
            http_server.should_exit = True
        if http_thread is not None:
            http_thread.join(timeout=20)
        if service is not None:
            service.shutdown()
        if sock is not None:
            sock.close()
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["gpu_after"] = gpu_snapshot()
        save()
        stop_monitor.set()
        monitor_thread.join(timeout=6)
        del service
        gc.collect()
        for device in range(2):
            torch.cuda.empty_cache()
    print(json.dumps({"passed": report["passed"], "report": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
