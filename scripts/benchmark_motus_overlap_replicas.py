#!/usr/bin/env python3
"""Four fresh real-Motus/SAC integration cases; never resumes a production queue.

Each method compares two collections of eight attempts at the native 600-action
limit. Readiness one is diagnostic only. Full disposable checkpoints and replay
are removed by the existing Suite proof/cleanup path.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("motus_overlap_real_suite", ROOT / "scripts/run_motus_task_suite.py")
suite = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = suite
SPEC.loader.exec_module(suite)
TASK = "handover_mic"
CASES = (("icon", "baseline", False, 1), ("icon", "combined", True, 2),
         ("robometer", "baseline", False, 1), ("robometer", "combined", True, 2))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def progress(out, stage, **details):
    record = {"stage": stage, "updated_at_utc": suite.noise.utc_now(), "supervisor_pid": os.getpid(), **details}
    suite.base.write_json(out / "experiment_status.json", record)
    with (out / "progress.log").open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
    path = details.get("log_path")
    if path and Path(path).is_file():
        temporary = out / f".current-{os.getpid()}"
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(path)
        temporary.replace(out / "current.log")


def prepare(out, source):
    import yaml

    out.mkdir(parents=True, exist_ok=True)
    if out.resolve().stat().st_dev == ROOT.stat().st_dev:
        raise RuntimeError("Integration output/replay must use the separate NVMe filesystem")
    manifest_path = out / "integration_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_suite"] != str(source) or manifest["cases"] != [list(row) for row in CASES]:
            raise RuntimeError("Prepared integration identity differs; use a fresh folder")
        suite.base.verify_pins(manifest["input_pins"])
        for name, expected in manifest["configuration_sha256"].items():
            if sha(name) != expected:
                raise RuntimeError("Prepared integration configuration changed")
        return manifest
    if {path.name for path in out.iterdir()} - {"supervisor.log"}:
        raise RuntimeError("Use an empty fresh integration output folder")
    train, candidate_eval = suite.seed_files(source)
    evaluation = suite.validated_eval_file(source, TASK)
    validation = evaluation.with_suffix(".validation.json")
    context = suite.context_manifest(source, TASK)
    training_ids = json.loads(train.read_text())[TASK]["success_seeds"]
    evaluation_ids = json.loads(evaluation.read_text())[TASK]["success_seeds"]
    proof = json.loads(validation.read_text())
    if (len(training_ids) != 1000 or len(evaluation_ids) != 150 or set(training_ids) & set(evaluation_ids)
        or proof.get("passed") is not True or proof.get("output_sha256") != sha(evaluation)
        or proof.get("accepted_seeds") != evaluation_ids):
        raise RuntimeError("Existing frozen training/evaluation split failed validation")
    bank = suite.context_module().validate_bank(context, task=TASK, train_seeds_path=train,
        eval_seeds_path=evaluation, max_actions=600)
    if not bank["complete"] or suite.native_caps()[TASK] != 600:
        raise RuntimeError("Need the existing complete handover arm bank and native cap600")
    pins = {str(path): suite.base.file_identity(path) for path in (train, candidate_eval, evaluation, validation)}
    for path in context.parent.rglob("*"):
        if path.is_file() and path.name in {"manifest.json", "frames.npy", "metadata.json"}:
            pins[str(path)] = suite.base.file_identity(path)
    wrapper = out / "diagnostic_train.py"
    wrapper.write_text("import os, runpy\nfrom icl_reward.overlap_integration_probe import install_driver\n"
        "install_driver(os.environ['ICR_OVERLAP_INTEGRATION_RECEIPTS'])\n"
        f"runpy.run_path({str(ROOT / 'third_party/rlinf/examples/embodiment/train_embodied_agent.py')!r}, run_name='__main__')\n")
    configurations = {}
    for method, variant, overlap, replicas in CASES:
        case = out / f"{method}_{variant}"
        options = suite.performance_options(overlap, replicas)
        suite.prepare(case, (TASK,), 400, **options)
        link = case / "inputs/contexts" / TASK
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(context.parent.resolve(), target_is_directory=True)
        cfg = suite.make_config(case, TASK, method, "benchmark", envs=8, iterations=400,
            tasks=(TASK,), directory=case / "run", **options)
        cfg["env"]["train"]["seeds_path"] = str(train)
        cfg["env"]["eval"]["seeds_path"] = str(evaluation)
        suite.validate_config(cfg, TASK, method, "benchmark", envs=8, iterations=400, cap=600, **options)
        path = case / "diagnostic_config.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        configurations[str(path)] = sha(path)
    manifest = {"prepared": True, "source_suite": str(source), "cases": [list(row) for row in CASES],
        "task": TASK, "native_action_cap": 600, "collections": 2, "attempts_per_collection": 8,
        "readiness_collections": 1, "critic_actor_updates_per_rank": [40, 20],
        "source_training_configuration_unchanged": True,
        "scope": "Fresh disposable real8env/Motus/20x32/PBRS/SAC integration; readiness1 is diagnostic, no final evaluation",
        "context_validation": bank, "input_pins": pins, "configuration_sha256": configurations,
        "entrypoint": str(wrapper), "created_at_utc": suite.noise.utc_now()}
    suite.base.write_json(manifest_path, manifest)
    return manifest


class IntegrationSuite(suite.Suite):
    def __init__(self, args, harness_out, case_name, entrypoint, method):
        self.harness_out, self.case_name, self.entrypoint, self.method = harness_out, case_name, entrypoint, method
        super().__init__(args)

    def status(self, stage, **details):
        super().status(stage, **details)
        progress(self.harness_out, stage, case=self.case_name, global_step=self.state.get("global_step"),
                 log_path=self.state.get("log_path"), child_pid=self.state.get("child_pid"),
                 owned_reward_pid=self.state.get("owned_reward_pid"))
        import psutil
        memory = psutil.virtual_memory()
        with (self.harness_out / "host_memory_samples.jsonl").open("a") as handle:
            handle.write(json.dumps({"time": time.time(), "case": self.case_name,
                "available_bytes": memory.available, "used_bytes": memory.used}) + "\n")

    def owned_process(self, command, log, environment, cwd, stage, *, timeout=0):
        environment = dict(environment, RLINF_EXT_MODULE="icl_reward.overlap_integration_probe",
            ICR_OVERLAP_INTEGRATION_RECEIPTS=str(Path(log).parent / "integration_receipts"))
        command = list(command)
        command[2] = str(self.entrypoint)
        result = super().owned_process(command, log, environment, cwd, stage, timeout=timeout)
        # Preserve compact evidence before run_stage verifies/deletes full weights.
        checkpoint = suite.checkpoint_path(Path(log).parent, TASK, self.method, 2)
        destination = Path(log).parent / "compact_evidence"
        destination.mkdir()
        for rank in (0, 1):
            shutil.copy2(checkpoint / f"actor/dsrl_checkpoint/checkpoint_rank_{rank}.pt", destination / f"rank_{rank}.pt")
        return result


def scene_stream(directory):
    records = []
    for path in sorted((directory / "collection_receipts").glob("scenes_rank_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            records.append({key: row[key] for key in ("rank", "reset_index", "requested_seeds", "actual_seeds", "instructions")})
    if len(records) != 4 or {row["rank"] for row in records} != {0, 1}:
        raise RuntimeError("Need exactly two resets on each of two ranks")
    return records


def wait_for_port_cooldown(timeout=90):
    """Wait for ownerless TCP teardown while retaining the original bind gate."""
    import psutil

    started = time.monotonic()
    while True:
        try:
            for port in (8000, 8002):
                suite.base.require_port_free(port)
            return time.monotonic() - started
        except RuntimeError:
            owners = [connection for connection in psutil.net_connections(kind="inet")
                      if connection.laddr and connection.laddr.port in (8000, 8002)
                      and (connection.pid is not None or connection.status == psutil.CONN_LISTEN)]
            if owners:
                raise RuntimeError("Reward port has a live socket owner; refusing to wait or replace it")
            if time.monotonic() - started >= timeout:
                raise TimeoutError("Ownerless reward port did not clear within90 seconds")
            time.sleep(1)


def verify_compact_evidence(directory):
    import torch

    states, identities = [], {}
    for rank in (0, 1):
        path = directory / f"rank_{rank}.pt"
        identities[str(path)] = suite.base.file_identity(path)
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        if state.get("format") != "dsrl_compact_v1" or state.get("world_size") != 2:
            raise RuntimeError("Unexpected retained compact checkpoint architecture")
        suite.noise.verify_noise_heads(state)
        for optimizer, expected in zip(state["optimizers"], (20, 40), strict=True):
            entries = list(optimizer["state"].values())
            steps = [float(entry["step"]) for entry in entries if "step" in entry]
            moments = [entry["exp_avg"] for entry in entries if "exp_avg" in entry]
            if (not steps or any(step != expected for step in steps) or not moments
                or not all(torch.isfinite(value).all() for value in moments)
                or not any(torch.count_nonzero(value) for value in moments)):
                raise RuntimeError("Retained compact checkpoint does not prove40 critic/20 actor updates")
        states.append(state)
    if states[0]["model"].keys() != states[1]["model"].keys() or any(
        not torch.equal(value, states[1]["model"][name]) for name, value in states[0]["model"].items()
    ):
        raise RuntimeError("Retained distributed controller replicas differ")
    return {"passed": True, "critic_updates_per_rank": 40, "actor_updates_per_rank": 20,
            "controller_replicas_identical": True, "files": identities}


def reuse_completed_case(args, manifest, case, method, variant, overlap):
    """Recheck completed diagnostics; acknowledge only this harness's exact edit."""
    from icl_reward.overlap_integration_probe import validate_receipts

    source_pins = json.loads((case / "source_pins.json").read_text())
    changed_harness = None
    harness = str(Path(__file__).resolve())
    for name, expected in source_pins.items():
        current = suite.base.file_identity(Path(name), hash_contents="sha256" in expected)
        if current == expected:
            continue
        if (name != harness or not args.allow_harness_change_from
            or expected.get("sha256") != args.allow_harness_change_from):
            raise RuntimeError(f"Completed diagnostic input changed without an exact harness-only acknowledgment: {name}")
        changed_harness = {"path": name, "previous_identity": expected, "current_identity": current}
    record_path = case / "integration_result.json"
    record = json.loads(record_path.read_text())
    completed_path = case / "run/completed.json"
    completed = json.loads(completed_path.read_text())
    configuration = case / "run/input_config.yaml"
    if (record.get("passed") is not True or record.get("method") != method or record.get("variant") != variant
        or record.get("proof") != completed or completed.get("passed") is not True
        or completed.get("config_sha256") != sha(configuration)
        or sha(configuration) != manifest["configuration_sha256"][str(case / "diagnostic_config.yaml")]
        or completed.get("episode_attempts") != 16 or completed.get("disposable_checkpoint_removed") is not True):
        raise RuntimeError("Completed diagnostic receipt/configuration identity failed")
    if suite.base.scalar_series(case / "run", "env/num_trajectories") != [8., 8.]:
        raise RuntimeError("Completed diagnostic attempts differ")
    for key, tag in (("collection_seconds", "time/generate_rollouts"),
                     ("SAC_including_overlap_seconds", "time/actor_training"), ("sync_seconds", "time/sync_weights")):
        if record[key] != suite.base.scalar_series(case / "run", tag):
            raise RuntimeError("Completed diagnostic timing values changed")
    telemetry = validate_receipts(case / "run/integration_receipts", expected_overlap=overlap)
    if telemetry != record["telemetry"] or scene_stream(case / "run") != record["scene_stream"]:
        raise RuntimeError("Completed diagnostic scene/optimizer/reset evidence changed")
    suite.queue.reward_trace_proof(case / "run", reward_mode="progress_pbrs", pbrs_beta=0.3)
    if method == "icon":
        suite.context_route_proof(case / "run", suite.context_manifest(case, TASK))
    compact = verify_compact_evidence(case / "run/compact_evidence")
    if "compact_evidence" in record and compact != record["compact_evidence"]:
        raise RuntimeError("Retained compact checkpoint changed")
    receipt = {"verified_at_utc": suite.noise.utc_now(), "case": case.name,
        "passed": True, "original_source_pins_preserved": True, "harness_change": changed_harness,
        "original_source_pins_sha256": sha(case / "source_pins.json"),
        "completed_result_sha256": sha(record_path), "completed_receipt_sha256": sha(completed_path),
        "compact_evidence_verified_now": compact,
        "scope": "Reuses only this completed two-collection diagnostic; no training/replay resume or source-pin rewrite"}
    path = args.output_root / f"continuation_{case.name}_{time.time_ns()}.json"
    suite.base.write_json(path, receipt)
    progress(args.output_root, "completed_case_reverified", case=case.name, continuation_receipt=str(path))
    return record


def checkpoint_comparison(first, second):
    import numpy as np
    import torch

    differences, tensor_count = [], 0
    def compare(a, b, path):
        nonlocal tensor_count
        if isinstance(a, torch.Tensor):
            tensor_count += 1
            if a.shape != b.shape or a.dtype != b.dtype:
                differences.append({"path": path, "shape_or_dtype_differs": True})
            elif not torch.equal(a, b):
                difference = float((a.to(torch.float64) - b.to(torch.float64)).abs().max())
                differences.append({"path": path, "max_abs_difference": difference})
        elif isinstance(a, np.ndarray):
            if not np.array_equal(a, b):
                differences.append({"path": path, "array_differs": True})
        elif isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                differences.append({"path": path, "keys_differ": True})
            else:
                for key in a:
                    compare(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, (list, tuple)) and isinstance(b, type(a)) and len(a) == len(b):
            for index, (left, right) in enumerate(zip(a, b)):
                compare(left, right, f"{path}.{index}")
        elif a != b:
            differences.append({"path": path, "value_differs": True})
    components = {}
    for rank in (0, 1):
        left = torch.load(first / f"rank_{rank}.pt", map_location="cpu", mmap=True, weights_only=False)
        right = torch.load(second / f"rank_{rank}.pt", map_location="cpu", mmap=True, weights_only=False)
        for key in left:
            before = len(differences)
            compare(left[key], right[key], f"rank{rank}.{key}")
            added = differences[before:]
            component = components.setdefault(key, {"bitwise_equal": True, "difference_count": 0, "max_abs_difference": 0.0})
            component["bitwise_equal"] &= not added
            component["difference_count"] += len(added)
            component["max_abs_difference"] = max(component["max_abs_difference"], max((row.get("max_abs_difference", 0.) for row in added), default=0.))
    return {"bitwise_equal": not differences, "tensors_compared": tensor_count,
            "components": components, "differences": differences[:100], "difference_count": len(differences),
            "note": "Real stochastic/GPU training parity is measured, not assumed; original rank-equality/counter proofs are mandatory."}


def execute(args, manifest):
    import yaml
    from icl_reward.overlap_integration_probe import validate_receipts

    results = []
    for method, variant, overlap, replicas in CASES:
        name, case = f"{method}_{variant}", args.output_root / f"{method}_{variant}"
        if (case / "integration_result.json").exists():
            if not args.resume:
                raise RuntimeError("Completed diagnostic exists; explicit --resume is required")
            results.append(reuse_completed_case(args, manifest, case, method, variant, overlap))
            continue
        cooldown = wait_for_port_cooldown()
        progress(args.output_root, "ports_clear", case=name, cooldown_seconds=cooldown)
        case_args = SimpleNamespace(output_root=case, iterations=400, overlap_env_bootstrap=overlap,
            reward_replicas=replicas, restart_incomplete=False, train_envs="8")
        runner = IntegrationSuite(case_args, args.output_root, name, manifest["entrypoint"], method)
        try:
            runner.audit = runner.preflight()
            (case / "upstream_vector_env.py").write_bytes(suite.probe.upstream_source())
            runner.pins = suite.collect_source_pins(case)
            runner.pins.update(manifest["input_pins"])
            for path in (args.output_root / "integration_manifest.json", Path(manifest["entrypoint"]), case / "diagnostic_config.yaml",
                         case / "upstream_vector_env.py"):
                runner.pins[str(path)] = suite.base.file_identity(path)
            suite.base.write_json(case / "source_pins.json", runner.pins)
            runner.start_server(method, TASK, case / "service")
            port = 8002 if method == "icon" else 8000
            before = suite.base.http_json(f"http://127.0.0.1:{port}/gpu_status")
            cfg = yaml.safe_load((case / "diagnostic_config.yaml").read_text())
            proof = runner.run_stage(TASK, method, "benchmark", 8, cfg=cfg, directory=case / "run", benchmark=True)
            compact = verify_compact_evidence(case / "run/compact_evidence")
            after = suite.base.http_json(f"http://127.0.0.1:{port}/gpu_status")
            jobs = {str(index): after["gpu_stats"][str(index)]["total_requests"] - before["gpu_stats"][str(index)]["total_requests"]
                    for index in range(replicas)}
            if any(count <= 0 for count in jobs.values()):
                raise RuntimeError("A requested reward replica processed no real training requests")
            logs = "\n".join(path.read_text(errors="replace") for path in (case / "service").glob("session_*/service.log"))
            active = [int(value) for value in re.findall(r"Acquired GPU \d+ .*?active_jobs=(\d+)", logs)]
            if not active or max(active) != replicas:
                raise RuntimeError("Actual reward request concurrency was not observed")
            telemetry = validate_receipts(case / "run/integration_receipts", expected_overlap=overlap)
            collection = suite.base.scalar_series(case / "run", "time/generate_rollouts")
            training = suite.base.scalar_series(case / "run", "time/actor_training")
            sync = suite.base.scalar_series(case / "run", "time/sync_weights")
            if any(len(values) != 2 for values in (collection, training, sync)):
                raise RuntimeError("Need two complete real training iterations")
            record = {"passed": True, "method": method, "variant": variant, "proof": proof,
                "compact_evidence": compact,
                "telemetry": telemetry, "scene_stream": scene_stream(case / "run"),
                "reward_pool_before": before, "reward_pool_after": after,
                "reward_replica_request_counter_deltas": jobs, "observed_max_reward_jobs": max(active),
                "counter_note": "Server counters double-count successful requests; positive deltas prove activity only.",
                "collection_seconds": collection, "SAC_including_overlap_seconds": training, "sync_seconds": sync,
                "two_iteration_seconds_excluding_save": sum(collection + training + sync)}
            results.append(record)
            suite.base.write_json(case / "integration_result.json", record)
            suite.base.write_json(args.output_root / "partial.json", {"cases": results})
        finally:
            if runner.child:
                runner.child.stop()
                runner.child = None
            runner.stop_server()
    streams = [record["scene_stream"] for record in results]
    if any(stream != streams[0] for stream in streams[1:]):
        raise RuntimeError("Cases did not use matching accepted scene/language streams")
    comparisons = {}
    for method in ("icon", "robometer"):
        baseline = args.output_root / f"{method}_baseline/run/compact_evidence"
        combined = args.output_root / f"{method}_combined/run/compact_evidence"
        comparisons[method] = checkpoint_comparison(baseline, combined)
        pair = [record for record in results if record["method"] == method]
        comparisons[method]["reset_scene_inputs_equal"] = pair[0]["telemetry"]["scene_inputs"] == pair[1]["telemetry"]["scene_inputs"]
        comparisons[method]["first_chunk_hashes_equal"] = pair[0]["telemetry"]["first_action_hashes"] == pair[1]["telemetry"]["first_action_hashes"]
        comparisons[method]["initial_collection_reset_inputs_equal"] = pair[0]["telemetry"]["scene_inputs"][::2] == pair[1]["telemetry"]["scene_inputs"][::2]
        comparisons[method]["initial_collection_first_chunks_equal"] = pair[0]["telemetry"]["first_action_hashes"][::2] == pair[1]["telemetry"]["first_action_hashes"][::2]
    report = {"passed": True, "cases": results, "matching_scene_language_streams": True,
        "compact_checkpoint_comparisons": comparisons,
        "timing_limit": "Two collections only, with startup/cache warmup and final save excluded from phase sums. Overlap relocates reset across iterations: compare two-iteration sums as well as each phase. Full stochastic training scores are not predicted."}
    suite.base.write_json(args.output_root / "summary.json", report)
    progress(args.output_root, "complete", cases_passed=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-suite", type=Path, default=ROOT / "outputs/experiments/motus_50tasks/batch01_20261125")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reverify and reuse completed diagnostic cases only")
    parser.add_argument("--allow-harness-change-from", help="With --resume, acknowledge this harness's exact prior SHA256; all other old pins must match")
    args = parser.parse_args()
    args.output_root, args.source_suite = args.output_root.absolute(), args.source_suite.absolute()
    if args.allow_harness_change_from and (not args.resume or re.fullmatch(r"[0-9a-f]{64}", args.allow_harness_change_from) is None):
        parser.error("Harness-change acknowledgment requires --resume and an exact lowercase SHA256")
    lock_path = ROOT / "outputs/.motus_gpu_experiment.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = prepare(args.output_root, args.source_suite)
        if args.check_only:
            print(json.dumps({"prepared": True, "cases": manifest["cases"], "nvme_output": str(args.output_root.resolve()),
                              "input_files_pinned": len(manifest["input_pins"])}))
            return
        if (args.output_root / "experiment_status.json").exists() and not args.resume:
            raise RuntimeError("Integration already started; use a fresh output directory")
        if args.resume and (args.output_root / "experiment_status.json").exists():
            shutil.copy2(args.output_root / "experiment_status.json",
                         args.output_root / f"status_before_resume_{time.time_ns()}.json")
        def interrupt(*_):
            raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        try:
            execute(args, manifest)
        except BaseException as error:
            progress(args.output_root, "failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
