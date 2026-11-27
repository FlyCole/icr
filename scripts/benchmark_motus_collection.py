"""Bounded ICON PBRS collection comparison: 2/4/8 envs, 32 attempts per collection.

Each case starts a fresh Motus noise controller and replay, discards one warmup
collection, then times one collection. SAC readiness is unreachable; no policy
updates, evaluation, or checkpoints occur. Real rendering, HTTP reward scoring,
trajectory assembly and replay insertion remain in the measured path.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("collection_eight_helpers", ROOT / "scripts/run_motus_eight_env_queue.py")
eight = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = eight
SPEC.loader.exec_module(eight)
arm, queue, objects, probe = eight.arm, eight.queue, eight.objects, eight.probe
base, noise = eight.base, eight.noise
TASK, ATTEMPTS, READINESS = eight.TASK, 32, 10**9
ENTRYPOINT = ROOT / "scripts/train_motus_collection_benchmark.py"
EXTENSION = ROOT / "src/icl_reward/collection_benchmark.py"
OUT = ROOT / "outputs/diagnostics/motus_collection_scaling_20261123/benchmark"


def case_name(envs, batch):
    if envs not in (2, 4, 8) or batch not in (2, 4):
        raise ValueError("Benchmark supports 2/4/8 environments and request batch 2/4")
    return f"env{envs}_batch{batch}"


def case_path(out, envs, batch):
    return Path(out) / "cases" / case_name(envs, batch)


def overrides(settings, *, out, envs, batch, warmup=1, timed=1):
    total = warmup + timed
    return (*arm.stage_overrides("train", settings, out=out),
            f"runner.max_steps={total}", f"runner.max_epochs={total}",
            "runner.save_interval=-1", "runner.val_check_interval=-1",
            f"algorithm.replay_buffer.min_buffer_size={READINESS}",
            f"algorithm.train_actor_steps={READINESS}",
            f"env.train.total_num_envs={envs}",
            f"env.train.rollout_epoch={ATTEMPTS // envs}",
            "env.train.use_fixed_reset_state_ids=false",
            "env.train.task_config.single_thread_render=false",
            f"+reward.model.max_request_batch_size={batch}")


def expected_config(settings, *, out, envs, batch, warmup=1, timed=1):
    expected = copy.deepcopy(arm.resolved_configs(settings, out=out)[0]["train"])
    expected["runner"].update(max_steps=warmup + timed, max_epochs=warmup + timed,
                              save_interval=-1, val_check_interval=-1)
    expected["algorithm"]["replay_buffer"]["min_buffer_size"] = READINESS
    expected["algorithm"]["train_actor_steps"] = READINESS
    expected["env"]["train"].update(total_num_envs=envs, rollout_epoch=ATTEMPTS // envs,
                                      use_fixed_reset_state_ids=False)
    expected["env"]["train"]["task_config"]["single_thread_render"] = False
    expected["reward"]["model"]["max_request_batch_size"] = batch
    return expected


def resolved_config(settings, **options):
    cfg = objects.compose_config(arm.CONFIG, overrides(settings, **options))
    changed = arm.differences(expected_config(settings, **options), cfg)
    if changed:
        raise RuntimeError("Unexpected collection benchmark config: " + ", ".join(changed))
    return cfg


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize_series(series, *, warmup, timed):
    required = ("time/generate_rollouts", "time/step", "env/num_trajectories")
    count = warmup + timed
    for tag in required:
        values = series.get(tag, [])
        if len(values) != count or not all(math.isfinite(v) for v in values):
            raise RuntimeError(f"Missing/invalid benchmark metric {tag}: {values}")
    if series["env/num_trajectories"] != [float(ATTEMPTS)] * count:
        raise RuntimeError("Every benchmark collection must contain exactly 32 episode attempts")
    if any(tag.startswith("train/") and any(abs(v) > 0 for v in values)
           for tag, values in series.items()):
        raise RuntimeError("Frozen collection benchmark unexpectedly logged optimizer metrics")
    timings = {tag: values[warmup:] for tag, values in series.items()
               if tag.startswith("time/") and len(values) == count}
    seconds = sum(timings["time/generate_rollouts"])
    if seconds <= 0:
        raise RuntimeError("Measured collection time must be positive")
    return {"warmup_collections": warmup, "timed_collections": timed,
            "timed_attempts": ATTEMPTS * timed,
            "mean_collection_seconds": seconds / timed,
            "attempts_per_hour": ATTEMPTS * timed * 3600 / seconds,
            "mean_step_seconds": sum(timings["time/step"]) / timed,
            "timing_series_seconds": timings,
            "episode_attempts": series["env/num_trajectories"],
            "success_once": series.get("env/success_once", []),
            "note": "Nested timing series must not be added together."}


def tensorboard_series(directory):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    reader = EventAccumulator(str(directory / "tensorboard"), size_guidance={"scalars": 0}).Reload()
    result = {}
    for tag in reader.Tags()["scalars"]:
        items = sorted(reader.Scalars(tag), key=lambda item: item.step)
        if len({item.step for item in items}) != len(items):
            raise RuntimeError(f"Duplicate scalar steps for {tag}")
        result[tag] = [float(item.value) for item in items]
    return result


def scene_streams(records, *, warmup, timed):
    streams = {}
    for rank in (0, 1):
        rows = records.get(f"scenes_rank_{rank}", [])
        rows = sorted(rows, key=lambda row: row["reset_index"])
        requested = [seed for row in rows for seed in row["requested_seeds"]]
        actual = [seed for row in rows for seed in row["actual_seeds"]]
        stop = (warmup + timed) * (ATTEMPTS // 2)
        start = warmup * (ATTEMPTS // 2)
        if len(requested) < stop or len(actual) < stop:
            raise RuntimeError(f"Missing complete reset scene stream for rank {rank}")
        streams[str(rank)] = {"timed_requested": requested[start:stop],
                              "timed_actual": actual[start:stop]}
    return streams


def real_workload(records, *, envs, warmup, timed):
    chunks = [row for row in records if row["collection"] >= warmup]
    expected_rows = (ATTEMPTS // envs) * 20
    for rank in (0, 1):
        for collection in range(warmup, warmup + timed):
            rows = [row for row in chunks if row["rank"] == rank and row["collection"] == collection]
            if len(rows) != expected_rows or any(len(row["valid_actions"]) != envs // 2 for row in rows):
                raise RuntimeError("Missing or duplicated native chunk/action receipts")
    if len(chunks) != expected_rows * 2 * timed:
        raise RuntimeError("Unexpected timed collection identifiers in action receipts")
    actions = sum(sum(row["valid_actions"]) for row in chunks)
    valid = sum(row["valid_chunks"] for row in chunks)
    if actions <= 0 or valid <= 0:
        raise RuntimeError("Timed benchmark must contain real executed actions and valid chunks")
    return actions, valid


class CollectionBenchmark(queue.QueueSupervisor):
    def __init__(self, args):
        args.task, args.methods, args.low_gpu_memory = TASK, ("icon",), True
        args.reward_mode, args.penalty_weight, args.pbrs_beta = "progress_pbrs", 0.3, 0.3
        super().__init__(args)
        self.run_dir = self.out / "benchmark_run"
        self.settings = arm.read_settings(args.config)
        self.bank_evidence, self.gpu_lock = None, None
        self.phase = "benchmark"

    def preflight(self):
        if not self.out.is_dir():
            raise RuntimeError("Create a fresh dedicated benchmark output directory first")
        for name in ("benchmark_run", "cases", "summary.json", "upstream_vector_env.py"):
            if (self.out / name).exists():
                raise RuntimeError(f"Benchmark output is not fresh: {name}")
        consumers = queue.deferred.source_consumers({"repo_root": str(ROOT),
            "stage_root": str(ROOT / "outputs/staged_rollout_defaults_20261105/repo")})
        if consumers:
            raise RuntimeError("Source-consuming jobs are active: " + json.dumps(consumers))
        base.require_port_free(8002)
        if shutil.disk_usage(self.out).free < 20 * 1024**3:
            raise RuntimeError("Bounded collection benchmark needs 20 GiB free")
        if shutil.disk_usage("/dev/shm").free < 32 * 1024**3:
            raise RuntimeError("Benchmark requires 32 GiB free /dev/shm for isolated Ray")
        provenance = arm.collector.preflight(self.settings, self.args.config)
        readiness = arm.bank_readiness(self.settings, provenance)
        if not readiness["complete"]:
            raise RuntimeError("Benchmark requires the existing successful left/right context bank")
        core = objects.require_cache_core()
        pins = arm.collect_pins(self.settings, core, self.args.config, readiness["evidence"])
        for path in (Path(__file__), ENTRYPOINT, EXTENSION, eight.EXTENSION,
                     ROOT / "scripts/run_motus_eight_env_queue.py", ROOT / "src/icl_reward/replay_mmap.py"):
            pins[str(path)] = base.file_identity(path)
        configs = {}
        for envs, batch in self.cases():
            configs[case_name(envs, batch)] = resolved_config(self.settings,
                out=case_path(self.out, envs, batch), envs=envs, batch=batch,
                warmup=self.args.warmup, timed=self.args.timed)
        seed_path = Path(next(iter(configs.values()))["env"]["train"]["seeds_path"])
        seed_count = len(json.loads(seed_path.read_text())[TASK]["success_seeds"])
        if seed_count % 8:
            raise RuntimeError("Matched two-worker seed partition must be divisible into groups of four")
        base.verify_pins(pins)
        source = probe.upstream_source()
        return {"passed": True, "benchmark_only": True, "task": TASK,
                "warmup_collections": self.args.warmup, "timed_collections": self.args.timed,
                "episode_attempts_per_collection": ATTEMPTS, "controller_frozen": True,
                "readiness_units": "trajectories", "readiness": READINESS,
                "configurations": configs, "context_bank": readiness,
                "collector_provenance": provenance, "cache_core": core,
                "seed_count": seed_count, "upstream_vector_sha256": hashlib.sha256(source).hexdigest(),
                "initial_gpu_sample": probe.gpu_sample(), "source_model_context_pins": pins,
                "matching_limit": "Same scene stream and attempt budget; stochastic policy action batches can differ."}

    def cases(self):
        result = [(envs, 2) for envs in self.args.envs]
        if self.args.include_batch4:
            result += [(envs, 4) for envs in self.args.envs]
        return result

    def run_case(self, envs, batch):
        import yaml

        name = case_name(envs, batch)
        out = case_path(self.out, envs, batch)
        out.mkdir(parents=True, exist_ok=False)
        directory = queue.stage_path("icon", "train", out=out, task=TASK)
        receipts = out / "render_receipts"
        receipts.mkdir()
        data_receipts = out / "collection_receipts"
        data_receipts.mkdir()
        ray_code = f"cb-{envs}-{batch}"
        environment = base.native_environment(ray_code)
        ray_path = Path(environment["RAY_TMPDIR"])
        mmap_directory = eight.prepare_replay_mmap_directory(out, "icon", "train")
        environment.update(RLINF_EXT_MODULE="icl_reward.collection_benchmark",
            ICR_REPLAY_MMAP_DIR=str(mmap_directory.resolve()),
            ICR_ROBOTWIN_UPSTREAM_VECTOR=str(self.out / "upstream_vector_env.py"),
            ICR_ROBOTWIN_UPSTREAM_SHA256=self.audit["upstream_vector_sha256"],
            ICR_ROBOTWIN_RENDER_RECEIPTS=str(receipts),
            ICR_COLLECTION_BENCHMARK_RECEIPTS=str(data_receipts),
            ICR_COLLECTION_BENCHMARK_ROUNDS=str(ATTEMPTS // envs), SAPIEN_DISABLE_RAY_TRACING="1")
        command = [str(ROOT / "rlinf/bin/python"), "-u", str(ENTRYPOINT),
                   "--config-path", str(ROOT / "configs"), "--config-name", arm.CONFIG,
                   *overrides(self.settings, out=out, envs=envs, batch=batch,
                              warmup=self.args.warmup, timed=self.args.timed)]
        log = out / "collection.log"
        before = base.http_json("http://127.0.0.1:8002/health")
        base.verify_pins(self.pins)
        started = time.monotonic()
        sid = None
        try:
            with log.open("x") as handle, (out / "gpu_samples.jsonl").open("a") as samples:
                self.child = noise.OwnedChild(subprocess.Popen(command, cwd=ROOT / "third_party/rlinf",
                    env=environment, stdin=subprocess.DEVNULL, stdout=handle,
                    stderr=subprocess.STDOUT, start_new_session=True))
                sid = self.child.pid
                self.status(name, child_pid=sid, log_path=str(log), global_step=0,
                            episode_attempts_per_collection=ATTEMPTS)
                base.write_json(out / "launch.json", {"argv": command, "session": sid,
                    "ray_path": str(ray_path), "source_pins": self.pins,
                    "timeout_seconds": self.args.case_timeout_seconds})
                while self.child.process.poll() is None:
                    if self.server.process.poll() is not None:
                        raise RuntimeError("Owned ICON service exited during benchmark")
                    if time.monotonic() - started > self.args.case_timeout_seconds:
                        raise TimeoutError(f"Bounded collection benchmark timed out: {name}")
                    samples.write(json.dumps(probe.gpu_sample(sid)) + "\n")
                    samples.flush()
                    self.status(name, **noise.log_progress(log))
                    time.sleep(5)
                code = self.child.process.returncode
            probe.stop_owned(self.child)
            self.child = None
            if code:
                raise RuntimeError(f"{name} exited {code}; see {log}")
            saved = yaml.safe_load((directory / "tensorboard/config.yaml").read_text())
            expected = self.audit["configurations"][name]
            changed = arm.differences(expected, saved, runtime=True)
            if changed:
                raise RuntimeError("Runtime benchmark config changed: " + ", ".join(changed))
            if any(directory.rglob("global_step_*")):
                raise RuntimeError("Collection-only benchmark unexpectedly saved a checkpoint")
            text = log.read_text(errors="replace")
            if text.count("skipping training") < self.args.warmup + self.args.timed:
                raise RuntimeError("Missing explicit proof that all SAC optimizer rounds were skipped")
            result = summarize_series(tensorboard_series(directory), warmup=self.args.warmup,
                                      timed=self.args.timed)
            rendering = eight.verify_render_receipts(receipts, self.audit["upstream_vector_sha256"],
                self.audit["initial_gpu_sample"], num_envs_per_rank=envs // 2,
                minimum_resets=(self.args.warmup + self.args.timed) * (ATTEMPTS // envs),
                source_path=self.out / "upstream_vector_env.py")
            chunk_data = [item for path in data_receipts.glob("chunks_*.jsonl") for item in read_jsonl(path)]
            real_actions, valid_chunks = real_workload(chunk_data, envs=envs,
                warmup=self.args.warmup, timed=self.args.timed)
            scene_data = {path.stem: read_jsonl(path) for path in data_receipts.glob("scenes_*.jsonl")}
            after = base.http_json("http://127.0.0.1:8002/health")
            arm.validate_health(after, self.settings, self.bank_evidence, hits=True)
            result.update(case=name, total_envs=envs, envs_per_rank=envs // 2,
                rollout_rounds=ATTEMPTS // envs, request_batch_size=batch,
                timed_real_actions=real_actions, timed_valid_chunks=valid_chunks,
                real_actions_per_second=real_actions / (result["mean_collection_seconds"] * self.args.timed),
                rendering=rendering, scene_receipts=scene_data,
                timed_scene_streams=scene_streams(scene_data, warmup=self.args.warmup,
                                                   timed=self.args.timed),
                reward_trace=queue.pbrs_trace_proof(directory),
                context_routing=arm.verify_routing(directory, self.bank_evidence),
                cache_health_before=before, cache_health_after=after,
                elapsed_process_seconds=time.monotonic() - started, controller_updates=0,
                matching_limit=self.audit["matching_limit"])
            base.verify_pins(self.pins)
            base.write_json(out / "result.json", result)
            return result
        finally:
            if self.child is not None:
                probe.stop_owned(self.child)
                self.child = None
            if sid is not None and noise.session_members(sid):
                raise RuntimeError("Benchmark workers remain live; retaining their replay files")
            eight.remove_replay_mmap_directory(mmap_directory, out, "icon", "train")
            if ray_path != Path(f"/dev/shm/mm-{os.getpid()}-{ray_code}") or ray_path.is_symlink():
                raise RuntimeError("Unexpected owned Ray path; refusing cleanup")
            if ray_path.exists():
                shutil.rmtree(ray_path)

    def execute(self):
        self.gpu_lock = (ROOT / "outputs/.motus_gpu_experiment.lock").open("a")
        fcntl.flock(self.gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        super().execute()

    def main(self):
        try:
            return super().main()
        finally:
            if self.gpu_lock is not None:
                self.gpu_lock.close()

    def _execute_locked(self):
        self.audit = self.preflight()
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.owns_run = True
        self.pins = self.audit["source_model_context_pins"]
        self.bank_evidence = self.audit["context_bank"]["evidence"]
        (self.out / "upstream_vector_env.py").write_bytes(probe.upstream_source())
        self.pins[str(self.out / "upstream_vector_env.py")] = base.file_identity(self.out / "upstream_vector_env.py")
        base.write_json(self.run_dir / "experiment_manifest.json", self.audit)
        (self.run_dir / "experiment.pid").write_text(str(os.getpid()) + "\n")
        queue.stage_path("icon", "run", out=self.out, task=TASK).mkdir(parents=True)
        self.state["method"] = "icon"
        self.status("preflight_passed")
        eight.EightEnvSupervisor.start_service(self, "icon")
        results = []
        for envs, batch in self.cases():
            results.append(self.run_case(envs, batch))
            reference = results[0]["timed_scene_streams"]
            for item in results:
                item["requested_scenes_match_reference"] = all(
                    item["timed_scene_streams"][str(rank)]["timed_requested"] ==
                    reference[str(rank)]["timed_requested"] for rank in (0, 1))
                item["actual_scenes_match_reference"] = all(
                    item["timed_scene_streams"][str(rank)]["timed_actual"] ==
                    reference[str(rank)]["timed_actual"] for rank in (0, 1))
            if not all(item["requested_scenes_match_reference"] for item in results):
                raise RuntimeError("Benchmark layout changed the requested timed scene stream")
            ranked = sorted(results, key=lambda result: result["mean_collection_seconds"])
            base.write_json(self.out / "summary.json", {"complete": len(results) == len(self.cases()),
                "ranking": [item["case"] for item in ranked], "best": ranked[0], "results": results,
                "selection_basis": "Lowest mean timed end-to-end collection seconds for 32 attempts",
                "matching_limit": self.audit["matching_limit"]})
        self.stop_owned_service()
        self.status("complete", best=ranked[0]["case"], child_pid=None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUT)
    parser.add_argument("--context-config", "--config", dest="config", type=Path, default=arm.CONTEXT_CONFIG)
    parser.add_argument("--envs", type=int, nargs="+", choices=(2, 4, 8), default=[2, 4, 8])
    parser.add_argument("--warmup", type=int, choices=(1, 2), default=1)
    parser.add_argument("--timed", type=int, choices=(1, 2), default=1)
    parser.add_argument("--include-batch4", action="store_true", help="After all baseline cases, test batch 4")
    parser.add_argument("--case-timeout-seconds", type=float, default=2100)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    args.output_root, args.config = args.output_root.absolute(), args.config.absolute()
    if len(set(args.envs)) != len(args.envs):
        parser.error("Environment counts must be distinct")
    if not math.isfinite(args.case_timeout_seconds) or not 120 <= args.case_timeout_seconds <= 7200:
        parser.error("case-timeout-seconds must be between 120 and 7200")
    return args


def main(argv=None):
    args = parse_args(argv)
    benchmark = CollectionBenchmark(args)
    if args.check_only:
        audit = benchmark.preflight()
        print(json.dumps({k: v for k, v in audit.items() if k not in {
            "configurations", "source_model_context_pins", "collector_provenance"}}, indent=2))
        return 0
    return benchmark.main()


if __name__ == "__main__":
    raise SystemExit(main())
