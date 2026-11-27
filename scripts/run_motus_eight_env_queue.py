"""Fresh eight-env Motus PBRS: arm-matched ICON, then Robometer, with evals.

Each method proves its actual eight-env reward/SAC integration before a fresh
400-collection run. Four rollout rounds collect 32 episode attempts per
training iteration. Historical launchers/configuration defaults are unchanged.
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
import urllib.error

ROOT = Path(__file__).resolve().parents[1]


def _import(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


arm = _import("eight_env_arm_helpers", "run_motus_arm_context_experiment.py")
probe = _import("eight_env_probe_helpers", "check_motus_four_envs.py")
queue, objects = arm.queue, arm.objects
noise, base = queue.noise, queue.base
TASK, METHODS = "move_can_pot", ("icon", "robometer")
TRAIN_ENVS, ROLLOUT_ROUNDS, REQUEST_BATCH_SIZE = 8, 4, 2
INITIAL_MIN_FREE_BYTES = 1100 * 1024**3
CONTEXT_CONFIG = arm.CONTEXT_CONFIG
OUT = ROOT / "outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_arm_context_env8_lowmem"
EXTENSION = ROOT / "src/icl_reward/robotwin_upstream_probe.py"


def stage_path(method, stage, *, out=OUT):
    return queue.stage_path(method, stage, out=out, task=TASK)


def config_name(method, stage):
    if method == "icon":
        return arm.CONFIG + ("_eval" if stage == "eval" else "")
    return queue.config_name(method, evaluation=stage == "eval", task=TASK,
                             reward_mode="progress_pbrs")


def baseline_configs(settings, *, out=OUT, beta=0.3):
    icons, _ = arm.resolved_configs(settings, out=out, beta=beta)
    robo = queue.resolved_configs(out=out, task=TASK, methods=("robometer",),
                                  low_gpu_memory=True, reward_mode="progress_pbrs",
                                  pbrs_beta=beta)
    return {"icon": icons, "robometer": robo["robometer"]}


def stage_overrides(method, stage, settings, *, out=OUT, beta=0.3):
    if method == "icon":
        values = list(arm.stage_overrides(stage, settings, out=out, beta=beta))
    else:
        values = list(queue.stage_overrides(method, stage, out=out, task=TASK,
                     low_gpu_memory=True, reward_mode="progress_pbrs", pbrs_beta=beta))
    mode = "eval" if stage == "eval" else "train"
    values.append(f"env.{mode}.task_config.single_thread_render=false")
    if stage != "eval":
        values += [f"env.train.total_num_envs={TRAIN_ENVS}",
                   f"+reward.model.max_request_batch_size={REQUEST_BATCH_SIZE}"]
        if stage == "train":
            values.append(f"env.train.rollout_epoch={ROLLOUT_ROUNDS}")
    return tuple(values)


def verify_config(cfg, method, stage, settings, *, out=OUT, beta=0.3, runtime=False):
    expected = copy.deepcopy(baseline_configs(settings, out=out, beta=beta)[method][stage])
    mode = "eval" if stage == "eval" else "train"
    expected["env"][mode]["task_config"]["single_thread_render"] = False
    if stage != "eval":
        expected["env"]["train"]["total_num_envs"] = TRAIN_ENVS
        expected["reward"]["model"]["max_request_batch_size"] = REQUEST_BATCH_SIZE
        if stage == "train":
            expected["env"]["train"]["rollout_epoch"] = ROLLOUT_ROUNDS
    changed = arm.differences(expected, cfg, runtime=runtime)
    if changed:
        raise RuntimeError("Eight-env config differs from the matched PBRS contract: " + ", ".join(changed))
    return expected


def resolved_configs(settings, *, out=OUT, beta=0.3):
    configurations = {}
    for method in METHODS:
        configurations[method] = {}
        for stage in ("smoke", "train", "eval"):
            cfg = objects.compose_config(config_name(method, stage),
                                         stage_overrides(method, stage, settings, out=out, beta=beta))
            verify_config(cfg, method, stage, settings, out=out, beta=beta)
            configurations[method][stage] = cfg
    return configurations


def smoke_seed_payload(evidence):
    seeds = evidence["smoke_scene_seeds"]
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise RuntimeError("Need the distinct successful left/right training context scenes")
    # partition_success_seeds rounds worker partitions down to groups of four.
    # Eight entries are essential: two entries would leave empty partitions.
    return {TASK: {"success_seeds": seeds * (TRAIN_ENVS // len(seeds))}}


def prepare_replay_mmap_directory(out, method, stage):
    if method not in METHODS or stage not in ("smoke", "train", "eval"):
        raise ValueError("Unexpected replay mapping stage")
    root = Path(out) / ".replay_mmap"
    if root.is_symlink():
        raise RuntimeError("Replay mapping root must be owned by this fresh run")
    directory = root / f"{method}_{stage}"
    directory.mkdir(parents=True, exist_ok=False)
    marker = {"supervisor_pid": os.getpid(), "output_root": str(Path(out).resolve()),
              "method": method, "stage": stage}
    base.write_json(directory / "owner.json", marker)
    return directory


def remove_replay_mmap_directory(directory, out, method, stage):
    expected = Path(out) / ".replay_mmap" / f"{method}_{stage}"
    if (Path(directory) != expected or expected.is_symlink() or expected.parent.is_symlink()
        or not expected.resolve().is_relative_to(Path(out).resolve())):
        raise RuntimeError("Refusing to remove a replay mapping outside this owned stage")
    marker = json.loads((expected / "owner.json").read_text())
    if marker != {"supervisor_pid": os.getpid(), "output_root": str(Path(out).resolve()),
                  "method": method, "stage": stage}:
        raise RuntimeError("Replay mapping ownership does not match this supervisor")
    shutil.rmtree(expected)


def replay_mmap_receipt(directory, log):
    directory = Path(directory).resolve(strict=True)
    files = [p for p in directory.glob("cache-*.bin") if p.is_file() and not p.is_symlink()]
    logical = sum(p.stat().st_size for p in files)
    allocated = sum(p.stat().st_blocks * 512 for p in files)
    marker = f"REPLAY_MMAP_CACHE directory={directory} pid="
    matched = marker in Path(log).read_text(errors="replace")
    return {"passed": bool(files and logical > 0 and allocated > 0 and matched),
            "canonical_directory": str(directory), "file_count": len(files),
            "logical_bytes": logical, "allocated_bytes": allocated,
            "worker_log_directory_matched": matched}


def verify_render_receipts(directory, source_sha, gpu_sample, *, num_envs_per_rank,
                           minimum_resets, source_path=None):
    directory = Path(directory)
    source = Path(source_path) if source_path else directory.parents[3] / "upstream_vector_env.py"
    source = source.resolve(strict=True)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha:
        raise RuntimeError("Official VectorEnv snapshot no longer matches its pin")
    inventory = {g["uuid"].lower().removeprefix("gpu-"): probe.pci(g["pci"])
                 for g in gpu_sample["gpus"]}
    files = sorted(directory.glob("*.json"))
    if len(files) != 2:
        raise RuntimeError("Expected exactly two environment-worker rendering receipts")
    ranks = {}
    for path in files:
        value = json.loads(path.read_text())
        rank = value.get("worker_rank")
        uuid = str(value.get("cuda_uuid", "")).lower().removeprefix("gpu-")
        expected = probe.pci(value.get("render_pci_expected", ""))
        actual = value.get("render_pci_actual")
        if (type(rank) is not int or rank not in (0, 1) or rank in ranks
            or value.get("num_envs") != num_envs_per_rank
            or value.get("upstream_vector_sha256") != source_sha
            or uuid not in inventory or inventory[uuid] != expected
            or not isinstance(actual, list) or len(actual) != num_envs_per_rank
            or any(probe.pci(item) != expected for item in actual)
            or type(value.get("pid")) is not int or value["pid"] < 1
            or value.get("status") != "passed"
            or value.get("reset_count", 0) < minimum_resets
            or value.get("single_thread_render") is not False
            or value.get("vector_class_module") != "robotwin.envs.vector_env"
            or Path(value.get("upstream_vector_path", "")).resolve() != source
            or Path(value.get("vector_class_source", "")).resolve() != source):
            raise RuntimeError(f"Official VectorEnv / physical-GPU receipt failed: {path}")
        ranks[rank] = value
    if (set(ranks) != {0, 1}
        or len({v["cuda_uuid"].lower().removeprefix("gpu-") for v in ranks.values()}) != 2
        or len({v["pid"] for v in ranks.values()}) != 2):
        raise RuntimeError("Environment workers must occupy two distinct physical GPUs")
    return {"passed": True, "receipts": [str(p) for p in files], "ranks": ranks,
            "total_environments": 2 * num_envs_per_rank,
            "official_vector_sha256": source_sha, "physical_gpus_verified": True}


class EightEnvSupervisor(queue.QueueSupervisor):
    def __init__(self, args):
        args.task, args.methods, args.low_gpu_memory = TASK, METHODS, True
        args.reward_mode, args.penalty_weight = "progress_pbrs", queue.PENALTY_WEIGHT
        super().__init__(args)
        self.settings = arm.read_settings(args.config)
        self.bank_evidence = None
        self.gpu_lock = None
        self.ray_paths = []
        self.phase = None
        self.smoke_proofs = {}
        self.state.update(total_training_envs=TRAIN_ENVS, rollout_rounds=ROLLOUT_ROUNDS,
                          episode_attempts_per_iteration=32, context_match_mode="arm (ICON)")

    def preflight(self):
        queue.require_fresh(out=self.out, task=TASK, methods=METHODS)
        for name in ("upstream_vector_env.py", "gpu_memory_samples.jsonl", ".replay_mmap"):
            if (self.out / name).exists():
                raise RuntimeError(f"Destination already contains {name}")
        consumers = queue.deferred.source_consumers({"repo_root": str(ROOT),
                     "stage_root": str(ROOT / "outputs/staged_rollout_defaults_20261105/repo")})
        if consumers:
            raise RuntimeError("Other source-consuming experiments are active: " + json.dumps(consumers))
        configs = resolved_configs(self.settings, out=self.out, beta=self.pbrs_beta)
        storage = base.require_storage(out=self.out)
        available = shutil.disk_usage(self.out).free
        if available < INITIAL_MIN_FREE_BYTES:
            raise RuntimeError("Eight-env full replay/checkpoints need at least 1100 GiB initially free on the output filesystem")
        storage.update(initial_free_bytes=available,
                       eight_env_minimum_initial_free_bytes=INITIAL_MIN_FREE_BYTES,
                       replay_cache_storage="owned NVMe mmap; full replay preserved")
        for port in (8002, 8000):
            base.require_port_free(port)
        provenance = arm.collector.preflight(self.settings, self.args.config)
        readiness = arm.bank_readiness(self.settings, provenance)
        if not readiness["complete"]:
            raise RuntimeError("This matched experiment requires the existing successful left/right context bank")
        core = objects.require_cache_core()
        pins = queue.collect_pins(None, core, task=TASK, methods=METHODS,
                                  low_gpu_memory=True, reward_mode="progress_pbrs")
        pins.update(arm.collect_pins(self.settings, core, self.args.config, readiness["evidence"]))
        for path in (Path(__file__), EXTENSION, ROOT / "scripts/check_motus_four_envs.py",
                     ROOT / "scripts/train_motus_upstream_probe.py",
                     ROOT / "src/icl_reward/http.py", ROOT / "src/icl_reward/rlinf_reward.py",
                     ROOT / "src/icl_reward/replay_mmap.py"):
            pins[str(path)] = base.file_identity(path)
        base.verify_pins(pins)
        source = probe.upstream_source()
        return {"passed": True, "fresh_training": True, "task": TASK,
                "ordered_methods": list(METHODS), "reward_mode": "progress_pbrs",
                "pbrs_beta": self.pbrs_beta, "icon_context_match_mode": "arm",
                "training_collections": 400, "total_training_envs": TRAIN_ENVS,
                "rollout_rounds": ROLLOUT_ROUNDS, "episode_attempts_per_iteration": 32,
                "total_training_attempts_per_method": 12800, "final_evaluation_episodes": 150,
                "max_reward_request_batch_size": REQUEST_BATCH_SIZE,
                "low_gpu_memory": True, "configurations": configs,
                "context_bank": readiness, "collector_provenance": provenance,
                "cache_core": core, "storage": storage,
                "robometer": queue.offline_robometer_preflight(),
                "upstream_vector_commit": probe.UPSTREAM,
                "upstream_vector_sha256": hashlib.sha256(source).hexdigest(),
                "initial_gpu_sample": probe.gpu_sample(), "source_model_context_pins": pins}

    # The existing arm service/cache validators enforce exact demo hashes and
    # cache parity; the queue's Robometer path enforces its converter identity.
    cache_evidence = arm.ArmContextSupervisor.cache_evidence

    def start_service(self, method):
        """Own separate smoke/production replicas, identities and log files."""
        port = 8002 if method == "icon" else 8000
        base.require_port_free(port)
        self.server_kind = method
        directory = stage_path(method, "run", out=self.out)
        prefix = f"{method}_{self.phase}"
        if method == "icon":
            server = self.settings["server"]
            command = [str(ROOT / ".venv-icon/bin/python"), "-u", "-m", "robometer.evals.eval_server",
                       "context_demo_path=null"] + [
                f"{key}={str(value).lower() if isinstance(value, bool) else value}"
                for key, value in server.items()]
            cwd, environment = ROOT / "third_party/robometer_v2", base.server_environment()
        else:
            self.robometer_fingerprint = directory / f"{prefix}_source_fingerprint.json"
            command = [str(ROOT / "robometer/bin/python"), "-u",
                       str(ROOT / "scripts/serve_robometer_verified.py"),
                       "--fingerprint", str(self.robometer_fingerprint),
                       "model_path=" + str(ROOT / "checkpoints/Robometer-4B-inference"),
                       "num_gpus=1", "max_workers=1", "server_url=127.0.0.1", "server_port=8000"]
            cwd, environment = ROOT / "third_party/robometer", base.server_environment()
            environment.update(CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(cwd))
        log = directory / f"{prefix}_service.log"
        with log.open("x") as handle:
            self.server = noise.OwnedChild(subprocess.Popen(command, cwd=cwd, env=environment,
                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True))
        self.status(f"{method}_{self.phase}_service_loading", **{f"owned_{method}_pid": self.server.pid},
                    log_path=str(log), global_step=0)
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            if self.server.process.poll() is not None:
                raise RuntimeError(f"Owned {method} service exited while loading; see {log}")
            try:
                if method == "icon":
                    identity = base.http_json("http://127.0.0.1:8002/health", timeout=3)
                    arm.validate_health(identity, self.settings, self.bank_evidence)
                else:
                    identity = base.verify_robometer(fingerprint_path=self.robometer_fingerprint)
                    if identity["fingerprint"]["pid"] != self.server.pid:
                        raise RuntimeError("Robometer fingerprint belongs to another process")
                    self.pins[str(self.robometer_fingerprint)] = base.file_identity(self.robometer_fingerprint)
            except (OSError, urllib.error.URLError, json.JSONDecodeError):
                time.sleep(2)
                continue
            base.write_json(directory / f"{prefix}_service_identity.json", identity)
            return
        raise RuntimeError(f"Owned {method} service did not become healthy in 420 seconds")

    def receipt_dir(self, method, stage):
        return stage_path(method, "run", out=self.out) / "render_receipts" / stage

    def run_stage(self, method, stage):
        base.verify_pins(self.pins)
        base.require_storage(out=self.out)
        if method == "robometer" and stage != "eval":
            base.verify_robometer(fingerprint_path=self.robometer_fingerprint)
        directory = stage_path(method, stage, out=self.out)
        receipt_dir = self.receipt_dir(method, stage)
        receipt_dir.mkdir(parents=True, exist_ok=False)
        environment = base.native_environment(f"e8-{method[0]}-{stage[0]}")
        environment.pop("ICR_REPLAY_MMAP_DIR", None)
        ray_path = Path(environment["RAY_TMPDIR"])
        self.ray_paths.append(ray_path)
        mmap_directory = None
        environment.update(RLINF_EXT_MODULE="icl_reward.robotwin_upstream_probe",
            ICR_ROBOTWIN_UPSTREAM_VECTOR=str(self.out / "upstream_vector_env.py"),
            ICR_ROBOTWIN_UPSTREAM_SHA256=self.audit["upstream_vector_sha256"],
            ICR_ROBOTWIN_RENDER_RECEIPTS=str(receipt_dir), SAPIEN_DISABLE_RAY_TRACING="1")
        entrypoint = (ROOT / "third_party/rlinf/evaluations/eval_embodied_agent.py"
                      if stage == "eval" else ROOT / "scripts/train_motus_upstream_probe.py")
        command = [str(ROOT / "rlinf/bin/python"), "-u", str(entrypoint),
                   "--config-path", str(ROOT / "configs"), "--config-name", config_name(method, stage),
                   *stage_overrides(method, stage, self.settings, out=self.out, beta=self.pbrs_beta)]
        log = directory.with_suffix(".log")
        child_session = None
        try:
            if stage != "eval":
                mmap_directory = prepare_replay_mmap_directory(self.out, method, stage)
                environment["ICR_REPLAY_MMAP_DIR"] = str(mmap_directory.resolve())
            with log.open("x") as handle, (self.out / "gpu_memory_samples.jsonl").open("a") as samples:
                self.child = noise.OwnedChild(subprocess.Popen(command,
                    cwd=ROOT / "third_party/rlinf", env=environment,
                    stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True))
                child_session = self.child.pid
                self.status(f"{method}/{stage}", child_pid=self.child.pid,
                            child_session=self.child.pid, argv=command, log_path=str(log), global_step=0)
                started, changed_at, token = time.monotonic(), time.monotonic(), None
                while True:
                    progress = noise.log_progress(log)
                    self.status(f"{method}/{stage}", **progress)
                    current = (log.stat().st_size, progress.get("global_step"))
                    if current != token:
                        changed_at, token = time.monotonic(), current
                    try:
                        sample = probe.gpu_sample(self.child.pid)
                        sample.update(method=method, stage=stage)
                        sample["output_free_bytes"] = shutil.disk_usage(self.out).free
                        sample["host_memory_kib"] = {
                            key.rstrip(":"): int(value.split()[0])
                            for line in Path("/proc/meminfo").read_text().splitlines()
                            for key, value in [line.split(":", 1)]
                            if key in ("MemAvailable", "MemFree", "Cached", "SwapFree")}
                        samples.write(json.dumps(sample, allow_nan=False) + "\n")
                        samples.flush()
                    except (OSError, RuntimeError, subprocess.SubprocessError):
                        pass
                    code = self.child.process.poll()
                    if code is not None:
                        break
                    if self.server and self.server.process.poll() is not None:
                        raise RuntimeError("Owned reward server exited during training")
                    if stage == "smoke" and time.monotonic() - started > self.args.smoke_timeout_seconds:
                        raise TimeoutError("Eight-env reward/SAC smoke exceeded its bounded deadline")
                    if time.monotonic() - changed_at > 1800:
                        raise TimeoutError("No log progress for 30 minutes in owned experiment")
                    time.sleep(5)
            probe.stop_owned(self.child)
            self.child = None
            if code:
                raise RuntimeError(f"{method}/{stage} exited {code}; inspect {log}")
            base.verify_pins(self.pins)
            self.state["completed_stages"].append(f"{method}/{stage}")
            self.status(f"{method}/{stage}_exited", child_pid=None, child_returncode=0)
        finally:
            if self.child is not None:
                probe.stop_owned(self.child)
                self.child = None
            if child_session is not None and noise.session_members(child_session):
                raise RuntimeError("Owned workers are still live; retaining their replay backing files")
            if mmap_directory is not None:
                receipt = replay_mmap_receipt(mmap_directory, log)
                receipt["owned_worker_session_empty"] = True
                path = stage_path(method, "run", out=self.out) / f"replay_mmap_{stage}.json"
                base.write_json(path, receipt)
                remove_replay_mmap_directory(mmap_directory, self.out, method, stage)
                receipt["removed_after_workers_exited"] = True
                base.write_json(path, receipt)
                self.pins[str(path)] = base.file_identity(path)
            # native_environment generates only these short owned Ray paths.
            expected = Path(f"/dev/shm/mm-{os.getpid()}-e8-{method[0]}-{stage[0]}")
            if ray_path != expected or ray_path.is_symlink():
                raise RuntimeError("Unexpected Ray cleanup path; refusing deletion")
            if ray_path.exists():
                shutil.rmtree(ray_path)

    def stage_proof(self, method, stage):
        import yaml

        directory = stage_path(method, stage, out=self.out)
        cfg = yaml.safe_load((directory / "tensorboard/config.yaml").read_text())
        verify_config(cfg, method, stage, self.settings, out=self.out, beta=self.pbrs_beta, runtime=True)
        rendering = verify_render_receipts(self.receipt_dir(method, stage),
            self.audit["upstream_vector_sha256"], self.audit["initial_gpu_sample"],
            num_envs_per_rank=1 if stage == "eval" else 4,
            minimum_resets=1 if stage == "eval" else (2 if stage == "smoke" else 400),
            source_path=self.out / "upstream_vector_env.py")
        if stage == "eval":
            counts = base.scalar_series(directory, "eval/num_trajectories")
            rates = base.scalar_series(directory, "eval/success_once")
            if (counts != [150.] or len(rates) != 1 or not math.isfinite(rates[0])
                or not 0 <= rates[0] <= 1 or abs(rates[0] * 150 - round(rates[0] * 150)) > 1e-4):
                raise RuntimeError("Final evaluation must contain exactly 150 native binary outcomes")
            checkpoint = queue.checkpoint_path(method, out=self.out, task=TASK)
            return {"task": TASK, "method": method, "episodes": 150,
                    "successes": round(rates[0] * 150), "success_rate": round(rates[0] * 150) / 150,
                    "checkpoint": str(checkpoint), "metrics": str(directory / "metrics.log"),
                    "rendering": rendering, "model_load_evidence": noise.noise_load_evidence(
                        directory.with_suffix(".log").read_text(), checkpoint)}
        proof = {"passed": True, "rendering": rendering,
                 "checkpoint": queue.verify_checkpoint(method, smoke=stage == "smoke", out=self.out, task=TASK),
                 "reward_trace": queue.reward_trace_proof(directory, reward_mode="progress_pbrs",
                                                         pbrs_beta=self.pbrs_beta),
                 "model_load_evidence": noise.noise_load_evidence(directory.with_suffix(".log").read_text(), base.MODEL)}
        mmap_receipt_path = stage_path(method, "run", out=self.out) / f"replay_mmap_{stage}.json"
        mmap_proof = json.loads(mmap_receipt_path.read_text())
        if (not mmap_proof.get("passed") or not mmap_proof.get("owned_worker_session_empty")
            or not mmap_proof.get("removed_after_workers_exited")):
            raise RuntimeError("Actual file-backed replay allocation/cleanup was not verified")
        proof["replay_mmap"] = {"receipt_path": str(mmap_receipt_path), **mmap_proof}
        if method == "icon":
            proof["arm_routing"] = arm.verify_routing(directory, self.bank_evidence)
            proof["cache_health"] = self.cache_evidence(stage)
        if stage == "smoke":
            proof["metrics"] = {}
            for tag in ("train/sac/critic_loss", "train/sac/actor_loss", "train/actor/grad_norm",
                        "train/critic/grad_norm", "train/actor/noise_temporal_std",
                        "train/actor/entropy_per_noise_dim"):
                proof["metrics"][tag] = base.require_metric_series(base.scalar_series(directory, tag),
                    tag, count=2, positive=tag.endswith(("grad_norm", "temporal_std")))
            for tag, expected in (("env/num_trajectories", [8., 8.]),
                                  ("env/success_rate_ma100_count", [8., 16.]),
                                  ("train/actor/noise_event_dim", [640., 640.])):
                actual = base.scalar_series(directory, tag)
                if actual != expected:
                    raise RuntimeError(f"Unexpected eight-env smoke metric {tag}: {actual}")
                proof["metrics"][tag] = actual
            proof["fresh_training_resumes_smoke"] = False
        return proof

    def _run_method(self, method):
        directory = stage_path(method, "run", out=self.out)
        if self.phase == "smoke":
            directory.mkdir(parents=True, exist_ok=False)
        elif self.phase != "production" or method not in self.smoke_proofs:
            raise RuntimeError("Production requires this method's actual successful eight-env smoke")
        self.state["method"] = method
        self.state.pop("evaluation", None)
        if method == "icon" and self.phase == "smoke":
            # Two known successful training scenes exercise both arm routes;
            # fixed reset IDs deliberately repeat these scenes in smoke only.
            seeds = directory / "smoke_train_seeds.json"
            base.write_json(seeds, smoke_seed_payload(self.bank_evidence))
            self.pins[str(seeds)] = base.file_identity(seeds)
        self.start_service(method)
        if self.phase == "smoke":
            self.run_stage(method, "smoke")
            proof = self.stage_proof(method, "smoke")
            checkpoint = queue.checkpoint_path(method, smoke=True, out=self.out, task=TASK)
            if checkpoint.is_symlink() or not checkpoint.resolve().is_relative_to(self.out.resolve()):
                raise RuntimeError("Refusing to remove a smoke checkpoint outside this owned run")
            proof["discarded_smoke_checkpoint_bytes"] = sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file())
            proof_path = directory / "smoke_validation.json"
            base.write_json(proof_path, proof)
            shutil.rmtree(checkpoint)
            self.smoke_proofs[method] = proof
            self.pins[str(proof_path)] = base.file_identity(proof_path)
            self.status(f"{method}/smoke_complete", child_pid=None)
            return None
        self.run_stage(method, "train")
        base.write_json(directory / "checkpoint_validation.json", self.stage_proof(method, "train"))
        self.stop_owned_service()
        self.run_stage(method, "eval")
        result = self.stage_proof(method, "eval")
        base.write_json(directory / "evaluation.json", result)
        self.status(f"{method}/complete", evaluation=result, child_pid=None)
        return result

    def execute(self):
        if not self.out.is_dir():
            raise RuntimeError("Prepare a fresh dedicated output directory on the NVMe disk")
        self.gpu_lock = (ROOT / "outputs/.motus_gpu_experiment.lock").open("a")
        fcntl.flock(self.gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        super().execute()

    def main(self):
        try:
            return super().main()
        finally:
            # Keep the cooperative GPU lock until inherited child/service
            # cleanup and the destination lock have both completed.
            if self.gpu_lock is not None:
                self.gpu_lock.close()

    def _execute_locked(self):
        self.audit = self.preflight()
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.owns_run = True
        self.pins = self.audit["source_model_context_pins"]
        self.bank_evidence = self.audit["context_bank"]["evidence"]
        snapshot = self.out / "upstream_vector_env.py"
        with snapshot.open("xb") as handle:
            handle.write(probe.upstream_source())
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != self.audit["upstream_vector_sha256"]:
            raise RuntimeError("Official vector source changed while taking the pinned snapshot")
        self.pins[str(snapshot)] = base.file_identity(snapshot)
        base.write_json(self.run_dir / "experiment_manifest.json", self.audit)
        base.write_json(self.run_dir / "launch.json", {"pid": os.getpid(), "argv": sys.argv,
                        "created_at_utc": noise.utc_now(), "fresh_training": True,
                        "ordered_methods": list(METHODS), "episode_attempts_per_iteration": 32})
        (self.run_dir / "experiment.pid").write_text(str(os.getpid()) + "\n")
        self.status("preflight_passed", pinned_files=len(self.pins))
        results = []
        try:
            self.phase = "smoke"
            for method in METHODS:
                self.run_method(method)
            if set(self.smoke_proofs) != set(METHODS):
                raise RuntimeError("Both reward integrations must pass before production")
            self.status("all_smokes_passed", validated_methods=list(self.smoke_proofs), child_pid=None)
            if self.args.smoke_only:
                self.status("smoke_complete", child_pid=None)
                return
            self.phase = "production"
            for method in METHODS:
                result = self.run_method(method)
                results.append(result)
                base.write_json(self.run_dir / "completed_evaluations.json", {"task": TASK, "results": results})
            summary = {"task": TASK, "ordered_methods": list(METHODS), "reward_mode": "progress_pbrs",
                       "pbrs_beta": self.pbrs_beta, "icon_context_match_mode": "arm", "low_gpu_memory": True,
                       "total_training_envs": TRAIN_ENVS, "episode_attempts_per_iteration": 32,
                       "training_collections": 400, "evaluations": results}
            base.write_json(self.out / "summary.json", summary)
            self.status("complete", evaluations=results, child_pid=None)
        finally:
            self.stop_owned_service()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-config", "--config", dest="config", type=Path, default=CONTEXT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=OUT)
    parser.add_argument("--pbrs-beta", type=queue.validate_penalty_weight, default=0.3)
    parser.add_argument("--smoke-timeout-seconds", type=float, default=1800)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="Prove BOTH reward methods, without full training")
    args = parser.parse_args(argv)
    args.config, args.output_root = args.config.absolute(), args.output_root.absolute()
    if not math.isfinite(args.smoke_timeout_seconds) or not 60 <= args.smoke_timeout_seconds <= 3600:
        parser.error("smoke-timeout-seconds must be between 60 and 3600")
    return args


def main(argv=None):
    args = parse_args(argv)
    supervisor = EightEnvSupervisor(args)
    if args.check_only:
        audit = supervisor.preflight()
        print(json.dumps({k: v for k, v in audit.items() if k not in {
            "configurations", "source_model_context_pins", "collector_provenance"}}, indent=2, allow_nan=False))
        return 0
    return supervisor.main()


if __name__ == "__main__":
    raise SystemExit(main())
