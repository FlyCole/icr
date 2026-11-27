"""Configurable 32-attempt Motus PBRS queue: arm ICON, then Robometer.

This separate recipe preserves historical launchers. The selected 2/4/8-env
layout always collects 32 episode attempts per collection. Both methods prove
real SAC/reward integration, train fresh for the requested budget, then evaluate
their own final controller on 150 held-out scenes without reward inference.
"""

from __future__ import annotations

import argparse
import copy
import functools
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
SPEC = importlib.util.spec_from_file_location(
    "collection_queue_eight_env_helpers", ROOT / "scripts/run_motus_eight_env_queue.py"
)
eight = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = eight
SPEC.loader.exec_module(eight)
arm, probe, queue, objects = eight.arm, eight.probe, eight.queue, eight.objects
noise, base = eight.noise, eight.base
TASK, METHODS = eight.TASK, eight.METHODS
REQUEST_BATCH_SIZE = eight.REQUEST_BATCH_SIZE
CONTEXT_CONFIG, EXTENSION = eight.CONTEXT_CONFIG, eight.EXTENSION
stage_path, config_name = eight.stage_path, eight.config_name
prepare_replay_mmap_directory = eight.prepare_replay_mmap_directory
remove_replay_mmap_directory = eight.remove_replay_mmap_directory
replay_mmap_receipt = eight.replay_mmap_receipt
verify_render_receipts = eight.verify_render_receipts
OUT = ROOT / "outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_arm_context_200collections_lowmem"


def validate_layout(train_envs, iterations):
    if type(train_envs) is not int or train_envs not in (2, 4, 8):
        raise ValueError("train_envs must be 2, 4 or 8 across the same two workers")
    if type(iterations) is not int or iterations < 25:
        raise ValueError("iterations must be at least 25 to reach the unchanged SAC readiness")
    return 32 // train_envs


def checkpoint_path(method, *, out, iterations=200, smoke=False):
    validate_layout(2, iterations)
    return (stage_path(method, "smoke" if smoke else "train", out=out)
            / queue.experiment(method, task=TASK) / "checkpoints"
            / f"global_step_{2 if smoke else iterations}")


def expected_update_counts(cfg):
    """One batched replay trajectory arrives per collection on each of two ranks."""
    algorithm = cfg["algorithm"]
    first_critic = algorithm["replay_buffer"]["min_buffer_size"]
    first_actor = max(first_critic, algorithm["train_actor_steps"])
    rounds = algorithm["update_epoch"]
    ratio = algorithm["critic_actor_ratio"]
    update_step, actor_steps = 0, 0
    for collection in range(1, cfg["runner"]["max_steps"] + 1):
        if collection < first_critic:
            continue
        for _ in range(rounds):
            if collection >= first_actor and update_step % ratio == 0:
                actor_steps += 1
            update_step += 1
    return update_step, actor_steps


def stage_overrides(method, stage, settings, *, out, train_envs=8, iterations=200, beta=0.3):
    rounds = validate_layout(train_envs, iterations)
    # Compose through the historical helper, then replace only the explicit
    # budget/layout/final-path fields. Historical modules remain untouched.
    overrides = list(eight.stage_overrides(method, stage, settings, out=out, beta=beta))
    if stage == "eval":
        replacements = {"rollout.model.model_path": str(checkpoint_path(
            method, out=out, iterations=iterations))}
    else:
        replacements = {"env.train.total_num_envs": str(train_envs)}
        if stage == "train":
            replacements.update({"env.train.rollout_epoch": str(rounds),
                "runner.max_epochs": str(iterations), "runner.max_steps": str(iterations),
                "runner.save_interval": str(iterations)})
    overrides = [value for value in overrides if value.split("=", 1)[0] not in replacements]
    return tuple(overrides + [f"{key}={value}" for key, value in replacements.items()])


@functools.lru_cache(maxsize=16)
def _reference_configs(settings_json, out, beta):
    return eight.resolved_configs(json.loads(settings_json), out=Path(out), beta=beta)


def expected_config(method, stage, settings, *, out, train_envs=8, iterations=200, beta=0.3):
    rounds = validate_layout(train_envs, iterations)
    reference = _reference_configs(json.dumps(settings, sort_keys=True), str(out), beta)
    expected = copy.deepcopy(reference[method][stage])
    if stage == "eval":
        expected["rollout"]["model"]["model_path"] = str(checkpoint_path(
            method, out=out, iterations=iterations))
    else:
        expected["env"]["train"]["total_num_envs"] = train_envs
        if stage == "train":
            expected["env"]["train"]["rollout_epoch"] = rounds
            expected["runner"].update(max_epochs=iterations, max_steps=iterations,
                                       save_interval=iterations)
    return expected


def verify_config(cfg, method, stage, settings, *, out, train_envs=8, iterations=200,
                  beta=0.3, runtime=False):
    expected = expected_config(method, stage, settings, out=out, train_envs=train_envs,
                               iterations=iterations, beta=beta)
    changed = arm.differences(expected, cfg, runtime=runtime)
    if changed:
        raise RuntimeError("Collection queue differs from its matched PBRS contract: " + ", ".join(changed))
    return expected


def resolved_configs(settings, *, out, train_envs=8, iterations=200, beta=0.3):
    validate_layout(train_envs, iterations)
    configurations = {}
    for method in METHODS:
        configurations[method] = {}
        for stage in ("smoke", "train", "eval"):
            cfg = objects.compose_config(config_name(method, stage), stage_overrides(
                method, stage, settings, out=out, train_envs=train_envs, iterations=iterations, beta=beta))
            verify_config(cfg, method, stage, settings, out=out, train_envs=train_envs,
                          iterations=iterations, beta=beta)
            configurations[method][stage] = cfg
    return configurations


def smoke_seed_payload(evidence, train_envs):
    validate_layout(train_envs, 200)
    seeds = evidence["smoke_scene_seeds"]
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise RuntimeError("Need the distinct successful left/right training context scenes")
    return {TASK: {"success_seeds": seeds * (train_envs // len(seeds))}}


def minimum_initial_free_bytes(iterations):
    # Historical eight-env 400 recipe reserves 1100 GiB. At fixed 32 attempts,
    # replay bytes scale with collections, independent of concurrency.
    return (100 + math.ceil(1000 * iterations / 400)) * 1024**3


def verify_checkpoint(method, cfg, *, out, iterations=200, smoke=False):
    import torch

    torch.set_num_threads(1)
    checkpoint = checkpoint_path(
        method, smoke=smoke, out=out, iterations=iterations
    )
    critic_steps, actor_steps = expected_update_counts(cfg)
    full = checkpoint / "actor/model_state_dict/full_weights.pt"
    if not full.is_file() or full.stat().st_size < 1024**3:
        raise RuntimeError("Missing full noise20 inference checkpoint")
    states = []
    for rank in (0, 1):
        actor = checkpoint / "actor"
        files = [
            actor / f"dsrl_checkpoint/checkpoint_rank_{rank}.pt",
            actor / f"sac_components/training_state_rank_{rank}.pt",
            actor / f"sac_components/replay_buffer/rank_{rank}/metadata.json",
        ]
        if any(not path.is_file() or not path.stat().st_size for path in files):
            raise RuntimeError("Missing controller, optimizer or replay checkpoint")
        state = torch.load(files[0], map_location="cpu", weights_only=False, mmap=True)
        training = torch.load(files[1], map_location="cpu", weights_only=False)
        if (
            state.get("format") not in {"dsrl_compact_v1", "dsrl_compact_v2"}
            or training.get("update_step") != critic_steps
        ):
            raise RuntimeError("Unexpected checkpoint format or critic update count")
        heads = noise.verify_noise_heads(state)
        for optimizer, expected in zip(
            state["optimizers"], (actor_steps, critic_steps), strict=True
        ):
            entries = list(optimizer["state"].values())
            counters = [float(value["step"]) for value in entries if "step" in value]
            moments = [value["exp_avg"] for value in entries if "exp_avg" in value]
            if (
                not counters
                or any(value != expected for value in counters)
                or not moments
                or not all(torch.isfinite(value).all() for value in moments)
                or not any(torch.count_nonzero(value) for value in moments)
            ):
                raise RuntimeError(
                    "Optimizer lacks expected finite nonzero update evidence"
                )
        states.append(state)
    for group in ("model", "target_model"):
        if states[0][group].keys() != states[1][group].keys() or any(
            not torch.equal(value, states[1][group][key])
            for key, value in states[0][group].items()
        ):
            raise RuntimeError("Distributed controller replicas differ")
    return {
        "checkpoint": str(checkpoint),
        "critic_updates": critic_steps,
        "actor_updates": actor_steps,
        "controller_replicas_identical": True,
        "full_weights_and_replay_present": True,
        **heads,
    }


class CollectionSupervisor(eight.EightEnvSupervisor):
    def __init__(self, args):
        self.train_envs, self.iterations = args.train_envs, args.iterations
        self.rollout_rounds = validate_layout(self.train_envs, self.iterations)
        super().__init__(args)
        self.state.update(total_training_envs=self.train_envs, rollout_rounds=self.rollout_rounds,
                          training_collections=self.iterations,
                          total_training_attempts_per_method=32 * self.iterations)

    def status(self, stage, **details):
        if getattr(self, "low_gpu_memory", False) and not self.owns_run:
            self.state.update(stage=stage, updated_at_utc=noise.utc_now(), **details)
            return
        # The inherited cleanup owns self.server for either reward method.
        if getattr(self, "server_kind", None) == "robometer" and "owned_icon_pid" in details:
            details["owned_robometer_pid"] = details["owned_icon_pid"]
            details["owned_icon_pid"] = None
        noise.Supervisor.status(self, stage, **details)
        if getattr(self, "low_gpu_memory", False) and self.owns_run:
            token = (stage, self.state.get("global_step"))
            if token != self._progress_token:
                step = self.state.get("global_step")
                maximum = {"smoke": 2, "train": self.iterations, "eval": 1}.get(stage.rsplit("/", 1)[-1])
                suffix = f" | step {step}/{maximum}" if step is not None and maximum else ""
                with (self.out / "progress.log").open("a") as handle:
                    handle.write(f"[{noise.utc_now()}] {stage}{suffix}\n")
                self._progress_token = token
            log_path = self.state.get("log_path")
            if log_path and Path(log_path).is_file():
                active = self.out / "current.log"
                if not active.is_symlink() or os.readlink(active) != log_path:
                    temporary = self.out / f".current-{os.getpid()}.log"
                    temporary.unlink(missing_ok=True)
                    temporary.symlink_to(log_path)
                    temporary.replace(active)
        method = self.state.get("method")
        if (
            method
            and queue.stage_path(
                method,
                "run",
                out=self.out,
                task=self.task,
                penalty_weight=self.penalty_weight,
            ).is_dir()
        ):
            base.write_json(
                queue.stage_path(
                    method,
                    "run",
                    out=self.out,
                    task=self.task,
                    penalty_weight=self.penalty_weight,
                )
                / "experiment_status.json",
                self.state,
            )

    def preflight(self):
        queue.require_fresh(out=self.out, task=TASK, methods=METHODS)
        for name in ("upstream_vector_env.py", "gpu_memory_samples.jsonl", ".replay_mmap"):
            if (self.out / name).exists():
                raise RuntimeError(f"Destination already contains {name}")
        consumers = queue.deferred.source_consumers({"repo_root": str(ROOT),
                     "stage_root": str(ROOT / "outputs/staged_rollout_defaults_20261105/repo")})
        if consumers:
            raise RuntimeError("Other source-consuming experiments are active: " + json.dumps(consumers))
        configs = resolved_configs(self.settings, out=self.out, train_envs=self.train_envs, iterations=self.iterations, beta=self.pbrs_beta)
        storage = base.require_storage(out=self.out)
        available = shutil.disk_usage(self.out).free
        if available < minimum_initial_free_bytes(self.iterations):
            raise RuntimeError("Collection queue replay/checkpoints exceed the required initial free-space reserve")
        storage.update(initial_free_bytes=available,
                       collection_queue_minimum_initial_free_bytes=minimum_initial_free_bytes(self.iterations),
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
        for path in (Path(__file__), ROOT / "scripts/run_motus_eight_env_queue.py", EXTENSION, ROOT / "scripts/check_motus_four_envs.py",
                     ROOT / "scripts/train_motus_upstream_probe.py",
                     ROOT / "src/icl_reward/http.py", ROOT / "src/icl_reward/rlinf_reward.py",
                     ROOT / "src/icl_reward/replay_mmap.py"):
            pins[str(path)] = base.file_identity(path)
        base.verify_pins(pins)
        source = probe.upstream_source()
        return {"passed": True, "fresh_training": True, "task": TASK,
                "ordered_methods": list(METHODS), "reward_mode": "progress_pbrs",
                "pbrs_beta": self.pbrs_beta, "icon_context_match_mode": "arm",
                "training_collections": self.iterations, "total_training_envs": self.train_envs,
                "rollout_rounds": self.rollout_rounds, "episode_attempts_per_iteration": 32,
                "total_training_attempts_per_method": 32 * self.iterations, "final_evaluation_episodes": 150,
                "max_reward_request_batch_size": REQUEST_BATCH_SIZE,
                "low_gpu_memory": True, "configurations": configs,
                "context_bank": readiness, "collector_provenance": provenance,
                "cache_core": core, "storage": storage,
                "robometer": queue.offline_robometer_preflight(),
                "upstream_vector_commit": probe.UPSTREAM,
                "upstream_vector_sha256": hashlib.sha256(source).hexdigest(),
                "initial_gpu_sample": probe.gpu_sample(), "source_model_context_pins": pins}

    def run_stage(self, method, stage):
        base.verify_pins(self.pins)
        base.require_storage(out=self.out)
        if method == "robometer" and stage != "eval":
            base.verify_robometer(fingerprint_path=self.robometer_fingerprint)
        directory = stage_path(method, stage, out=self.out)
        receipt_dir = self.receipt_dir(method, stage)
        receipt_dir.mkdir(parents=True, exist_ok=False)
        environment = base.native_environment(f"c{self.train_envs}-{method[0]}-{stage[0]}")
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
                   *stage_overrides(method, stage, self.settings, out=self.out, train_envs=self.train_envs, iterations=self.iterations, beta=self.pbrs_beta)]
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
                        raise TimeoutError("Selected-layout reward/SAC smoke exceeded its bounded deadline")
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
            expected = Path(f"/dev/shm/mm-{os.getpid()}-c{self.train_envs}-{method[0]}-{stage[0]}")
            if ray_path != expected or ray_path.is_symlink():
                raise RuntimeError("Unexpected Ray cleanup path; refusing deletion")
            if ray_path.exists():
                shutil.rmtree(ray_path)

    def stage_proof(self, method, stage):
        import yaml

        directory = stage_path(method, stage, out=self.out)
        cfg = yaml.safe_load((directory / "tensorboard/config.yaml").read_text())
        verify_config(cfg, method, stage, self.settings, out=self.out, train_envs=self.train_envs, iterations=self.iterations, beta=self.pbrs_beta, runtime=True)
        rendering = verify_render_receipts(self.receipt_dir(method, stage),
            self.audit["upstream_vector_sha256"], self.audit["initial_gpu_sample"],
            num_envs_per_rank=1 if stage == "eval" else self.train_envs // 2,
            minimum_resets=1 if stage == "eval" else (2 if stage == "smoke" else self.iterations * self.rollout_rounds),
            source_path=self.out / "upstream_vector_env.py")
        if stage == "eval":
            counts = base.scalar_series(directory, "eval/num_trajectories")
            rates = base.scalar_series(directory, "eval/success_once")
            if (counts != [150.] or len(rates) != 1 or not math.isfinite(rates[0])
                or not 0 <= rates[0] <= 1 or abs(rates[0] * 150 - round(rates[0] * 150)) > 1e-4):
                raise RuntimeError("Final evaluation must contain exactly 150 native binary outcomes")
            checkpoint = checkpoint_path(method, out=self.out, iterations=self.iterations)
            return {"task": TASK, "method": method, "episodes": 150,
                    "successes": round(rates[0] * 150), "success_rate": round(rates[0] * 150) / 150,
                    "checkpoint": str(checkpoint), "metrics": str(directory / "metrics.log"),
                    "rendering": rendering, "model_load_evidence": noise.noise_load_evidence(
                        directory.with_suffix(".log").read_text(), checkpoint)}
        proof = {"passed": True, "rendering": rendering,
                 "checkpoint": verify_checkpoint(method, cfg, smoke=stage == "smoke", out=self.out, iterations=self.iterations),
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
            for tag, expected in (("env/num_trajectories", [float(self.train_envs)] * 2),
                                  ("env/success_rate_ma100_count", [float(self.train_envs), float(2 * self.train_envs)]),
                                  ("train/actor/noise_event_dim", [640., 640.])):
                actual = base.scalar_series(directory, tag)
                if actual != expected:
                    raise RuntimeError(f"Unexpected selected-layout smoke metric {tag}: {actual}")
                proof["metrics"][tag] = actual
            proof["fresh_training_resumes_smoke"] = False
        else:
            expected_attempts = [32.0] * self.iterations
            attempts = base.scalar_series(directory, "env/num_trajectories")
            if attempts != expected_attempts:
                raise RuntimeError("Training must log exactly 32 episode attempts for every collection")
            proof["training_collections"] = self.iterations
            proof["episode_attempts_per_collection"] = 32
            proof["total_episode_attempts"] = 32 * self.iterations
        return proof

    def _run_method(self, method):
        directory = stage_path(method, "run", out=self.out)
        if self.phase == "smoke":
            directory.mkdir(parents=True, exist_ok=False)
        elif self.phase != "production" or method not in self.smoke_proofs:
            raise RuntimeError("Production requires this method's actual successful selected-layout smoke")
        self.state["method"] = method
        self.state.pop("evaluation", None)
        if method == "icon" and self.phase == "smoke":
            # Two known successful training scenes exercise both arm routes;
            # fixed reset IDs deliberately repeat these scenes in smoke only.
            seeds = directory / "smoke_train_seeds.json"
            base.write_json(seeds, smoke_seed_payload(self.bank_evidence, self.train_envs))
            self.pins[str(seeds)] = base.file_identity(seeds)
        self.start_service(method)
        if self.phase == "smoke":
            self.run_stage(method, "smoke")
            proof = self.stage_proof(method, "smoke")
            checkpoint = checkpoint_path(method, smoke=True, out=self.out, iterations=self.iterations)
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
                       "total_training_envs": self.train_envs, "episode_attempts_per_iteration": 32,
                       "training_collections": self.iterations, "evaluations": results}
            base.write_json(self.out / "summary.json", summary)
            self.status("complete", evaluations=results, child_pid=None)
        finally:
            self.stop_owned_service()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-config", "--config", dest="config", type=Path, default=CONTEXT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=OUT)
    parser.add_argument("--train-envs", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--pbrs-beta", type=queue.validate_penalty_weight, default=0.3)
    parser.add_argument("--smoke-timeout-seconds", type=float, default=1800)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)
    args.config, args.output_root = args.config.absolute(), args.output_root.absolute()
    try:
        validate_layout(args.train_envs, args.iterations)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.smoke_timeout_seconds) or not 60 <= args.smoke_timeout_seconds <= 3600:
        parser.error("smoke-timeout-seconds must be between 60 and 3600")
    return args


def main(argv=None):
    args = parse_args(argv)
    supervisor = CollectionSupervisor(args)
    if args.check_only:
        audit = supervisor.preflight()
        print(json.dumps({k: v for k, v in audit.items() if k not in {
            "configurations", "source_model_context_pins", "collector_provenance"}}, indent=2, allow_nan=False))
        return 0
    return supervisor.main()


if __name__ == "__main__":
    raise SystemExit(main())
