"""Collect missing train-only arm references, then run matched ICON PBRS + eval.

--check-only is read-only and reports deferred collection for a missing bank.
The real run owns its collector, reward server, smoke, fresh training and final
150-scene native-success evaluation. SAC CPU offload stays enabled throughout.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "arm_context_queue", ROOT / "scripts/run_motus_click_bell_noise20_queue.py"
)
queue = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = queue
SPEC.loader.exec_module(queue)
noise, base, objects = queue.noise, queue.base, queue.context
collector = objects.collector
TASK = "move_can_pot"
CONFIG = "robotwin_move_can_pot_motus_pi05_dsrl_icon_noise20_progress_pbrs_arm_context"
CONTEXT_CONFIG = ROOT / "configs/icon_context_bank_move_can_pot_arm.yaml"
OUT = ROOT / "outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_arm_context_lowmem"


def stage_path(stage, *, out=OUT):
    return queue.stage_path("icon", stage, out=out, task=TASK)


def checkpoint_path(*, smoke=False, out=OUT):
    return queue.checkpoint_path("icon", smoke=smoke, out=out, task=TASK)


def read_settings(path):
    settings = collector.read_settings(path)
    server = settings.get("server", {})
    if (
        settings.get("task_name") != TASK or settings.get("match_mode") != "arm"
        or settings.get("object_keys") != ["left", "right"]
        or settings.get("max_actions") != 400
        or server.get("context_match_mode") != "arm"
        or server.get("context_kv_cache") is not True
        or server.get("server_url") != "127.0.0.1"
        or server.get("server_port") != 8002 or server.get("num_gpus") != 1
        or server.get("max_workers") != 1
        or server.get("context_kv_cache_max_entries") != 8
        or server.get("context_kv_cache_max_mib") != 1024
    ):
        raise ValueError("Arm context requires matched move_can_pot left/right, 400 actions, and cached GPU0 ICON")
    for key in ("model_path", "context_demo_bank_path"):
        value = Path(server[key]).expanduser()
        server[key] = str(value if value.is_absolute() else ROOT / value)
    if Path(server["context_demo_bank_path"]) != Path(settings["output"]) / "manifest.json":
        raise ValueError("Collector output and server bank path differ")
    if Path(server["model_path"]).resolve() != (ROOT / "checkpoints/ICON-4B-inference").resolve():
        raise ValueError("Arm comparison must retain the same ICON model")
    if (
        Path(settings["checkpoint"]).resolve() != base.MODEL.resolve()
        or Path(settings["norm_stats"]).resolve() != (base.MODEL / base.NORM_RELATIVE).resolve()
    ):
        raise ValueError("Arm context collection must retain the matched Motus checkpoint and normalization")
    return settings


def stage_overrides(stage, settings, *, out=OUT, beta=0.3):
    values = list(queue.stage_overrides(
        "icon", stage, out=out, task=TASK, low_gpu_memory=True,
        reward_mode="progress_pbrs", pbrs_beta=beta,
    ))
    if stage != "eval":
        values.append("reward.model.context_demo_bank_path=" + settings["server"]["context_demo_bank_path"])
    if stage == "smoke":
        values += [
            "env.train.seeds_path=" + str(stage_path("run", out=out) / "smoke_train_seeds.json"),
            "env.train.use_fixed_reset_state_ids=true",
        ]
    return tuple(values)


def differences(expected, actual, path="", *, runtime=False):
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = expected.keys() if runtime else expected.keys() | actual.keys()
        return [item for key in keys for item in differences(
            expected.get(key), actual.get(key), f"{path}.{key}", runtime=runtime
        )]
    return [] if expected == actual else [path]


def verify_config(cfg, stage, settings, *, out=OUT, beta=0.3, runtime=False):
    baseline = queue.resolved_configs(
        out=out, task=TASK, methods=("icon",), low_gpu_memory=True,
        reward_mode="progress_pbrs", pbrs_beta=beta,
    )["icon"][stage]
    expected = copy.deepcopy(baseline)
    for mode in ("eval",) if stage == "eval" else ("train", "eval"):
        expected["env"][mode]["context_match_mode"] = "arm"
    if stage != "eval":
        expected["reward"]["model"].update(
            context_match_mode="arm",
            context_demo_bank_path=settings["server"]["context_demo_bank_path"],
        )
    if stage == "smoke":
        expected["env"]["train"].update(
            seeds_path=str(stage_path("run", out=out) / "smoke_train_seeds.json"),
            use_fixed_reset_state_ids=True,
        )
    changed = differences(expected, cfg, runtime=runtime)
    if changed:
        raise RuntimeError("Arm config differs from matched fixed PBRS recipe: " + ", ".join(changed))
    return baseline


def resolved_configs(settings, *, out=OUT, beta=0.3):
    result, baseline = {}, {}
    for stage in ("smoke", "train", "eval"):
        result[stage] = objects.compose_config(
            CONFIG + ("_eval" if stage == "eval" else ""),
            stage_overrides(stage, settings, out=out, beta=beta),
        )
        baseline[stage] = verify_config(result[stage], stage, settings, out=out, beta=beta)
    return result, baseline


def validate_bank(settings):
    import yaml

    model = yaml.safe_load((Path(settings["server"]["model_path"]) / "config.yaml").read_text())
    bank = objects.demo_contract.ContextDemoBank.load(settings["server"]["context_demo_bank_path"], model)
    info = bank.info()
    if bank.task_name != TASK or info.get("match_mode") != "arm" or set(bank.demos) != {"left", "right"}:
        raise RuntimeError("Bank must contain exactly one successful left and right task reference")
    train = set(collector.helper.read_seed_split(
        Path(settings["train_seeds_path"]), Path(settings["eval_seeds_path"]), TASK,
    ))
    seeds = []
    for arm in ("left", "right"):
        metadata = bank.demos[arm].metadata
        x = metadata.get("initial_object_x")
        if (
            metadata.get("demonstration_arm") != arm
            or metadata.get("native_task_info", {}).get("{a}") != arm
            or not isinstance(x, (float, int)) or isinstance(x, bool) or not math.isfinite(x)
            or ("right" if x > 0 else "left") != arm
            or metadata.get("seed") not in train or metadata.get("actual_scene_seed") not in train
            or Path(metadata["policy_checkpoint"]).resolve() != Path(settings["checkpoint"]).resolve()
        ):
            raise RuntimeError(f"Arm demo lacks native/reset/train-only Motus provenance: {arm}")
        seeds.append(metadata["actual_scene_seed"])
    if len(set(seeds)) != 2:
        raise RuntimeError("Left and right references cannot share the same native scene seed")
    return {"bank": info, "smoke_scene_seeds": seeds,
            "conditioning": objects.demo_contract.conditioning_info(model)}


def bank_readiness(settings, provenance):
    output = Path(settings["output"])
    path = output / "manifest.json"
    if not path.exists():
        if output.exists() and any(p.name != ".bank.lock" for p in output.iterdir()):
            raise RuntimeError("Nonempty context output lacks an owned bank manifest")
        return {"complete": False, "deferred_collection": True, "missing": ["left", "right"]}
    recovered = collector.recover_bank(output, settings, provenance)
    if not json.loads(path.read_text()).get("complete"):
        return {"complete": False, "deferred_collection": True,
                "missing": sorted({"left", "right"} - set(recovered["demos"]))}
    return {"complete": True, "deferred_collection": False, "evidence": validate_bank(settings)}


def validate_health(health, settings, evidence, *, hits=False):
    if health.get("context_match_mode") != "arm" or health.get("service_protocol") != "icon-arm-context-v1":
        raise RuntimeError("Owned ICON service must use native arm-context routing")
    # Reuse exact model/bank/conditioning and bounded numerical-cache checks.
    normalized = copy.deepcopy(health)
    normalized.update(context_match_mode="object", service_protocol="icon-object-context-v1")
    return objects.validate_health(normalized, settings, evidence, hits=hits)


def verify_routing(directory, evidence):
    expected = {arm: item["frames_sha256"] for arm, item in evidence["bank"]["demos"].items()}
    seen = dict.fromkeys(expected, 0)
    for path in (directory / "video/train").glob("seed_*/*.json"):
        routes = {}
        for score in json.loads(path.read_text()).get("scores", []):
            if not score.get("valid"):
                continue
            key = score.get("context_object_key")
            if key not in expected or score.get("context_demo_sha256") != expected[key]:
                raise RuntimeError(f"Arm context route/demo SHA mismatch: {path}")
            env_id = score.get("env_id", score.get("env_index", 0))
            if score.get("episode_start"):
                routes[env_id] = key
                if not math.isfinite(float(score.get("previous_progress", float("nan")))):
                    raise RuntimeError("Arm smoke reset progress was not scored")
            if env_id in routes and routes[env_id] != key:
                raise RuntimeError("Arm context changed within an episode")
            routes[env_id] = key
            seen[key] += 1
    if not all(seen.values()):
        raise RuntimeError("Arm smoke/training must prove both left and right selected demo hashes")
    return {"passed": True, "chunks_per_arm": seen,
            "matching_fields": ["context_object_key", "context_demo_sha256"]}


def collect_pins(settings, core, config_path, evidence=None):
    pins = queue.collect_pins(None, core, task=TASK, methods=("icon",),
                              low_gpu_memory=True, reward_mode="progress_pbrs")
    paths = {Path(__file__), config_path}
    for suffix in ("", "_eval"):
        paths.update(base.config_dependencies(ROOT / "configs" / (CONFIG + suffix + ".yaml")))
    if evidence:
        paths.add(Path(settings["server"]["context_demo_bank_path"]))
        for demo in evidence["bank"]["demos"].values():
            frames = Path(demo["frames_path"])
            paths.update((frames, frames.with_name("metadata.json")))
    pins.update({str(path): base.file_identity(path) for path in sorted(paths)})
    return pins


class ArmContextSupervisor(queue.QueueSupervisor):
    def __init__(self, args):
        args.task, args.methods, args.low_gpu_memory = TASK, ("icon",), True
        args.reward_mode, args.penalty_weight = "progress_pbrs", queue.PENALTY_WEIGHT
        super().__init__(args)
        self.settings = read_settings(args.config)
        self.bank_evidence = None
        self.state["context_match_mode"] = "arm"

    def preflight(self):
        queue.require_fresh(out=self.out, task=TASK, methods=("icon",))
        configurations, baseline = resolved_configs(self.settings, out=self.out, beta=self.pbrs_beta)
        consumers = queue.deferred.source_consumers({
            "repo_root": str(ROOT), "stage_root": str(ROOT / "outputs/staged_rollout_defaults_20261105/repo"),
        })
        if consumers:
            raise RuntimeError("Other source-consuming jobs are active: " + json.dumps(consumers))
        storage = base.require_storage(out=self.out)
        base.require_port_free(8002)
        provenance = collector.preflight(self.settings, self.args.config)
        readiness = bank_readiness(self.settings, provenance)
        core = objects.require_cache_core()
        pins = collect_pins(self.settings, core, self.args.config, readiness.get("evidence"))
        base.verify_pins(pins)
        return {"passed": True, "fresh_training": True, "context_match_mode": "arm",
                "pbrs_beta": self.pbrs_beta, "low_gpu_memory": True,
                "configurations": configurations, "fixed_baseline_configurations": baseline,
                "matched_config_comparison_passed": True, "context_bank": readiness,
                "matched_config_differences": {
                    stage: [path.lstrip(".") for path in differences(baseline[stage], configurations[stage])]
                    for stage in configurations
                },
                "collector_provenance": provenance, "cache_core": core, "storage": storage,
                "source_model_context_pins": pins}

    def run_owned(self, command, stage, log, *, cwd, env):
        base.verify_pins(self.pins)
        base.require_storage(out=self.out)
        with log.open("x") as handle:
            self.child = noise.OwnedChild(subprocess.Popen(
                command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            ))
            self.status(stage, child_pid=self.child.pid, child_session=self.child.pid,
                        log_path=str(log), argv=command, global_step=0)
            while self.child.process.poll() is None:
                if self.server and self.server.process.poll() is not None:
                    raise RuntimeError("Owned ICON server exited while training")
                self.status(stage, **noise.log_progress(log))
                time.sleep(5)
            code = self.child.process.returncode
        self.child.stop()
        self.child = None
        if code:
            raise RuntimeError(f"{stage} exited {code}; inspect {log}")
        self.state["completed_stages"].append(stage)
        self.status(stage + "_exited", child_pid=None, child_returncode=0)

    def collect_contexts(self):
        command = [str(ROOT / "rlinf/bin/python"), "-u", str(ROOT / "scripts/collect_icon_context_bank.py"),
                   "--config", str(self.args.config)]
        if (Path(self.settings["output"]) / "manifest.json").exists():
            command.append("--resume")
        env = base.native_environment("arm-collect")
        env["CUDA_VISIBLE_DEVICES"] = "0"
        self.run_owned(command, "context_collection", self.run_dir / "context_collection.log",
                       cwd=ROOT, env=env)

    def start_icon(self):
        server = self.settings["server"]
        base.require_port_free(8002)
        self.server_kind = "icon"
        command = [str(ROOT / ".venv-icon/bin/python"), "-u", "-m", "robometer.evals.eval_server",
                   "context_demo_path=null"] + [
            f"{key}={str(value).lower() if isinstance(value, bool) else value}"
            for key, value in server.items()
        ]
        with (stage_path("run", out=self.out) / "icon_service.log").open("x") as handle:
            self.server = noise.OwnedChild(subprocess.Popen(
                command, cwd=ROOT / "third_party/robometer_v2", env=base.server_environment(),
                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            ))
        self.status("icon_service_loading", owned_icon_pid=self.server.pid, owned_icon_port=8002)
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            if self.server.process.poll() is not None:
                raise RuntimeError("Owned arm-context ICON server exited while loading")
            try:
                health = base.http_json("http://127.0.0.1:8002/health", timeout=3)
            except (OSError, urllib.error.URLError, json.JSONDecodeError):
                time.sleep(2)
                continue
            validate_health(health, self.settings, self.bank_evidence)
            base.write_json(stage_path("run", out=self.out) / "icon_service_identity.json", health)
            return
        raise RuntimeError("Owned arm-context ICON server did not become healthy")

    def cache_evidence(self, stage):
        health = base.http_json("http://127.0.0.1:8002/health")
        validate_health(health, self.settings, self.bank_evidence, hits=True)
        base.write_json(stage_path("run", out=self.out) / f"icon_cache_after_{stage}.json", health)
        return health

    def run_stage(self, method, stage):
        assert method == "icon"
        command = [str(ROOT / "rlinf/bin/python"), "-u",
                   "evaluations/eval_embodied_agent.py" if stage == "eval" else "examples/embodiment/train_embodied_agent.py",
                   "--config-path", str(ROOT / "configs"), "--config-name",
                   CONFIG + ("_eval" if stage == "eval" else ""),
                   *stage_overrides(stage, self.settings, out=self.out, beta=self.pbrs_beta)]
        self.run_owned(command, f"icon/{stage}", stage_path(stage, out=self.out).with_suffix(".log"),
                       cwd=ROOT / "third_party/rlinf", env=base.native_environment("arm-" + stage[0]))

    def stage_proof(self, stage):
        import yaml

        directory = stage_path(stage, out=self.out)
        verify_config(yaml.safe_load((directory / "tensorboard/config.yaml").read_text()),
                      stage, self.settings, out=self.out, beta=self.pbrs_beta, runtime=True)
        if stage == "eval":
            counts, rates = (base.scalar_series(directory, tag) for tag in ("eval/num_trajectories", "eval/success_once"))
            if counts != [150.0] or len(rates) != 1 or not math.isfinite(rates[0]) or not 0 <= rates[0] <= 1:
                raise RuntimeError("Final evaluation must contain 150 native outcomes")
            successes = round(rates[0] * 150)
            if abs(rates[0] - successes / 150) > 1e-6:
                raise RuntimeError("Evaluation rate must match binary native outcomes")
            return {"task": TASK, "method": "icon", "context_match_mode": "arm", "episodes": 150,
                    "successes": successes, "success_rate": successes / 150,
                    "checkpoint": str(checkpoint_path(out=self.out)), "metrics": str(directory / "metrics.log"),
                    "model_load_evidence": noise.noise_load_evidence(directory.with_suffix(".log").read_text(), checkpoint_path(out=self.out))}
        proof = queue.verify_checkpoint("icon", smoke=stage == "smoke", out=self.out, task=TASK)
        proof["arm_routing"] = verify_routing(directory, self.bank_evidence)
        proof["reward_trace"] = queue.reward_trace_proof(directory, reward_mode="progress_pbrs", pbrs_beta=self.pbrs_beta)
        proof["cache_health"] = self.cache_evidence(stage)
        if stage == "smoke":
            proof["metrics"] = {}
            for tag in ("train/sac/critic_loss", "train/sac/actor_loss", "train/actor/grad_norm", "train/critic/grad_norm"):
                proof["metrics"][tag] = base.require_metric_series(
                    base.scalar_series(directory, tag), tag, count=2, positive=tag.endswith("grad_norm"),
                )
            for tag, expected in (("env/num_trajectories", [2., 2.]), ("train/actor/noise_event_dim", [640., 640.])):
                if base.scalar_series(directory, tag) != expected:
                    raise RuntimeError(f"Unexpected arm smoke metric: {tag}")
            proof["fresh_training_resumes_smoke"] = False
        return proof

    def _execute_locked(self):
        try:
            return self._execute_locked_inner()
        finally:
            if self.owns_run:
                self.stop_owned_service()

    def _execute_locked_inner(self):
        audit = self.preflight()
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.owns_run = True
        self.pins = audit["source_model_context_pins"]
        self.state["method"] = "icon"
        directory = stage_path("run", out=self.out)
        directory.mkdir(parents=True, exist_ok=False)
        base.write_json(self.run_dir / "launch.json", {"pid": os.getpid(), "argv": sys.argv,
                        "created_at_utc": noise.utc_now(), "fresh_training": True,
                        "context_match_mode": "arm", "pbrs_beta": self.pbrs_beta, "low_gpu_memory": True})
        (self.run_dir / "experiment.pid").write_text(str(os.getpid()) + "\n")
        baseline_path = self.run_dir / "baseline_fixed_train_config.json"
        base.write_json(baseline_path, audit["fixed_baseline_configurations"]["train"])
        self.pins[str(baseline_path)] = base.file_identity(baseline_path)
        base.write_json(self.run_dir / "experiment_manifest.json", audit)
        self.status("preflight_passed", pinned_files=len(self.pins))
        if not audit["context_bank"]["complete"]:
            self.collect_contexts()
        base.verify_pins(self.pins)
        self.bank_evidence = validate_bank(self.settings)
        self.pins.update(collect_pins(self.settings, audit["cache_core"], self.args.config, self.bank_evidence))
        smoke_seeds = directory / "smoke_train_seeds.json"
        base.write_json(smoke_seeds, {TASK: {"success_seeds": self.bank_evidence["smoke_scene_seeds"]}})
        self.pins[str(smoke_seeds)] = base.file_identity(smoke_seeds)
        audit["context_bank"] = {"complete": True, "deferred_collection": False, "evidence": self.bank_evidence}
        base.write_json(self.run_dir / "experiment_manifest.json", audit)
        self.start_icon()
        self.run_stage("icon", "smoke")
        proof = self.stage_proof("smoke")
        smoke_full = checkpoint_path(smoke=True, out=self.out) / "actor/model_state_dict/full_weights.pt"
        proof["removed_smoke_full_weights_bytes"] = smoke_full.stat().st_size
        base.write_json(directory / "smoke_validation.json", proof)
        smoke_full.unlink()
        if self.args.smoke_only:
            self.stop_owned_service()
            self.status("smoke_complete", child_pid=None)
            return
        self.run_stage("icon", "train")
        base.write_json(directory / "checkpoint_validation.json", self.stage_proof("train"))
        self.stop_owned_service()
        self.run_stage("icon", "eval")
        result = self.stage_proof("eval")
        base.write_json(directory / "evaluation.json", result)
        base.write_json(self.out / "summary.json", {"task": TASK, "context_match_mode": "arm",
                        "reward_mode": "progress_pbrs", "pbrs_beta": self.pbrs_beta,
                        "low_gpu_memory": True, "ordered_methods": ["icon"], "evaluations": [result]})
        self.status("complete", evaluations=[result], child_pid=None, owned_icon_pid=None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-config", "--config", dest="config", type=Path, default=CONTEXT_CONFIG)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--pbrs-beta", type=queue.validate_penalty_weight, default=0.3)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)
    args.config = args.config.absolute()
    if args.output_root is None:
        args.output_root = ROOT / (
            f"outputs/motus_noise20_move_can_pot_progress_pbrs_beta{queue.penalty_tag(args.pbrs_beta)}_arm_context_lowmem"
        )
    return args


def main(argv=None):
    args = parse_args(argv)
    supervisor = ArmContextSupervisor(args)
    if args.check_only:
        audit = supervisor.preflight()
        print(json.dumps({key: value for key, value in audit.items() if key not in {
            "configurations", "fixed_baseline_configurations", "source_model_context_pins", "collector_provenance",
        }}, indent=2))
        return 0
    return supervisor.main()


if __name__ == "__main__":
    raise SystemExit(main())
