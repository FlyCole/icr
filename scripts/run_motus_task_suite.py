"""Ordered Motus / sparse SAC / context ICON PBRS / Robometer PBRS experiments.

Each collection always attempts eight episodes and performs the historical
20-critic/10-actor SAC schedule. A bounded, matched layout benchmark selects
2x4, 4x2 or 8x1 collection before fresh task training begins.
"""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("task_suite_collection_helpers", ROOT / "scripts/run_motus_collection_queue.py")
legacy = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = legacy
SPEC.loader.exec_module(legacy)
base, noise, probe, objects, queue = legacy.base, legacy.noise, legacy.probe, legacy.objects, legacy.queue
GIB = 1024**3
DEFAULT_TASKS = ("move_can_pot", "shake_bottle", "place_a2b_right", "shake_bottle_horizontally", "handover_mic", "click_alarmclock", "open_microwave", "dump_bin_bigbin", "turn_switch", "scan_object")
METHODS = ("motus", "simulator", "icon", "robometer")
BASE_CONFIGS = {
    "motus": "robotwin_move_can_pot_motus_pi05_sft_eval",
    "simulator": "robotwin_move_can_pot_motus_pi05_dsrl_simulator_noise20",
    "icon": "robotwin_move_can_pot_motus_pi05_dsrl_icon_noise20_progress_pbrs_arm_context",
    "robometer": "robotwin_move_can_pot_motus_pi05_dsrl_robometer_noise20_progress_pbrs",
}
OLD_CAN_BANK = ROOT / "data/context_demos/motus/move_can_pot/arm_bank/manifest.json"


def performance_options(overlap_env_bootstrap=False, reward_replicas=1):
    """Explicit execution options, independent of the learning recipe."""
    if type(overlap_env_bootstrap) is not bool or type(reward_replicas) is not int or reward_replicas not in (1, 2):
        raise ValueError("Need a boolean bootstrap overlap and one or two reward replicas")
    return {"overlap_env_bootstrap": overlap_env_bootstrap, "reward_replicas": reward_replicas}


def frozen_performance_options(recipe):
    options = recipe.get("performance_options", {})
    if not isinstance(options, dict) or set(options) - {"overlap_env_bootstrap", "reward_replicas"}:
        raise RuntimeError("Unknown prepared execution options")
    return performance_options(**options)


def canonical_task(task):
    return "turn_switch" if task == "trun_switch" else task


def native_caps():
    import yaml

    return yaml.safe_load((ROOT / "third_party/robotwin/task_config/_eval_step_limit.yml").read_text())


def task_directory(out, task, tasks=DEFAULT_TASKS):
    return Path(out) / "tasks" / f"{list(tasks).index(task) + 1:02d}_{task}"


def stage_directory(out, task, method, stage, tasks=DEFAULT_TASKS):
    return task_directory(out, task, tasks) / method / stage


def checkpoint_path(directory, task, method, iterations):
    return Path(directory) / f"motus_{task}_{method}" / "checkpoints" / f"global_step_{iterations}"


def context_manifest(out, task):
    return OLD_CAN_BANK if task == "move_can_pot" else Path(out) / "inputs" / "contexts" / task / "manifest.json"


def seed_files(out):
    return Path(out) / "inputs" / "seeds" / "train.json", Path(out) / "inputs" / "seeds" / "eval.json"


def validated_eval_file(out, task):
    return Path(out) / "inputs" / "seeds" / "validated" / f"{task}.json"


def context_module():
    name = "task_suite_context_validation"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/collect_icon_suite_context.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def choose_layout(results):
    if {row["envs"] for row in results} != {2, 4, 8} or len(results) != 3:
        raise RuntimeError("Need all three successful collection layouts")
    key = "poststartup_iteration_seconds_excluding_save"
    if any(not math.isfinite(row[key]) or row[key] <= 0 for row in results):
        raise RuntimeError("Layout timings must be finite positive durations")
    fastest = min(results, key=lambda row: row[key])
    near = [row for row in results if row[key] <= fastest[key] * 1.05]
    return min(near, key=lambda row: row["envs"])


def validate_icon_service(health, task, manifest, pid, *, replicas=1):
    import psutil

    manifest = Path(manifest)
    bank = health.get("context_demo_bank") or {}
    expected = json.loads(manifest.read_text())
    if (health.get("context_match_mode") != "arm" or health.get("service_protocol") != "icon-arm-context-v1"
        or bank.get("task_name") != task or bank.get("manifest_sha256") != base.file_identity(manifest)["sha256"]
        or set(bank.get("demos", {})) != set(expected["demos"])):
        raise RuntimeError("ICON model/context bank identity differs")
    for arm, demo in expected["demos"].items():
        requested = Path(demo["demo_path"]).expanduser()
        if not requested.is_absolute():
            requested = manifest.parent / requested
        frames_path = requested / "frames.npy" if requested.is_dir() else requested
        metadata_sha256 = base.file_identity(frames_path.with_name("metadata.json"))["sha256"]
        if "metadata_sha256" in demo and demo["metadata_sha256"] != metadata_sha256:
            raise RuntimeError("ICON declared metadata digest differs from the local demonstration")
        expected_demo = dict(demo, metadata_sha256=metadata_sha256)
        loaded = bank["demos"][arm]
        if any(loaded.get(key) != expected_demo[key] for key in ("frames_sha256", "metadata_sha256")):
            raise RuntimeError("ICON loaded different demonstration pixels or metadata")
        normalized = dict(health, service_protocol="icon-fixed-context-v1", context_demo=loaded)
        base.validate_icon_health(normalized, task, expected_demo)
    cache = health.get("context_kv_cache") or {}
    if cache.get("enabled") is not True or cache.get("implementation") != "qwen3-vl-fixed-context-kv-v1":
        raise RuntimeError("ICON context KV cache is disabled or has an unexpected implementation")
    caches = cache.get("replicas") or {}
    if (set(map(str, caches)) != {str(index) for index in range(replicas)}
        or any(entry.get("enabled") is not True or entry.get("implementation") != cache["implementation"]
               for entry in caches.values())):
        raise RuntimeError("ICON context KV cache is not ready on every requested replica")
    connections = psutil.Process(pid).net_connections(kind="inet")
    if not any(c.status == psutil.CONN_LISTEN and c.laddr.port == 8002 for c in connections):
        raise RuntimeError("ICON listening socket does not belong to the owned server")


def validate_reward_pool(health, pool, pid, port, replicas):
    """Verify loaded idle models and ownership, rather than just a CLI request."""
    import psutil

    expected_ids = {str(index) for index in range(replicas)}
    stats = pool.get("gpu_stats") or {}
    if (health.get("status") != "healthy" or health.get("total_gpus") != replicas
        or health.get("available_gpus") != replicas or pool.get("total_gpus") != replicas
        or pool.get("available_gpus") != replicas or pool.get("pool_size") != replicas
        or pool.get("max_workers") != replicas or set(map(str, stats)) != expected_ids
        or any(value.get("status") != "ready" for value in stats.values())):
        raise RuntimeError("Owned reward service did not load the requested ready replicas")
    connections = psutil.Process(pid).net_connections(kind="inet")
    if not any(c.status == psutil.CONN_LISTEN and c.laddr.port == port for c in connections):
        raise RuntimeError("Reward listening socket does not belong to the owned server")


def reward_server_launch(method, manifest, directory, *, replicas=1):
    """Build child-local GPU visibility; never mutate the parent environment."""
    performance_options(reward_replicas=replicas)
    if method not in {"icon", "robometer"}:
        raise ValueError("Only ICON and Robometer have reward services")
    common = [f"num_gpus={replicas}", f"max_workers={replicas}", "server_url=127.0.0.1"]
    env = base.server_environment()
    if replicas == 2:
        env["CUDA_VISIBLE_DEVICES"] = "0,1"
    fingerprint = None
    if method == "icon":
        command = [str(ROOT / ".venv-icon/bin/python"), "-u", "-m", "robometer.evals.eval_server",
                   "model_path=" + str(ROOT / "checkpoints/ICON-4B-inference"), "context_demo_path=null",
                   "context_match_mode=arm", "context_demo_bank_path=" + str(manifest),
                   "context_kv_cache=true", "context_kv_cache_max_entries=8", "context_kv_cache_max_mib=1024",
                   *common, "batch_size=4", "server_port=8002"]
        cwd = ROOT / "third_party/robometer_v2"
    else:
        fingerprint = Path(directory) / "robometer_fingerprint.json"
        command = [str(ROOT / "robometer/bin/python"), "-u", str(ROOT / "scripts/serve_robometer_verified.py"),
                   "--fingerprint", str(fingerprint), "model_path=" + str(ROOT / "checkpoints/Robometer-4B-inference"),
                   *common, "server_port=8000"]
        cwd = ROOT / "third_party/robometer"
        env["PYTHONPATH"] = str(cwd)
    return command, cwd, env, fingerprint


def context_route_proof(directory, manifest):
    demos = json.loads(Path(manifest).read_text())["demos"]
    counts = {key: 0 for key in demos}
    for path in (Path(directory) / "video/train").glob("seed_*/*.json"):
        for score in json.loads(path.read_text()).get("scores", []):
            if not score.get("valid"):
                continue
            key = score.get("context_object_key")
            if key not in demos or score.get("context_demo_sha256") != demos[key]["frames_sha256"]:
                raise RuntimeError("Recorded ICON route does not match the context bank")
            counts[key] += 1
    if not any(counts.values()):
        raise RuntimeError("No actual ICON context selection was recorded")
    return {"passed": True, "scored_chunks_per_arm": counts, "all_observed_routes_match_demo_hash": True}


def prepare_seed_tables(tasks):
    """Freeze disjoint task streams; mark generated candidates honestly."""
    directory = ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seeds"
    known_train = json.loads((directory / "train_seeds.json").read_text())
    known_eval = json.loads((directory / "eval_seeds.json").read_text())
    train, evaluation, provenance = {}, {}, {}
    for task in tasks:
        if task in known_train and task in known_eval:
            t = list(known_train[task]["success_seeds"])
            e = list(known_eval[task]["success_seeds"][:150])
            source = "upstream_planner_filtered"
        else:
            # The JSON key is required by RLInf; generated scenes are not
            # represented as motion-planner-validated successful episodes.
            key = int.from_bytes(hashlib.sha256(task.encode()).digest()[:4], "big")
            t = list(range(10000 + key % 150000, 11000 + key % 150000))
            e = [100_000_000 + (key % 100000) * 1000 + index for index in range(150)]
            source = "deterministic_unfiltered_scene_candidates"
        if len(t) != 1000 or len(e) != 150 or len(set(t)) != 1000 or len(set(e)) != 150 or set(t) & set(e):
            raise RuntimeError(f"Expected 1000 unique train / 150 unique held-out IDs for {task}")
        train[task] = {"task_name": task, "success_seeds": t}
        evaluation[task] = {"task_name": task, "success_seeds": e}
        provenance[task] = {"source": source, "train_count": len(t), "held_out_count": len(e), "train_eval_disjoint": True,
                            "json_key_note": "success_seeds is an RLInf API field; see source for validation provenance"}
    return train, evaluation, provenance


_TEMPLATES = {}


def template(method, evaluation):
    key = method, evaluation
    if key not in _TEMPLATES:
        name = BASE_CONFIGS[method] + ("_eval" if evaluation and method != "motus" else "")
        _TEMPLATES[key] = objects.compose_config(name, [])
    return copy.deepcopy(_TEMPLATES[key])


def make_config(out, task, method, stage, *, envs=2, iterations=400, cap=None, tasks=DEFAULT_TASKS, directory=None,
                overlap_env_bootstrap=False, reward_replicas=1):
    performance_options(overlap_env_bootstrap, reward_replicas)
    if method not in METHODS or stage not in {"train", "smoke", "eval", "benchmark"}:
        raise ValueError("Unknown method/stage")
    if envs not in (2, 4, 8) or iterations < 25:
        raise ValueError("Need envs 2/4/8 and at least 25 production collections")
    evaluation = stage == "eval"
    if method == "motus" and not evaluation:
        raise ValueError("Original Motus is evaluation-only")
    cap = native_caps()[task] if cap is None else cap
    if cap % 20 or cap < 20:
        raise ValueError("Action cap must be divisible by the executed chunk of 20")
    cfg = template(method, evaluation)
    directory = Path(directory or stage_directory(out, task, method, stage, tasks))
    cfg["runner"]["logger"].update(log_path=str(directory), experiment_name=f"motus_{task}_{method}")
    cfg["runner"].update(resume_dir=None, ckpt_path=None)
    train_seeds, eval_seeds = seed_files(out)
    for mode, env in cfg["env"].items():
        if mode not in {"train", "eval"}:
            continue
        env.update(max_episode_steps=cap, max_steps_per_rollout_epoch=cap,
                   seeds_path=str(validated_eval_file(out, task) if mode == "eval" else train_seeds),
                   context_match_mode="arm" if method == "icon" else "fixed")
        env["task_config"].update(task_name=task, step_lim=cap, single_thread_render=False,
                                  wrist_camera_capture="chunk_end", render_shader="default", render_denoiser="none")
        env.setdefault("video_cfg", {}).update(max_videos=8)
        env["video_cfg"]["video_base_dir"] = str(directory / "video" / mode)
    if evaluation:
        cfg["env"]["eval"].update(total_num_envs=2, rollout_epoch=75)
        cfg["reward"] = {"use_reward_model": False}
        if method != "motus":
            train = stage_directory(out, task, method, "train", tasks)
            cfg["rollout"]["model"]["model_path"] = str(checkpoint_path(train, task, method, iterations))
        return cfg
    short = stage in {"smoke", "benchmark"}
    steps = 2 if short else iterations
    cfg["runner"].update(max_epochs=steps, max_steps=steps, save_interval=steps, val_check_interval=-1)
    if overlap_env_bootstrap:
        if cfg["env"]["train"].get("enable_offload", False):
            raise ValueError("Bootstrap overlap requires environment offloading disabled")
        cfg["runner"]["overlap_env_bootstrap"] = True
    cfg["env"]["train"].update(total_num_envs=envs, rollout_epoch=8 // envs)
    cfg["actor"].update(enable_offload=True, save_replay_buffer=False)
    cfg["algorithm"].update(update_epoch=20, critic_actor_ratio=2, train_actor_steps=1 if short else 25)
    cfg["algorithm"]["replay_buffer"]["min_buffer_size"] = 1 if short else 25
    if method == "simulator":
        cfg["reward"] = {"use_reward_model": False, "env_reward_weight": 1.0, "reward_weight": 0.0}
    else:
        cfg["reward"]["model"].update(reward_mode="progress_pbrs", pbrs_beta=0.3, max_request_batch_size=2)
        if reward_replicas == 2:
            cfg["reward"]["model"]["max_concurrent_requests"] = 2
        if method == "icon":
            cfg["reward"]["model"].update(context_match_mode="arm", context_demo_bank_path=str(context_manifest(out, task)))
    return cfg


def validate_config(cfg, task, method, stage, *, envs, iterations, cap, overlap_env_bootstrap=False, reward_replicas=1):
    performance_options(overlap_env_bootstrap, reward_replicas)
    evaluation = stage == "eval"
    mode = "eval" if evaluation else "train"
    env = cfg["env"][mode]
    assert env["task_config"]["task_name"] == task
    assert env["max_episode_steps"] == env["max_steps_per_rollout_epoch"] == env["task_config"]["step_lim"] == cap
    model = cfg["rollout"]["model"]
    assert model["num_action_chunks"] == 20 and model["openpi"]["action_horizon"] == 32
    if evaluation:
        assert env["total_num_envs"] * env["rollout_epoch"] == 150
        assert cfg["reward"] == {"use_reward_model": False}
        assert not cfg["runner"].get("overlap_env_bootstrap", False)
        assert model["openpi"]["task"] == ("eval" if method == "motus" else "dsrl")
    else:
        assert cfg["runner"].get("overlap_env_bootstrap", False) is overlap_env_bootstrap
        if overlap_env_bootstrap:
            assert not env.get("enable_offload", False)
        assert env["total_num_envs"] * env["rollout_epoch"] == 8
        assert env["total_num_envs"] == envs
        assert cfg["actor"]["global_batch_size"] == 128 and cfg["actor"]["micro_batch_size"] == 64
        assert cfg["actor"]["save_replay_buffer"] is False
        assert cfg["algorithm"]["update_epoch"] == 20 and cfg["algorithm"]["critic_actor_ratio"] == 2
        assert cfg["algorithm"]["replay_buffer"]["filter_terminal_padding"] is True
        assert model["openpi"]["dsrl_noise_action_chunk_size"] == 20
        assert cfg["runner"]["max_steps"] == (iterations if stage == "train" else 2)
        if method != "simulator":
            assert cfg["reward"]["model"]["reward_mode"] == "progress_pbrs"
            assert cfg["reward"]["model"]["pbrs_beta"] == 0.3
            assert cfg["reward"]["model"]["max_request_batch_size"] == 2
            concurrency = cfg["reward"]["model"].get("max_concurrent_requests", 1)
            assert type(concurrency) is int and concurrency == reward_replicas


def config_path(out, task, method, stage, envs=None):
    suffix = f"_env{envs}" if envs else ""
    return Path(out) / "configurations" / task / f"{method}_{stage}{suffix}.yaml"


def prepare(out, tasks=DEFAULT_TASKS, iterations=400, *, overlap_env_bootstrap=False, reward_replicas=1):
    import yaml

    out = Path(out)
    options = performance_options(overlap_env_bootstrap, reward_replicas)
    manifest_path = out / "prepared_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["tasks"] != list(tasks) or old["iterations"] != iterations or frozen_performance_options(old) != options:
            raise RuntimeError("Prepared recipe differs; use a fresh experiment folder")
        return old
    out.mkdir(parents=True, exist_ok=True)
    train, evaluation, provenance = prepare_seed_tables(tasks)
    tp, ep = seed_files(out)
    tp.parent.mkdir(parents=True, exist_ok=True)
    base.write_json(tp, train)
    base.write_json(ep, evaluation)
    caps = native_caps()
    recipe = {"schema": 1, "created_at_utc": noise.utc_now(), "tasks": list(tasks), "methods": list(METHODS),
              "iterations": iterations, "attempts_per_iteration": 8, "critic_updates": 20, "actor_updates": 10,
              "replay_readiness_collections": 25, "pbrs_beta": 0.3, "action_chunk": 20, "noise_shape": [20, 32],
              "native_action_caps": {task: caps[task] for task in tasks}, "seed_provenance": provenance,
              "suite_instruction_metadata_fix": True, "checkpoint_replay_saved": False,
              "training_resume_supported": False, "stage_resume_supported": True,
              "performance_options": options,
              "historical_results_reused": False, "baseline": "original Motus with native Gaussian flow noise"}
    paths = []
    for task in tasks:
        for method in METHODS:
            variants = [("eval", None)] if method == "motus" else [(stage, envs) for stage in ("smoke", "train") for envs in (2, 4, 8)] + [("eval", None)]
            for stage, envs in variants:
                cfg = make_config(out, task, method, stage, envs=envs or 2, iterations=iterations, cap=caps[task], tasks=tasks, **options)
                validate_config(cfg, task, method, stage, envs=envs or 2, iterations=iterations, cap=caps[task], **options)
                path = config_path(out, task, method, stage, envs)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                paths.append(str(path))
    recipe["configuration_files"] = paths
    base.write_json(manifest_path, recipe)
    return recipe


def collect_source_pins(out):
    pins = {}
    for directory in ("src/icl_reward", "scripts", "configs", "third_party/rlinf/rlinf", "third_party/robotwin/envs", "third_party/robotwin/description",
                      "third_party/robometer/robometer", "third_party/robometer_v2/robometer"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".json"}:
                pins[str(path)] = base.file_identity(path)
    for path in (Path(out) / "configurations").rglob("*.yaml"):
        pins[str(path)] = base.file_identity(path)
    for path in seed_files(out):
        pins[str(path)] = base.file_identity(path)
    for path in (Path(out) / "prepared_manifest.json", ROOT / "third_party/robotwin/task_config/_eval_step_limit.yml"):
        pins[str(path)] = base.file_identity(path)
    for directory in (base.MODEL, ROOT / "checkpoints/ICON-4B-inference", ROOT / "checkpoints/Robometer-4B-inference"):
        for path in directory.rglob("*"):
            if path.is_file():
                pins[str(path)] = base.file_identity(path, hash_contents=path.stat().st_size < 16 * 1024**2)
    return pins


def storage_estimate(out, recipe, execution_plan=None):
    free = shutil.disk_usage(Path(out).resolve()).free
    pending_tasks = []
    methods = 0
    plan = execution_plan if execution_plan is not None else ((task, METHODS) for task in recipe["tasks"])
    for task, planned_methods in plan:
        pending = sum(not (stage_directory(out, task, method, "train", recipe["tasks"]) / "completed.json").exists()
                      for method in planned_methods if method != "motus")
        methods += pending
        if pending:
            pending_tasks.append(task)
    checkpoint_gib = 13.5 * methods
    replay_gib = 83.1 * (recipe["iterations"] / 400) * max((recipe["native_action_caps"][t] for t in pending_tasks), default=0) / 400
    required = math.ceil(checkpoint_gib + replay_gib + 108)
    return {"free_GiB": free / GIB, "retained_checkpoint_budget_GiB": checkpoint_gib,
            "peak_live_replay_budget_GiB": replay_gib, "reserve_GiB": 108,
            "required_initial_GiB": required, "passed": free >= required * GIB,
            "replay_checkpoint_retention": False}


def verify_training_checkpoint(checkpoint, cfg):
    import torch

    torch.set_num_threads(1)
    checkpoint = Path(checkpoint)
    expected_critic, expected_actor = legacy.expected_update_counts(cfg)
    actor = checkpoint / "actor"
    full = actor / "model_state_dict/full_weights.pt"
    if not full.is_file() or full.stat().st_size < GIB:
        raise RuntimeError("Missing full inference policy")
    if (actor / "sac_components/replay_buffer").exists():
        raise RuntimeError("Suite checkpoints must omit replay")
    states = []
    for rank in (0, 1):
        state_path = actor / f"dsrl_checkpoint/checkpoint_rank_{rank}.pt"
        training_path = actor / f"sac_components/training_state_rank_{rank}.pt"
        state = torch.load(state_path, map_location="cpu", mmap=True, weights_only=False)
        training = torch.load(training_path, map_location="cpu", weights_only=True)
        if training["update_step"] != expected_critic or training.get("replay_buffer_saved") is not False:
            raise RuntimeError("Checkpoint update count or replay omission proof differs")
        noise.verify_noise_heads(state)
        for optimizer, expected in zip(state["optimizers"], (expected_actor, expected_critic), strict=True):
            entries = list(optimizer["state"].values())
            steps = [float(x["step"]) for x in entries if "step" in x]
            moments = [x["exp_avg"] for x in entries if "exp_avg" in x]
            if not steps or any(x != expected for x in steps) or not moments or not all(torch.isfinite(x).all() for x in moments) or not any(torch.count_nonzero(x) for x in moments):
                raise RuntimeError("Missing finite/nonzero optimizer state at expected update count")
        states.append(state)
    for group in ("model", "target_model"):
        if states[0][group].keys() != states[1][group].keys() or any(not torch.equal(x, states[1][group][key]) for key, x in states[0][group].items()):
            raise RuntimeError("Controller replicas differ")
    return {"passed": True, "checkpoint": str(checkpoint), "critic_updates_per_rank": expected_critic,
            "actor_updates_per_rank": expected_actor, "controller_replicas_identical": True,
            "replay_saved": False, "training_resume_supported": False,
            "full_weights_identity": base.file_identity(full, hash_contents=False)}


class Suite:
    def __init__(self, args):
        self.args, self.out = args, args.output_root
        self.recipe = json.loads((self.out / "prepared_manifest.json").read_text())
        self.performance_options = performance_options(getattr(args, "overlap_env_bootstrap", False),
                                                       getattr(args, "reward_replicas", 1))
        if frozen_performance_options(self.recipe) != self.performance_options:
            raise RuntimeError("Prepared execution options differ; use the saved flags or a fresh experiment folder")
        self.tasks = tuple(self.recipe["tasks"])
        self.child = self.server = None
        self.pins = {}
        self.token = None
        self.state = {"supervisor_pid": os.getpid(), "stage": "starting", "started_at_utc": noise.utc_now(),
                      "completed": [], "failures": [], "methods": list(METHODS), "tasks": list(self.tasks)}
        self.results = []

    def status(self, stage, **details):
        self.state.update(stage=stage, updated_at_utc=noise.utc_now(), **details)
        base.write_json(self.out / "experiment_status.json", self.state)
        token = stage, self.state.get("global_step")
        if token != self.token:
            with (self.out / "progress.log").open("a") as f:
                f.write(f"[{noise.utc_now()}] {stage} | step={self.state.get('global_step')}\n")
            self.token = token
        log = self.state.get("log_path")
        if log and Path(log).is_file():
            link = self.out / "current.log"
            tmp = self.out / f".current-{os.getpid()}.log"
            tmp.unlink(missing_ok=True)
            tmp.symlink_to(log)
            tmp.replace(link)

    def execution_plan(self):
        """Ordered work; fresh continuations may retain earlier task numbering."""
        return tuple((task, METHODS) for task in self.tasks)

    def initial_source_pins(self):
        return collect_source_pins(self.out)

    def preflight(self):
        consumers = queue.deferred.source_consumers({"repo_root": str(ROOT),
            "stage_root": str(ROOT / "outputs/staged_rollout_defaults_20261105/repo")})
        if consumers:
            raise RuntimeError("Other source-consuming experiments are active: " + json.dumps(consumers))
        if shutil.disk_usage("/dev/shm").free < 32 * GIB:
            raise RuntimeError("Need 32 GiB free shared memory")
        for port in (8000, 8002):
            base.require_port_free(port)
        storage = storage_estimate(self.out, self.recipe, self.execution_plan())
        if not storage["passed"]:
            raise RuntimeError("Insufficient space for all retained policies and peak replay: " + json.dumps(storage))
        for task in self.tasks:
            if not (ROOT / f"third_party/robotwin/envs/{task}.py").is_file():
                raise RuntimeError(f"Missing native task {task}")
        return {"passed": True, "storage": storage, "initial_gpu_sample": probe.gpu_sample(),
                "icon_cache_core": objects.require_cache_core(), "robometer": queue.offline_robometer_preflight(),
                "upstream_sha256": hashlib.sha256(probe.upstream_source()).hexdigest()}

    def owned_process(self, command, log, environment, cwd, stage, *, timeout=0):
        log, cwd = Path(log), Path(cwd)
        log.parent.mkdir(parents=True, exist_ok=True)
        began = time.monotonic()
        with log.open("x") as f:
            self.child = noise.OwnedChild(subprocess.Popen(command, cwd=cwd, env=environment,
                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True))
        sid = self.child.pid
        self.status(stage, child_pid=sid, child_session=sid, argv=command, log_path=str(log), global_step=0)
        try:
            changed_at, size = time.monotonic(), -1
            with (log.parent / "gpu_samples.jsonl").open("a") as samples:
                while self.child.process.poll() is None:
                    self.status(stage, **noise.log_progress(log))
                    newsize = log.stat().st_size
                    if newsize != size:
                        size, changed_at = newsize, time.monotonic()
                    if timeout and time.monotonic() - began > timeout:
                        raise TimeoutError(f"Stage exceeded its {timeout}-second limit")
                    if time.monotonic() - changed_at > 1800:
                        raise TimeoutError("No stage log progress for 30 minutes")
                    if self.server and self.server.process.poll() is not None:
                        raise RuntimeError("Owned reward service exited during stage")
                    if shutil.disk_usage(self.out).free < 100 * GIB:
                        raise RuntimeError("Output filesystem dropped below the 100 GiB run reserve")
                    try:
                        samples.write(json.dumps(probe.gpu_sample(sid), allow_nan=False) + "\n")
                        samples.flush()
                    except (OSError, RuntimeError, subprocess.SubprocessError):
                        pass
                    time.sleep(5)
            code = self.child.process.returncode
            if code:
                raise RuntimeError(f"Stage exited {code}; see {log}")
            return {"exit_code": 0, "wall_seconds": time.monotonic() - began, "pid": sid, "argv": command}
        finally:
            if self.child:
                self.child.stop()
                self.child = None
            if noise.session_members(sid):
                raise RuntimeError("Owned stage session remains live")
            self.status(stage + "_exited", child_pid=None, child_session=None)

    def stop_server(self):
        if self.server:
            self.server.stop()
            self.server = None
            self.status("reward_service_stopped", owned_reward_pid=None)

    def start_server(self, method, task, directory):
        self.stop_server()
        directory = directory / f"session_{time.time_ns()}"
        directory.mkdir(parents=True, exist_ok=True)
        port = 8002 if method == "icon" else 8000
        base.require_port_free(port)
        replicas = self.performance_options["reward_replicas"]
        command, cwd, env, fingerprint = reward_server_launch(method, context_manifest(self.out, task), directory,
                                                             replicas=replicas)
        log = directory / "service.log"
        with log.open("x") as f:
            self.server = noise.OwnedChild(subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=f, stderr=subprocess.STDOUT, start_new_session=True))
        self.status(f"{task}/{method}/service_loading", owned_reward_pid=self.server.pid, log_path=str(log), global_step=0)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self.server.process.poll() is not None:
                raise RuntimeError(f"Owned reward server failed; see {log}")
            try:
                if method == "icon":
                    health = base.http_json("http://127.0.0.1:8002/health", timeout=5)
                    validate_icon_service(health, task, context_manifest(self.out, task), self.server.pid, replicas=replicas)
                else:
                    health = base.verify_robometer(fingerprint_path=fingerprint)
                    if health["fingerprint"]["pid"] != self.server.pid:
                        raise RuntimeError("Reward service identity belongs to another PID")
                pool = base.http_json(f"http://127.0.0.1:{port}/gpu_status", timeout=5)
                validate_reward_pool(health if method == "icon" else health["health"], pool,
                                     self.server.pid, port, replicas)
                health = dict(health, verified_gpu_pool=pool, requested_reward_replicas=replicas,
                              owned_reward_pid=self.server.pid, owned_reward_port=port)
                base.write_json(directory / "identity.json", health)
                return
            except (OSError, urllib.error.URLError, json.JSONDecodeError):
                time.sleep(2)
        raise TimeoutError("Reward server did not become ready")

    def ensure_context(self, task):
        self.ensure_seeds(task)
        manifest = context_manifest(self.out, task)
        context = context_module()
        options = dict(task=task, train_seeds_path=seed_files(self.out)[0],
                       eval_seeds_path=validated_eval_file(self.out, task),
                       max_actions=self.recipe["native_action_caps"][task])
        ready = manifest.exists() and context.validate_bank(manifest, **options)["complete"]
        if not ready:
            directory = manifest.parent
            directory.mkdir(parents=True, exist_ok=True)
            train, evaluation = seed_files(self.out)
            env = base.native_environment(f"ctx{self.tasks.index(task)}")
            ray_path = Path(env["RAY_TMPDIR"])
            command = [str(ROOT / "rlinf/bin/python"), "-u", str(ROOT / "scripts/collect_icon_suite_context.py"),
                       "--task", task, "--output", str(directory), "--max-actions", str(self.recipe["native_action_caps"][task]),
                       "--train-seeds", str(train), "--eval-seeds", str(validated_eval_file(self.out, task)), "--resume"]
            try:
                self.owned_process(command, self.out / "inputs" / "context_collection" / task / f"attempt_{time.time_ns()}.log",
                                   env, ROOT, f"{task}/context_collection", timeout=4 * 3600)
            finally:
                if ray_path.exists():
                    shutil.rmtree(ray_path)
        evidence = context.validate_bank(manifest, **options)
        if not evidence["complete"]:
            raise RuntimeError("ICON context coverage is incomplete: " + json.dumps(evidence))
        data = json.loads(manifest.read_text())
        if not data:
            raise RuntimeError("Empty ICON context bank")
        self.pins[str(manifest)] = base.file_identity(manifest)
        for demo in data["demos"].values():
            demo_dir = (manifest.parent / demo["demo_path"]).resolve()
            for name in ("frames.npy", "metadata.json"):
                p = demo_dir / name
                self.pins[str(p)] = base.file_identity(p)
        base.write_json(self.out / "source_pins.json", self.pins)
        return manifest

    def ensure_seeds(self, task):
        output = validated_eval_file(self.out, task)
        validation = output.with_suffix(".validation.json")
        if not output.exists() or not validation.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            train, candidate = seed_files(self.out)
            env = base.native_environment(f"seed{self.tasks.index(task)}")
            ray_path = Path(env["RAY_TMPDIR"])
            command = [str(ROOT / "rlinf/bin/python"), "-u", str(ROOT / "scripts/prepare_motus_suite_seeds.py"),
                       "--task", task, "--train-seeds", str(train), "--candidate-eval", str(candidate),
                       "--output", str(output), "--state-dir", str(self.out / "inputs" / "seed_validation" / task),
                       "--max-actions", str(self.recipe["native_action_caps"][task])]
            try:
                self.owned_process(command, self.out / "inputs" / "seed_validation_logs" / f"{task}_{time.time_ns()}.log",
                                   env, ROOT, f"{task}/held_out_seed_validation", timeout=7 * 3600)
            finally:
                if ray_path.exists():
                    shutil.rmtree(ray_path)
        data = json.loads(output.read_text())[task]["success_seeds"]
        proof = json.loads(validation.read_text())
        spec = importlib.util.spec_from_file_location("task_suite_seed_validation", ROOT / "scripts/prepare_motus_suite_seeds.py")
        validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validator)
        args = SimpleNamespace(task=task, max_actions=self.recipe["native_action_caps"][task], output=output,
                               train_seeds=seed_files(self.out)[0], candidate_eval=seed_files(self.out)[1])
        validator.completed_receipt(args, validator.state_identity(args))
        train = json.loads(seed_files(self.out)[0].read_text())[task]["success_seeds"]
        if (len(data) != 150 or len(set(data)) != 150 or set(data) & set(train)
            or proof.get("passed") is not True or proof.get("task") != task
            or proof.get("episodes") != 150 or proof.get("accepted_seeds") != data
            or proof.get("provenance") not in {"native_expert_verified", "upstream_expert_seed_table_first_150"}
            or proof.get("output_sha256") != base.file_identity(output)["sha256"]):
            raise RuntimeError("Invalid held-out scene split")
        for path in (output, validation):
            self.pins[str(path)] = base.file_identity(path)
        base.write_json(self.out / "source_pins.json", self.pins)
        return output

    def run_stage(self, task, method, stage, envs, *, cfg=None, directory=None, benchmark=False):
        import yaml

        directory = Path(directory or stage_directory(self.out, task, method, stage, self.tasks))
        receipt = directory / "completed.json"
        if cfg is None:
            path = config_path(self.out, task, method, stage, None if stage == "eval" else envs)
            cfg = yaml.safe_load(path.read_text())
        else:
            path = directory / "input_config.yaml"
        validate_config(cfg, task, method, stage, envs=envs, iterations=self.args.iterations,
                        cap=self.recipe["native_action_caps"][task], **self.performance_options)
        if receipt.exists():
            result = json.loads(receipt.read_text())
            if result.get("passed") is not True or result.get("config_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                raise RuntimeError("Existing stage receipt/config identity differs")
            if stage != "eval" and frozen_performance_options(result) != self.performance_options:
                raise RuntimeError("Existing stage execution options differ")
            if stage == "train":
                proof = result["checkpoint_validation"]
                full = Path(proof["checkpoint"]) / "actor/model_state_dict/full_weights.pt"
                if base.file_identity(full, hash_contents=False) != proof["full_weights_identity"]:
                    raise RuntimeError("Completed training checkpoint changed")
                verify_training_checkpoint(Path(proof["checkpoint"]), cfg)
            elif stage == "eval":
                if (base.scalar_series(directory, "eval/num_trajectories") != [150.]
                    or abs(base.scalar_series(directory, "eval/success_once")[0] - result["success_rate"]) > 1e-6):
                    raise RuntimeError("Completed evaluation metrics differ from their receipt")
            return result
        if directory.exists():
            if not self.args.restart_incomplete:
                raise RuntimeError(f"Incomplete stage exists; inspect then use --restart-incomplete: {directory}")
            directory.rename(directory.with_name(directory.name + ".interrupted-" + str(int(time.time()))))
        directory.mkdir(parents=True)
        if benchmark:
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        base.verify_pins(self.pins)
        ray_code = f"s{self.tasks.index(task)}{method[0]}{stage[0]}{envs}"
        environment = base.native_environment(ray_code)
        ray_path = Path(environment["RAY_TMPDIR"])
        render = directory / "render_receipts"
        render.mkdir()
        environment.update(RLINF_EXT_MODULE="icl_reward.robotwin_suite_context",
            ICR_ROBOTWIN_UPSTREAM_VECTOR=str(self.out / "upstream_vector_env.py"),
            ICR_ROBOTWIN_UPSTREAM_SHA256=self.audit["upstream_sha256"],
            ICR_ROBOTWIN_RENDER_RECEIPTS=str(render), SAPIEN_DISABLE_RAY_TRACING="1")
        mmap = None
        if stage != "eval":
            mmap = directory / ".replay_mmap"
            mmap.mkdir()
            environment["ICR_REPLAY_MMAP_DIR"] = str(mmap.resolve())
        if benchmark:
            environment.update(ICR_COLLECTION_BENCHMARK_RECEIPTS=str(directory / "collection_receipts"),
                               ICR_COLLECTION_BENCHMARK_ROUNDS=str(8 // envs))
        entrypoint = ROOT / ("third_party/rlinf/evaluations/eval_embodied_agent.py" if stage == "eval" else "third_party/rlinf/examples/embodiment/train_embodied_agent.py")
        command = [str(ROOT / "rlinf/bin/python"), "-u", str(entrypoint), "--config-path", str(path.parent), "--config-name", path.stem,
                   "hydra.run.dir=" + str(directory), "hydra.output_subdir=null"]
        log = directory / "process.log"
        try:
            process = self.owned_process(command, log, environment, ROOT / "third_party/rlinf", f"{task}/{method}/{stage}",
                                         timeout=2400 if stage in {"smoke", "benchmark"} else 0)
            saved = yaml.safe_load((directory / "tensorboard/config.yaml").read_text())
            changes = legacy.arm.differences(cfg, saved, runtime=True)
            if changes:
                raise RuntimeError("Runtime configuration changed: " + ", ".join(changes))
            rendering = legacy.eight.verify_render_receipts(render, self.audit["upstream_sha256"],
                self.audit["initial_gpu_sample"], num_envs_per_rank=1 if stage == "eval" else envs // 2,
                minimum_resets=1 if stage == "eval" else cfg["runner"]["max_steps"] * (8 // envs),
                source_path=self.out / "upstream_vector_env.py")
            result = {"passed": True, "task": task, "method": method, "stage": stage,
                      "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rendering": rendering, **process}
            if stage != "eval":
                result["performance_options"] = self.performance_options
            if stage == "eval":
                counts = base.scalar_series(directory, "eval/num_trajectories")
                rates = base.scalar_series(directory, "eval/success_once")
                if counts != [150.] or len(rates) != 1 or not math.isfinite(rates[0]) or not 0 <= rates[0] <= 1 or abs(rates[0] * 150 - round(rates[0] * 150)) > 1e-4:
                    raise RuntimeError("Evaluation needs exactly150 native binary outcomes")
                model = cfg["rollout"]["model"]["model_path"]
                evidence = base.load_evidence(log.read_text(errors="replace"), Path(model), method=None if method == "motus" else method)
                result.update(episodes=150, successes=round(rates[0] * 150), success_rate=round(rates[0] * 150) / 150,
                              checkpoint=model, model_load_evidence=evidence)
            else:
                steps = cfg["runner"]["max_steps"]
                attempts = base.scalar_series(directory, "env/num_trajectories")
                if attempts != [8.] * steps:
                    raise RuntimeError("Collection budget differs from8 attempts each iteration")
                ckpt = checkpoint_path(directory, task, method, steps)
                result["checkpoint_validation"] = verify_training_checkpoint(ckpt, cfg)
                result["episode_attempts"] = int(sum(attempts))
                if method != "simulator":
                    result["reward_validation"] = queue.reward_trace_proof(directory, reward_mode="progress_pbrs", pbrs_beta=0.3)
                if method == "icon":
                    result["context_routing"] = context_route_proof(directory, context_manifest(self.out, task))
                result["replay_mapping"] = legacy.eight.replay_mmap_receipt(mmap, log)
                if not result["replay_mapping"]["passed"]:
                    raise RuntimeError("Replay cache was not actually backed by the owned NVMe files")
                if stage in {"smoke", "benchmark"}:
                    for tag in ("train/sac/critic_loss", "train/sac/actor_loss", "train/actor/grad_norm", "train/critic/grad_norm"):
                        base.require_metric_series(base.scalar_series(directory, tag), tag, count=2, positive=tag.endswith("grad_norm"))
                    shutil.rmtree(ckpt)
                    result["disposable_checkpoint_removed"] = True
            base.verify_pins(self.pins)
            base.write_json(receipt, result)
            return result
        finally:
            if mmap is not None and mmap.exists():
                # owned_process returns only after its complete session exits.
                sid = self.state.get("child_session")
                if self.child is not None or (sid and noise.session_members(sid)):
                    raise RuntimeError("Refusing replay deletion while a worker remains")
                usage = shutil.disk_usage(mmap)
                base.write_json(directory / "replay_cache_cleanup.json", {"removed_after_owned_session_exit": True,
                                "filesystem_free_bytes_before_cleanup": usage.free})
                shutil.rmtree(mmap)
            if ray_path.exists():
                shutil.rmtree(ray_path)

    def benchmark(self):
        path = self.out / "benchmark" / "selection.json"
        if path.exists():
            selection = json.loads(path.read_text())
            if not selection.get("passed") or frozen_performance_options(selection) != self.performance_options:
                raise RuntimeError("Invalid existing benchmark selection")
            return selection["selected_envs"]
        task = self.tasks[0]
        self.ensure_context(task)
        self.start_server("icon", task, self.out / "benchmark" / "reward_server")
        results = []
        try:
            for envs in (2, 4, 8):
                directory = self.out / "benchmark" / f"env{envs}"
                cfg = make_config(self.out, task, "icon", "benchmark", envs=envs, iterations=self.args.iterations,
                                  tasks=self.tasks, directory=directory, **self.performance_options)
                proof = self.run_stage(task, "icon", "benchmark", envs, cfg=cfg, directory=directory, benchmark=True)
                collection = base.scalar_series(directory, "time/generate_rollouts")
                training = base.scalar_series(directory, "time/actor_training")
                sync = base.scalar_series(directory, "time/sync_weights")
                if len(collection) != 2 or len(training) != 2 or len(sync) != 2:
                    raise RuntimeError("Benchmark requires2 complete iterations")
                record = {"envs": envs, "rollout_rounds": 8 // envs, "attempts_per_iteration": 8,
                          "collection_seconds": collection, "SAC_seconds": training,
                          "sync_seconds": sync, "poststartup_collection_seconds": collection[1],
                          "poststartup_iteration_seconds_excluding_save": collection[1] + training[1] + sync[1], "stage_proof": proof}
                chunks = [json.loads(line) for p in (directory / "collection_receipts").glob("chunks_rank_*.jsonl")
                          for line in p.read_text().splitlines()]
                timed_chunks = [row for row in chunks if row["collection"] == 1]
                record["poststartup_valid_actions"] = sum(sum(row["valid_actions"]) for row in timed_chunks)
                record["poststartup_valid_chunks"] = sum(row["valid_chunks"] for row in timed_chunks)
                if not record["poststartup_valid_actions"] or not record["poststartup_valid_chunks"]:
                    raise RuntimeError("Benchmark has no actual action-execution evidence")
                results.append(record)
                base.write_json(self.out / "benchmark" / "partial.json", {"cases": results})
            # Compare complete episode streams, ignoring vector batch boundaries.
            scene_streams = []
            for envs in (2, 4, 8):
                streams = {}
                for p in (self.out / "benchmark" / f"env{envs}" / "collection_receipts").glob("scenes_rank_*.jsonl"):
                    records = [json.loads(line) for line in p.read_text().splitlines()]
                    rows = [r for r in records if r["kind"] == "reset"]
                    if rows:
                        streams[rows[0]["rank"]] = [(s, a, i) for row in rows for s, a, i in zip(row["requested_seeds"], row["actual_seeds"], row["instructions"], strict=True)][:8]
                if set(streams) != {0, 1} or any(len(v) != 8 for v in streams.values()):
                    raise RuntimeError("Missing complete benchmark scene/instruction receipts")
                scene_streams.append(streams)
            if any(stream != scene_streams[0] for stream in scene_streams[1:]):
                raise RuntimeError("Benchmark layouts did not see matching scenes/instructions")
            best = choose_layout(results)
            selection = {"passed": True, "selected_envs": best["envs"], "selected_rollout_rounds": best["rollout_rounds"],
                         "performance_options": self.performance_options,
                         "episode_attempts_per_iteration": 8, "critic_updates": 20, "actor_updates": 10,
                         "matching_scene_instruction_streams": True, "cases": results,
                         "selection_metric": "poststartup_collection_plus_SAC_plus_sync_excluding_checkpoint_save",
                         "tie_policy": "prefer fewer environments when within5percent of the measured fastest",
                         "note": "Local two-collection timing; stochastic action batches and external GPU contention can differ."}
            path.parent.mkdir(parents=True, exist_ok=True)
            base.write_json(path, selection)
            self.status("benchmark_complete", selected_envs=best["envs"], global_step=None)
            return best["envs"]
        finally:
            self.stop_server()

    def publish_results(self):
        base.write_json(self.out / "results.json", {"results": self.results, "failures": self.state["failures"]})
        with (self.out / "results.csv").open("w", newline="") as f:
            fields = ["task", "method", "successes", "episodes", "success_rate", "native_action_limit", "training_collections",
                      "attempts_per_collection", "critic_updates", "actor_updates", "recipe_sha256", "checkpoint", "wall_seconds"]
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.results)

    def execute(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        lock = (ROOT / "outputs/.motus_gpu_experiment.lock").open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            self.audit = self.preflight()
            pin_file = self.out / "source_pins.json"
            if pin_file.exists():
                self.pins = json.loads(pin_file.read_text())
                base.verify_pins(self.pins)
            else:
                self.pins = self.initial_source_pins()
                base.write_json(pin_file, self.pins)
            snapshot = self.out / "upstream_vector_env.py"
            if snapshot.exists() and snapshot.read_bytes() != probe.upstream_source():
                raise RuntimeError("Pinned upstream snapshot differs")
            if not snapshot.exists():
                snapshot.write_bytes(probe.upstream_source())
            self.pins[str(snapshot)] = base.file_identity(snapshot)
            base.write_json(self.out / "launch_preflight.json", self.audit)
            self.status("preflight_passed")
            envs = self.benchmark() if self.args.train_envs == "auto" else int(self.args.train_envs)
            if self.args.benchmark_only:
                self.status("benchmark_only_complete", selected_envs=envs)
                return
            for task, methods in self.execution_plan():
                try:
                    self.ensure_seeds(task)
                except Exception as error:
                    self.state["failures"].append({"task": task, "method": "all", "error": f"held_out_seed_validation: {error}"})
                    self.publish_results()
                    continue
                for method in methods:
                    try:
                        if method == "motus":
                            result = self.run_stage(task, method, "eval", envs)
                        else:
                            trained = stage_directory(self.out, task, method, "train", self.tasks) / "completed.json"
                            if not trained.exists():
                                if method == "icon":
                                    self.ensure_context(task)
                                if method != "simulator":
                                    self.start_server(method, task, stage_directory(self.out, task, method, "service", self.tasks))
                                self.run_stage(task, method, "smoke", envs)
                                self.run_stage(task, method, "train", envs)
                                self.stop_server()
                            else:
                                self.run_stage(task, method, "train", envs)
                            result = self.run_stage(task, method, "eval", envs)
                        result.update(native_action_limit=self.recipe["native_action_caps"][task],
                                      training_collections=0 if method == "motus" else self.args.iterations,
                                      attempts_per_collection=0 if method == "motus" else 8,
                                      critic_updates=0 if method == "motus" else 20 * (self.args.iterations - 24),
                                      actor_updates=0 if method == "motus" else 10 * (self.args.iterations - 24),
                                      recipe_sha256=base.file_identity(self.out / "prepared_manifest.json")["sha256"])
                        self.results.append(result)
                        self.state["completed"].append(f"{task}/{method}")
                    except Exception as error:
                        failure = {"task": task, "method": method, "error": f"{type(error).__name__}: {error}", "time_utc": noise.utc_now()}
                        self.state["failures"].append(failure)
                        self.status(f"{task}/{method}/failed", error=failure["error"])
                    finally:
                        self.stop_server()
                        self.publish_results()
            self.status("complete" if not self.state["failures"] else "complete_with_failures", global_step=None)
        except KeyboardInterrupt:
            self.status("stopped", error="Stopped by signal; completed evaluations remain valid")
        except Exception as error:
            self.status("failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            if self.child:
                self.child.stop()
                self.child = None
            self.stop_server()
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


def parse_args(argv=None):
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-config", type=Path, default=ROOT / "configs/motus_50tasks_batch01.yaml")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--train-envs", choices=("auto", "2", "4", "8"), default="auto")
    parser.add_argument("--overlap-env-bootstrap", action="store_true",
                        help="Opt in to overlapping the next environment reset with SAC updates")
    parser.add_argument("--reward-replicas", type=int, choices=(1, 2), default=1,
                        help="Reward model replicas and concurrent HTTP requests; two uses both GPUs")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.batch_config.read_text())
    if any(recipe.get(k) != v for k, v in {"attempts_per_iteration": 8, "critic_updates": 20, "actor_updates": 10,
                                         "replay_readiness": 25, "action_chunk": 20, "noise_shape": [20, 32],
                                         "methods": list(METHODS), "pbrs_beta": 0.3,
                                         "action_limit": "native", "final_evaluation_episodes": 150}.items()):
        parser.error("Batch configuration changes the fixed suite comparison contract")
    args.iterations = args.iterations if args.iterations is not None else recipe["iterations"]
    args.tasks = args.tasks if args.tasks is not None else recipe["tasks"]
    args.output_root = args.output_root.absolute()
    args.tasks = [canonical_task(t) for t in args.tasks]
    caps = native_caps()
    if args.iterations < 25 or len(set(args.tasks)) != len(args.tasks) or any(t not in caps for t in args.tasks):
        parser.error("Need unique installed task names and at least25 iterations")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.check_only:
        suite = Suite(args)
        print(json.dumps(suite.preflight(), indent=2))
        return
    recipe = prepare(args.output_root, tuple(args.tasks), args.iterations,
                     overlap_env_bootstrap=args.overlap_env_bootstrap, reward_replicas=args.reward_replicas)
    if args.prepare_only:
        print(json.dumps({"prepared": True, "tasks": recipe["tasks"], "configurations": len(recipe["configuration_files"]),
                          "storage": storage_estimate(args.output_root, recipe)}, indent=2))
        return
    if (args.output_root / "experiment_status.json").exists() and not args.resume:
        raise RuntimeError("An experiment already exists; --resume checks completed stage receipts")
    Suite(args).execute()


if __name__ == "__main__":
    main()
