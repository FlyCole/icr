"""Freeze 150 held-out scenes before a task's first suite evaluation.

The four available upstream task tables retain their first 150 scenes. Missing
tables are filtered with RoboTwin's native expert criterion, never with Motus
success. Training candidates remain explicitly unverified. No policy or reward
model is loaded by this program. Partial expert checks are resumable.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_EVAL = ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seeds/eval_seeds.json"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_seeds(path, task):
    data = json.loads(Path(path).read_text())
    values = data.get(task, {}).get("success_seeds")
    if (not isinstance(values, list) or not values
            or any(type(seed) is not int or seed < 0 for seed in values)
            or len(values) != len(set(values))):
        raise ValueError(f"{task}: expected unique nonnegative integer scene seeds in {path}")
    return values


def candidate_stream(candidates, training, maximum):
    """Extend a missing task's frozen candidate range without crossing training."""
    if type(maximum) is not int or maximum < 1:
        raise ValueError("max-attempts must be positive")
    result = [seed for seed in candidates if seed not in training]
    next_seed = max(candidates) + 1
    while len(result) < maximum:
        if next_seed not in training:
            result.append(next_seed)
        next_seed += 1
    return result[:maximum]


def upstream_scenes(task, candidates, training, *, target=150, upstream_path=UPSTREAM_EVAL):
    """Only accept the actual immutable prefix, not an arbitrary candidate list."""
    upstream = json.loads(Path(upstream_path).read_text())
    values = upstream.get(task, {}).get("success_seeds", [])[:target]
    if len(values) != target or candidates[:target] != values:
        return None
    if set(values) & set(training):
        raise ValueError("Upstream held-out scenes overlap the training split")
    return values


def state_identity(args):
    paths = {
        "validator": Path(__file__), "training_seeds": args.train_seeds,
        "evaluation_candidates": args.candidate_eval,
        "task_source": ROOT / "third_party/robotwin/envs" / f"{args.task}.py",
        "base_task": ROOT / "third_party/robotwin/envs/_base_task.py",
        "context_config_helper": ROOT / "scripts/collect_icon_context.py",
        "expert_adapter": ROOT / "src/icl_reward/suite_expert.py",
    }
    return {"task": args.task, "max_actions": args.max_actions, "target": 150,
            "criterion": "native setup_demo; play_once; plan_success and check_success",
            "configuration": {"embodiment": ["aloha-agilex"], "planner_backend": "mplib",
                              "domain_randomization": False, "render_shader": "default",
                              "render_denoiser": "none", "save_data": False,
                              "render_freq": 0, "save_freq": None, "need_plan": True,
                              "expert_planner_adapter": "mplib_full_qpos_v2",
                              "expert_pose_plan_tries": 1},
            "inputs": {str(path.absolute()): sha256_file(path) for path in paths.values()}}


def seed_result(seed, proof):
    """An expert success alone is insufficient if setup or scene identity drifted."""
    if not isinstance(proof, dict):
        raise ValueError("Expert checker must return an explicit proof dictionary")
    setup = proof.get("setup_demo_success")
    success = proof.get("play_once_success")
    if type(setup) is not bool or type(success) is not bool:
        raise ValueError("Expert checker must return explicit setup/expert boolean outcomes")
    actual = proof.get("actual_seed", seed)
    if type(actual) is not int:
        raise ValueError("Expert checker must return an integer actual scene seed")
    cost = float(proof.get("cost_time", 0.0))
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid expert check duration")
    accepted = setup and success and actual == seed
    result = {"requested_seed": seed, "actual_seed": actual,
            "setup_demo_success": setup, "play_once_success": success,
            "cost_time": cost, "accepted": accepted}
    if isinstance(proof.get("error"), str):
        result["error"] = proof["error"]
    if isinstance(proof.get("scene_info"), dict):
        result["scene_info"] = proof["scene_info"]
    return result


def validate_candidates(*, task, candidates, training, output, state_dir, identity,
                        checker, target=150, max_attempts=3000, max_seconds=21600,
                        clock=time.monotonic):
    """Run/persist a bounded scan; a killed in-flight candidate is skipped on resume."""
    output, state_dir = Path(output), Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    pool = candidate_stream(candidates, set(training), max_attempts)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("identity") != identity:
            raise RuntimeError("Seed validation inputs changed; refusing incompatible resume")
    else:
        state = {"schema_version": 1, "created_at_utc": utc_now(), "identity": identity,
                 "next_candidate_index": 0, "accepted_seeds": [], "checks": [],
                 "attempts_started": 0, "phase": "ready", "elapsed_seconds": 0.0}
    if len(set(state["accepted_seeds"])) != len(state["accepted_seeds"]):
        raise RuntimeError("Duplicate accepted scenes in validation checkpoint")
    if set(state["accepted_seeds"]) & set(training):
        raise RuntimeError("Resumed held-out scene crossed into the training split")
    accepted_by_proof = [r["requested_seed"] for r in state["checks"] if r.get("accepted")]
    if accepted_by_proof != state["accepted_seeds"]:
        raise RuntimeError("Accepted seed checkpoint does not match native expert proofs")
    for record in state["checks"]:
        if record.get("accepted") and (
            record["requested_seed"] not in pool
            or not seed_result(record["requested_seed"], record)["accepted"]
        ):
            raise RuntimeError("Resumed accepted scene has no valid expert proof")
    started = clock()
    prior_elapsed = float(state.get("elapsed_seconds", 0.0))

    def save(phase, **extra):
        state.update(phase=phase, updated_at_utc=utc_now(), **extra)
        state["elapsed_seconds"] = prior_elapsed + clock() - started
        atomic_json(state_path, state)

    for index in range(state["next_candidate_index"], len(pool)):
        if len(state["accepted_seeds"]) >= target:
            break
        if state.get("elapsed_seconds", 0.0) >= max_seconds:
            save("time_limit")
            raise TimeoutError("Native expert held-out scene validation reached its time budget")
        seed = pool[index]
        state.update(next_candidate_index=index + 1, attempts_started=state["attempts_started"] + 1)
        save("checking", current_seed=seed)
        try:
            record = seed_result(seed, checker(seed))
        except Exception as error:
            record = {"requested_seed": seed, "accepted": False,
                      "error": f"{type(error).__name__}: {error}"}
        state["checks"].append(record)
        if record["accepted"]:
            state["accepted_seeds"].append(seed)
        completed, count = len(state["checks"]), len(state["accepted_seeds"])
        save("progress", current_seed=None)
        acceptance = count / completed
        estimated = (state["elapsed_seconds"] / count * (target - count)) if count else None
        print(json.dumps({"event": "expert_seed_check", "task": task,
                          "attempts_started": state["attempts_started"], "checks_completed": completed,
                          "accepted": count, "target": target, "last_check": record,
                          "acceptance_rate": acceptance, "elapsed_seconds": state["elapsed_seconds"],
                          "estimated_remaining_seconds": estimated}, allow_nan=False), flush=True)
    if len(state["accepted_seeds"]) != target:
        save("attempt_limit", current_seed=None)
        raise RuntimeError(f"Only {len(state['accepted_seeds'])}/{target} expert-valid scenes within the candidate budget")
    payload = {task: {"task_name": task, "success_seeds": state["accepted_seeds"]}}
    if output.exists() and json.loads(output.read_text()) != payload:
        raise RuntimeError("Refusing to replace a different frozen held-out seed table")
    atomic_json(output, payload)
    save("complete", current_seed=None)
    receipt = {"passed": True, "task": task, "episodes": target,
               "provenance": "native_expert_verified", "identity": identity,
               "accepted_seeds": state["accepted_seeds"], "checks_completed": len(state["checks"]),
               "attempts_started": state["attempts_started"], "elapsed_seconds": state["elapsed_seconds"],
               "output": str(output.absolute()), "output_sha256": sha256_file(output),
               "state_path": str(state_path.absolute()), "completed_at_utc": utc_now()}
    atomic_json(output.with_suffix(".validation.json"), receipt)
    return receipt


class NativeExpertChecker:
    """One renderer, no policy weights, native MPLIB expert on the owner thread."""

    def __init__(self, args):
        for path in (ROOT / "scripts", ROOT / "third_party/rlinf", ROOT / "third_party/robotwin"):
            sys.path.insert(0, str(path))
        import torch
        from collect_icon_context import build_configs
        from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

        torch.cuda.set_device(0)
        torch.set_num_threads(1)
        model = ROOT / "checkpoints/Motus-Pi05-RoboTwin2"
        cfg, _ = build_configs(model, args.candidate_eval, task=args.task,
                              norm_stats=model / "assets/pi0.5_clean_randomize_joint_training/norm_stats.json",
                              action_horizon=32, action_chunk=20, max_actions=args.max_actions, flow_steps=5)
        cfg.task_config.planner_backend = "mplib"
        cfg.task_config.save_freq = None
        cfg.task_config.render_freq = 0
        cfg.task_config.need_plan = True
        self.env = RoboTwinEnv(cfg, 1, 0, 1, worker_info=None)
        from icl_reward.suite_expert import install_mplib_full_qpos_adapter

        install_mplib_full_qpos_adapter(plan_tries=1)
        self.count = 0

    def __call__(self, seed):
        venv = self.env.venv
        subenv = venv.envs[0]

        def check():
            self.count += 1
            with subenv.global_lock:
                with subenv.lock:
                    started = time.monotonic()
                    proof = {"setup_demo_success": False, "play_once_success": False,
                             "actual_seed": seed}
                    try:
                        settings = dict(subenv.args)
                        settings.update(now_ep_num=seed, seed=seed, is_test=True,
                                        need_plan=True, save_data=False, save_freq=None,
                                        render_freq=0, eval_video_log=False)
                        subenv.task.setup_demo(**settings)
                        proof["setup_demo_success"] = True
                        proof["actual_seed"] = int(subenv.task.ep_num)
                        proof["scene_info"] = subenv.task.get_info()
                        subenv.task.play_once()
                        proof["play_once_success"] = bool(
                            subenv.task.plan_success and subenv.task.check_success())
                    except Exception as error:
                        proof["error"] = f"{type(error).__name__}: {error}"
                    finally:
                        subenv.task.close_env(clear_cache=self.count % 8 == 0)
                    proof["cost_time"] = time.monotonic() - started
                    return proof

        # build_configs selects the existing same-thread single-renderer path.
        return venv._run_on_env_thread(check)

    def close(self):
        self.env.close()


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another held-out seed validator owns this task") from error
        yield


def worker(args):
    identity = state_identity(args)
    training = read_seeds(args.train_seeds, args.task)
    candidates = read_seeds(args.candidate_eval, args.task)
    with exclusive(args.state_dir / ".validation.lock"):
        checker = NativeExpertChecker(args)
        try:
            return validate_candidates(task=args.task, candidates=candidates, training=training,
                output=args.output, state_dir=args.state_dir, identity=identity, checker=checker,
                max_attempts=args.max_attempts, max_seconds=args.max_seconds)
        finally:
            checker.close()


def stop_worker(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def completed_receipt(args, identity):
    """Read a frozen result without touching its pinned file identities."""
    receipt_path = args.output.with_suffix(".validation.json")
    if not receipt_path.exists():
        return None
    if not args.output.is_file():
        raise RuntimeError("A validation receipt exists without its frozen seed table")
    receipt = json.loads(receipt_path.read_text())
    accepted = read_seeds(args.output, args.task)
    if (receipt.get("passed") is not True or receipt.get("identity") != identity
            or receipt.get("task") != args.task or receipt.get("episodes") != 150
            or receipt.get("accepted_seeds") != accepted or len(accepted) != 150
            or receipt.get("output_sha256") != sha256_file(args.output)):
        raise RuntimeError("Frozen held-out table/receipt no longer matches its validation")
    if set(accepted) & set(read_seeds(args.train_seeds, args.task)):
        raise RuntimeError("Frozen held-out table overlaps training")
    return receipt


def supervise(args):
    """A hard watchdog lives outside native planner calls that may block in C++."""
    started = time.monotonic()
    state_path = args.state_dir / "state.json"
    with exclusive(args.state_dir / ".supervisor.lock"):
        for restart in range(args.max_worker_restarts + 1):
            command = [sys.executable, "-u", str(Path(__file__))]
            for key in ("task", "train_seeds", "candidate_eval", "output", "state_dir", "max_actions",
                        "max_attempts", "max_seconds", "attempt_timeout", "max_worker_restarts"):
                command.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
            command.append("--native-worker")
            process = subprocess.Popen(command,
                                       stdin=subprocess.DEVNULL)
            launched = time.monotonic()
            launched_walltime = time.time()
            try:
                while process.poll() is None:
                    now = time.monotonic()
                    if now - started > args.max_seconds:
                        raise TimeoutError("Held-out expert validation exceeded the stage deadline")
                    if state_path.exists():
                        state = json.loads(state_path.read_text())
                        changed = state_path.stat().st_mtime
                        idle = time.time() - changed
                        if (changed >= launched_walltime and state.get("phase") == "checking"
                                and idle > args.attempt_timeout):
                            stop_worker(process)
                            print(json.dumps({"event": "expert_seed_watchdog", "task": args.task,
                                              "seed": state.get("current_seed"), "restart": restart}), flush=True)
                            break
                        if changed < launched_walltime and now - launched > max(300, args.attempt_timeout):
                            raise TimeoutError("Native seed validator did not finish initialization")
                    elif now - launched > max(300, args.attempt_timeout):
                        raise TimeoutError("Native seed validator did not finish initialization")
                    time.sleep(1)
                else:
                    if process.returncode:
                        raise RuntimeError(f"Native held-out seed worker exited {process.returncode}")
                    return json.loads(args.output.with_suffix(".validation.json").read_text())
            finally:
                stop_worker(process)
        raise TimeoutError("Too many native expert planner stalls; validation checkpoint is preserved")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--train-seeds", required=True, type=Path)
    parser.add_argument("--candidate-eval", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--max-actions", required=True, type=int)
    parser.add_argument("--max-attempts", type=int, default=3000)
    parser.add_argument("--max-seconds", type=float, default=21600)
    parser.add_argument("--attempt-timeout", type=float, default=180)
    parser.add_argument("--max-worker-restarts", type=int, default=2)
    parser.add_argument("--native-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not (ROOT / "third_party/robotwin/envs" / f"{args.task}.py").is_file():
        parser.error("Unknown native RoboTwin task")
    if args.max_actions < 20 or args.max_actions % 20 or args.max_attempts < 150:
        parser.error("Need an action cap divisible by20 and at least150 candidate attempts")
    if (not math.isfinite(args.max_seconds) or args.max_seconds < 1
            or not math.isfinite(args.attempt_timeout) or args.attempt_timeout < 1
            or args.max_worker_restarts < 0):
        parser.error("Invalid validation/watchdog bounds")
    for key in ("train_seeds", "candidate_eval", "output", "state_dir"):
        setattr(args, key, getattr(args, key).absolute())
    return args


def main(argv=None):
    args = parse_args(argv)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    training = read_seeds(args.train_seeds, args.task)
    candidates = read_seeds(args.candidate_eval, args.task)
    identity = state_identity(args)
    existing = completed_receipt(args, identity)
    if existing is not None:
        print(json.dumps(existing, indent=2, allow_nan=False), flush=True)
        return 0
    known = upstream_scenes(args.task, candidates, training)
    if known is not None:
        payload = {args.task: {"task_name": args.task, "success_seeds": known}}
        if args.output.exists() and json.loads(args.output.read_text()) != payload:
            raise RuntimeError("Frozen upstream held-out table differs")
        atomic_json(args.output, payload)
        receipt = {"passed": True, "task": args.task, "episodes": 150,
                   "provenance": "upstream_expert_seed_table_first_150", "identity": identity,
                   "upstream_table": str(UPSTREAM_EVAL), "upstream_table_sha256": sha256_file(UPSTREAM_EVAL),
                   "accepted_seeds": known, "output": str(args.output),
                   "output_sha256": sha256_file(args.output), "completed_at_utc": utc_now()}
        atomic_json(args.output.with_suffix(".validation.json"), receipt)
    elif args.native_worker:
        receipt = worker(args)
    else:
        def terminate(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, terminate)
        receipt = supervise(args)
    print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
