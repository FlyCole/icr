"""Collect bounded train-only native-arm ICON references for the task suite.

Try frozen Motus first, then the task's official play_once expert for missing
arms. Expert captures are raw head-camera events at native save_freq=15; they
are explicitly identified as expert references, not Motus policy actions.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icl_reward.suite_context import SUITE_TASKS, initial_identity, refresh_instruction, required_arms

SPEC = importlib.util.spec_from_file_location("suite_context_capture", ROOT / "scripts/collect_icon_context.py")
helper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = helper
SPEC.loader.exec_module(helper)
MODEL = ROOT / "checkpoints/Motus-Pi05-RoboTwin2"
NORM = MODEL / "assets/pi0.5_clean_randomize_joint_training/norm_stats.json"
SEEDS = ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seeds"
_EXPERT_CHILD = None


def stop_expert_child():
    global _EXPERT_CHILD
    child = _EXPERT_CHILD
    if child is None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
    _EXPERT_CHILD = None


def run_expert_child(args, scene):
    """A native planner can block a thread; bound it with an owned process."""
    global _EXPERT_CHILD
    command = [sys.executable, "-u", str(Path(__file__)), "--task", args.task,
        "--output", str(args.output.absolute()), "--max-actions", str(args.max_actions),
        "--expert-only", "--expert-attempts", "1", "--expert-worker",
        "--single-seed", str(scene), "--train-seeds", str(args.train_seeds.absolute()),
        "--eval-seeds", str(args.eval_seeds.absolute()),
        "--expert-plan-tries", str(args.expert_plan_tries), "--resume"]
    _EXPERT_CHILD = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        return _EXPERT_CHILD.wait(timeout=args.expert_attempt_timeout)
    except subprocess.TimeoutExpired:
        return 124
    finally:
        stop_expert_child()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_bank(manifest_path, *, task=None, train_seeds_path=None, eval_seeds_path=None,
                  max_actions=None):
    """Validate complete/partial reference artifacts without loading any model."""
    path = Path(manifest_path)
    data = json.loads(path.read_text())
    name = data.get("task_name")
    if task is not None and name != task:
        raise ValueError("Context bank belongs to a different task")
    arms = required_arms(name)
    if data.get("schema_version") != 1 or data.get("match_mode") != "arm":
        raise ValueError("Expected an arm context bank")
    demos = data.get("demos", {})
    if not isinstance(demos, dict) or set(demos) - set(arms):
        raise ValueError("Unexpected reference arm")
    train = None
    if train_seeds_path is not None or eval_seeds_path is not None:
        if train_seeds_path is None or eval_seeds_path is None:
            raise ValueError("Both seed splits must be provided")
        train = set(helper.read_seed_split(Path(train_seeds_path), Path(eval_seeds_path), name))
    seeds = []
    for arm, entry in demos.items():
        directory = (path.parent / entry["demo_path"]).resolve()
        if not directory.is_relative_to(path.parent.resolve()):
            raise ValueError("Reference directory escapes its bank")
        metadata = json.loads((directory / "metadata.json").read_text())
        for key, value in (("task_name", name), ("simulator_success", True),
                           ("split", "train"), ("raw_rgb", True), ("camera", "head"),
                           ("demonstration_arm", arm)):
            if metadata.get(key) != value:
                raise ValueError(f"Invalid context {key}: {directory}")
        scene = metadata.get("actual_scene_seed")
        if train is not None and scene not in train:
            raise ValueError("Reference uses a scene outside the training split")
        if metadata.get("seed") != scene:
            raise ValueError("Reference seed provenance differs")
        native = metadata.get("native_task_info", {})
        selection = metadata.get("context_selection_evidence", {})
        if native.get("{a}") != arm:
            x = selection.get("initial_object_x")
            if not (name == "dump_bin_bigbin" and selection.get("basis") == "initial_deskbin_world_x"
                    and selection.get("arm") == arm and isinstance(x, (float, int))
                    and not isinstance(x, bool) and np.isfinite(x) and x != 0
                    and (x < 0) == (arm == "left") and selection.get("native_task_info") == native):
                raise ValueError("Context arm lacks native initial-scene evidence")
        frames_path = directory / "frames.npy"
        digest = helper.sha256_file(frames_path)
        if digest != metadata.get("frames_sha256") or digest != entry.get("frames_sha256", digest):
            raise ValueError("Reference frames checksum differs")
        frames = np.load(frames_path, allow_pickle=False, mmap_mode="r")
        if (frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3
                or len(frames) < 2 or metadata.get("frame_count") != len(frames)
                or metadata.get("first_success_frame_index") != len(frames)-1
                or metadata.get("context_frame_indices") != helper.context_indices(len(frames))):
            raise ValueError("Reference frames are invalid or include a post-success tail")
        if max_actions is not None and metadata.get("context_source", "motus") == "motus":
            cap = metadata.get("episode_action_limit", max_actions)
            if cap != max_actions:
                raise ValueError("Motus reference uses a different episode budget")
        seeds.append(int(scene))
    return {"complete": set(demos) == set(arms), "task_name": name,
            "manifest": str(path.absolute()), "context_match_mode": "arm",
            "required_arms": arms, "covered": sorted(demos),
            "missing": sorted(set(arms)-set(demos)), "demo_seeds": seeds}


class Covered(Exception):
    pass


class ExpertComplete(Exception):
    pass


def expert_attempt(env, requested_seed, allowed, identity_callback, *, plan_tries=1):
    """Capture real native expert observations through first sampled success."""
    obs, _ = env.reset()
    task = env.venv.envs[0].task
    if not getattr(env, "_suite_cpu_fixture", False):
        from icl_reward.suite_expert import install_mplib_full_qpos_adapter
        install_mplib_full_qpos_adapter(plan_tries=plan_tries)
    scene = int(task.ep_num)
    run_native = getattr(env.venv, "_run_on_env_thread", lambda function: function())
    run_native(lambda: identity_callback(task))
    result = helper.Attempt(requested_seed, scene, str(obs["task_descriptions"][0]),
                            0, False, "expert_failed")
    if scene not in allowed:
        result.reason = "scene_seed_outside_training_split"
        return result
    frames = [helper.head_frame(obs)]
    original_picture, original_freq = task._take_picture, task.save_freq

    def picture(*args, **kwargs):
        frame = np.asarray(task.get_obs()["observation"]["head_camera"]["rgb"])
        if frame.dtype != np.uint8 or frame.shape != frames[0].shape:
            raise ValueError("Expert camera format differs from reset")
        if not np.array_equal(frame, frames[-1]):
            frames.append(frame.copy())
        if len(frames) > 2000:
            raise RuntimeError("Expert context exceeded 2000 sampled frames")
        if len(frames) > 1 and task.plan_success and bool(task.check_success()):
            raise ExpertComplete

    def execute():
        task._take_picture, task.save_freq = picture, 15
        try:
            try:
                task.play_once()
                picture()
            except ExpertComplete:
                result.simulator_success = True
                result.reason = "native_expert_success"
                result.frames = np.stack(frames)
                result.action_count = len(frames)-1
        finally:
            task._take_picture, task.save_freq = original_picture, original_freq

    run_native(execute)
    return result


def collect(args):
    import torch
    from omegaconf import OmegaConf

    train = helper.read_seed_split(args.train_seeds, args.eval_seeds, args.task)
    if args.single_seed is not None:
        if args.single_seed not in train:
            raise ValueError("Expert worker seed is outside training support")
        train = [args.single_seed]
    allowed = set(train)
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if not args.resume:
            raise FileExistsError("Use --resume to validate/continue this context bank")
        state = validate_bank(manifest, task=args.task, train_seeds_path=args.train_seeds,
                              eval_seeds_path=args.eval_seeds, max_actions=args.max_actions)
        if state["complete"]:
            print(json.dumps(state), flush=True)
            return 0
        bank = json.loads(manifest.read_text())
    else:
        if any(output.iterdir()):
            raise FileExistsError("Nonempty output lacks its owned context bank")
        bank = {"schema_version": 1, "task_name": args.task, "match_mode": "arm",
                "demos": {}, "complete": False,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "selection_protocol": "initial_native_arm_v1", "required_object_keys": required_arms(args.task)}
        if args.task == "open_microwave":
            bank["required_arm_keys"] = ["left"]
        write_json(manifest, bank)
    sys.path[:0] = [str(ROOT / "third_party/rlinf"), str(ROOT / "third_party/robotwin")]
    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv
    from rlinf.models.embodiment.openpi import get_model

    os.environ["SAPIEN_DISABLE_RAY_TRACING"] = "1"
    os.environ.setdefault("ROBOT_PLATFORM", "ALOHA")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    model = None
    attempts_path = output / "attempts.jsonl"

    def status(stage, **extra):
        write_json(output / "collection_status.json", {"pid": os.getpid(), "stage": stage,
                   "covered": sorted(bank["demos"]), "missing": sorted(set(required_arms(args.task))-set(bank["demos"])), **extra})

    def publish(attempt, identity, source, policy_seed):
        arm = identity["context_object_key"]
        directory = output / arm / "demo_000"
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = directory.with_name(f".demo_{uuid.uuid4().hex}.tmp")
        metadata = helper.save_demo(staging, attempt, {
            **identity, "context_source": source, "context_match_mode": "arm",
            "policy_checkpoint": str(MODEL) if source == "motus" else "native_robotwin_expert:play_once",
            "policy_seed": policy_seed, "optimization_steps": 0,
            "action_horizon": 32, "action_chunk_size": 20, "flow_steps": 5,
            "episode_action_limit": args.max_actions,
            "action_count_unit": "policy_actions" if source == "motus" else "expert_camera_sampling_events",
            "expert_save_freq": 15 if source == "expert" else None,
            "expert_planner_adapter": "mplib_full_qpos_v2" if source == "expert" else None,
            "expert_plan_tries": args.expert_plan_tries if source == "expert" else None,
        }, task=args.task)
        os.rename(staging, directory)
        bank["demos"][arm] = {"demo_path": str(directory.relative_to(output)),
             "frames_sha256": metadata["frames_sha256"], "actual_scene_seed": attempt.actual_scene_seed,
             "demonstration_arm": arm, "context_source": source}
        bank["complete"] = set(bank["demos"]) == set(required_arms(args.task))
        write_json(manifest, bank)

    try:
        with tempfile.TemporaryDirectory(prefix="icr-suite-context-") as work:
            seed_path = Path(work) / "seed.json"
            env_cfg, model_cfg = helper.build_configs(MODEL, seed_path, task=args.task,
                norm_stats=NORM, action_horizon=32, action_chunk=20,
                max_actions=args.max_actions, flow_steps=5)
            model_cfg.openpi_data.adapt_to_pi = True
            model_cfg.openpi_data.extra_delta_transform = True
            env_cfg.context_match_mode = "fixed"
            for source, budget in (("motus", 0 if args.expert_only else args.max_attempts),
                                    ("expert", args.expert_attempts)):
                if source == "motus" and budget:
                    status("motus_model_loading")
                    model = get_model(model_cfg).to("cuda:0").eval().requires_grad_(False)
                if source == "expert" and model is not None:
                    del model
                    model = None
                    gc.collect()
                    torch.cuda.empty_cache()
                if source == "expert" and not args.expert_worker:
                    for index, scene in enumerate(train[:budget]):
                        if bank["complete"]:
                            break
                        status("expert_worker", requested_scene_seed=scene, attempt=index+1)
                        code = run_expert_child(args, scene)
                        bank = json.loads(manifest.read_text())
                        for arm in required_arms(args.task):
                            parent = output / arm
                            if parent.is_dir() and not parent.is_symlink():
                                for temporary in parent.glob(".demo_*.tmp"):
                                    if temporary.is_dir() and not temporary.is_symlink():
                                        shutil.rmtree(temporary)
                        record = {"source": "expert_worker", "requested_scene_seed": scene,
                                  "returncode": code, "timeout_seconds": args.expert_attempt_timeout}
                        with attempts_path.open("a") as handle:
                            handle.write(json.dumps(record)+"\n")
                        print(json.dumps(record), flush=True)
                    continue
                for index, scene in enumerate(train[:budget]):
                    if bank["complete"]:
                        break
                    seed_path.write_text(json.dumps({args.task: {"success_seeds": [scene]}}))
                    env, identity = None, None
                    record = {"source": source, "requested_scene_seed": scene, "attempt": index+1}
                    try:
                        status("collecting", **record)
                        env = RoboTwinEnv(env_cfg, 1, 0, 1, worker_info=None)
                        sub = env.venv.envs[0]
                        old_reset = sub.reset

                        def reset(*a, **kw):
                            value = old_reset(*a, **kw)
                            refresh_instruction(sub)
                            return value

                        sub.reset = reset

                        def identify(task):
                            nonlocal identity
                            if identity is None:
                                identity = initial_identity(args.task, task)
                            if identity["context_object_key"] in bank["demos"]:
                                raise Covered
                            return identity

                        if source == "motus":
                            rng = torch.Generator(device="cuda:0").manual_seed(1234+index)

                            def predict(obs):
                                identify(sub.task)
                                with torch.inference_mode():
                                    actions, _ = model.predict_action_batch(obs, mode="eval", rng=rng)
                                return actions.detach().float().cpu().numpy()

                            attempt = helper.capture_attempt(env, predict,
                                requested_scene_seed=scene, allowed_seeds=allowed,
                                chunk_size=20, max_actions=args.max_actions)
                        else:
                            attempt = expert_attempt(env, scene, allowed, identify,
                                                     plan_tries=args.expert_plan_tries)
                        record.update(success=attempt.simulator_success,
                                      actual_scene_seed=attempt.actual_scene_seed,
                                      outcome=attempt.reason, identity=identity)
                        if attempt.simulator_success:
                            publish(attempt, identity, source, 1234+index)
                    except Covered:
                        record["outcome"] = "arm_already_covered"
                    except Exception as error:
                        record.update(outcome="exception", error=f"{type(error).__name__}: {error}")
                    finally:
                        if env is not None:
                            env.offload(clear_cache=True)
                        with attempts_path.open("a") as handle:
                            handle.write(json.dumps(record, allow_nan=False)+"\n")
                        print(json.dumps(record, allow_nan=False), flush=True)
            result = validate_bank(manifest, task=args.task, train_seeds_path=args.train_seeds,
                                   eval_seeds_path=args.eval_seeds, max_actions=args.max_actions)
            status("complete" if result["complete"] else "incomplete", validation=result)
            print(json.dumps(result), flush=True)
            return 0 if result["complete"] else 2
    except BaseException as error:
        status("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=SUITE_TASKS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-actions", type=int, required=True)
    parser.add_argument("--max-attempts", type=int, default=32)
    parser.add_argument("--expert-attempts", type=int, default=16)
    parser.add_argument("--expert-only", action="store_true")
    parser.add_argument("--expert-attempt-timeout", type=float, default=180)
    parser.add_argument("--expert-plan-tries", type=int, choices=range(1, 10), default=1)
    parser.add_argument("--expert-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--single-seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--train-seeds", "--seeds-path", type=Path, default=SEEDS / "train_seeds.json")
    parser.add_argument("--eval-seeds", type=Path, default=SEEDS / "eval_seeds.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.max_actions < 20 or args.max_actions % 20 or min(args.max_attempts, args.expert_attempts) < 0:
        parser.error("Action cap must be a multiple of20 and attempt budgets nonnegative")
    if not np.isfinite(args.expert_attempt_timeout) or args.expert_attempt_timeout < 10:
        parser.error("expert-attempt-timeout must be finite and at least10 seconds")
    if args.expert_worker != (args.single_seed is not None):
        parser.error("Internal expert worker requires exactly one explicit training seed")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.check_only:
        train = helper.read_seed_split(args.train_seeds, args.eval_seeds, args.task)
        print(json.dumps({"passed": True, "task_name": args.task,
               "required_arms": required_arms(args.task), "training_candidates": len(train),
               "max_actions": args.max_actions, "motus_attempts": args.max_attempts,
               "expert_attempts": args.expert_attempts}))
        return 0

    def interrupted(signum, frame):
        stop_expert_child()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
