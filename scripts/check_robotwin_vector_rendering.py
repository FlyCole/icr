"""Bounded native smoke of pinned upstream RoboTwin vector-env threading.

Loads an unchanged upstream vector_env.py snapshot in isolated subprocesses.
The current task/camera backend, raster renderer and 20-action capture path stay
in place. Gentle joint commands exercise rendering; no policy, reward model,
training, videos or replay are created. This is not a throughput or SR test.
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN = ROOT / "third_party/robotwin"
VECTOR = "robotwin/envs/vector_env.py"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def event(directory, stage, **details):
    value = {"stage": stage, "time": time.time(), "pid": os.getpid(), **details}
    write_json(directory / "progress.json", value)
    print(json.dumps(value), flush=True)


def child(args):
    directory = args.output
    faulthandler.enable()
    faulthandler.dump_traceback_later(40, repeat=True)
    event(directory, "imports")
    sys.path[:0] = [str(ROOT / "third_party/rlinf"), str(ROBOTWIN)]
    import numpy as np
    import torch
    import yaml

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.empty(1, device="cuda")
    # CUDA visibility does not select the Vulkan device on this installation.
    # Retain the native renderer engine before any scene/cache initialization.
    renderer_keeper = None
    if args.render_pci:
        import sapien
        from sapien.pysapien.render import SapienRenderer as NativeRenderer

        sapien.render.set_global_config(max_num_materials=50000, max_num_textures=50000)
        renderer_keeper = NativeRenderer(sapien.Device("pci:" + args.render_pci))
    config = yaml.safe_load(args.saved_config.read_text())["env"]["train"]["task_config"]
    config.update(single_thread_render=args.mode == "local", step_lim=args.actions, save_data=False,
                  collect_data=False, eval_video_log=False, render_freq=0,
                  save_path=str(directory / "unused_native_data"))
    source = directory.parent / ("upstream_vector_env.py" if args.mode == "upstream" else "local_vector_env.py")
    spec = importlib.util.spec_from_file_location("native_vector_probe", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    seeds_file = ROOT / "third_party/rlinf/rlinf/envs/sim/robotwin/seeds/train_seeds.json"
    seeds = json.loads(seeds_file.read_text())["move_can_pot"]["success_seeds"]
    venv = None
    chunks, valid_actions, timings, devices = 0, 0, [], []
    started = time.perf_counter()

    def check_observations(observations, *, wrists):
        if len(observations) != args.num_envs:
            raise ValueError("Incorrect observation batch size")
        for obs in observations:
            state = np.asarray(obs["state"])
            if state.shape != (14,) or not np.isfinite(state).all():
                raise ValueError("Invalid joint state")
            for key in (["full_image", "left_wrist_image", "right_wrist_image"] if wrists else ["full_image"]):
                rgb = np.asarray(obs[key])
                if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or rgb.std() < 1:
                    raise ValueError(f"Invalid camera image: {key}")

    try:
        event(directory, "construct", num_envs=args.num_envs, mode=args.mode)
        venv = module.VectorEnv(config, args.num_envs, seeds[:args.num_envs])
        for cycle in range(args.cycles):
            scene_seeds = seeds[cycle * args.num_envs:(cycle + 1) * args.num_envs]
            event(directory, "reset", cycle=cycle, seeds=scene_seeds)
            venv.reset(env_seeds=scene_seeds)
            event(directory, "reset_get_obs", cycle=cycle)
            observations = venv.get_obs()
            check_observations(observations, wrists=True)
            for env in venv.envs:
                device = env.task.scene.render_system.device
                devices.append({"pci": device.pci_string, "name": device.name,
                                "cuda_id": device.cuda_id})
                if args.render_pci and device.pci_string.lower() != args.render_pci.lower():
                    raise ValueError(f"Renderer used {device.pci_string}, expected {args.render_pci}")
            event(directory, "reset_complete", cycle=cycle, devices=devices[-args.num_envs:])
            initial = np.stack([obs["state"] for obs in observations])
            for chunk in range(args.actions // args.chunk):
                # Small continuous excursions avoid a degenerate constant TOPP path.
                actions = np.repeat(initial[:, None, :], args.chunk, axis=1).astype(np.float32)
                phase = (np.arange(args.chunk) + chunk * args.chunk) * (2 * math.pi / args.actions)
                actions[:, :, 0] += (0.02 * np.sin(phase))[None, :]
                event(directory, "step", cycle=cycle, chunk=chunk)
                step_started = time.perf_counter()
                frames, rewards, terminated, truncated, infos = venv.step_with_full_obs(actions)
                timings.append(time.perf_counter() - step_started)
                if len(frames) != args.chunk:
                    raise ValueError("Incorrect dense frame count")
                for batch in frames:
                    check_observations(batch, wrists=False)
                check_observations(frames[-1], wrists=True)
                valid_actions += sum(int(info["executed_action_count"]) for info in infos)
                chunks += args.num_envs
                event(directory, "step_complete", cycle=cycle, chunk=chunk,
                      seconds=timings[-1], valid_actions=valid_actions)
            # The native wrapper reports the action-limit truncation on the
            # next call. It must return padding, not execute additional actions.
            event(directory, "timeout_probe", cycle=cycle)
            _, _, _, truncated, infos = venv.step_with_full_obs(actions)
            if not np.asarray(truncated, dtype=bool).all() or any(
                int(info["executed_action_count"]) != 0 for info in infos
            ):
                raise ValueError("Timeout must truncate without additional real actions")
            event(directory, "timeout_verified", cycle=cycle)
            # Exercise partial reset while another scene remains alive.
            if args.num_envs > 1:
                event(directory, "partial_reset", cycle=cycle)
                venv.reset(env_idx=[0], env_seeds=[scene_seeds[0]])
                check_observations(venv.get_obs(), wrists=True)
                event(directory, "partial_reset_complete", cycle=cycle)
        expected_actions = args.num_envs * args.cycles * args.actions
        if valid_actions != expected_actions:
            raise ValueError(f"Expected {expected_actions} real actions, got {valid_actions}")
        event(directory, "close")
        venv.close(clear_cache=True)
        venv.env_thread_pool.shutdown(wait=True)
        venv = None
        report = {"status": "passed", "mode": args.mode, "num_envs": args.num_envs,
                  "cycles": args.cycles, "completed_env_chunks": chunks,
                  "valid_actions": valid_actions, "render_devices": devices,
                  "timeout_checks": args.cycles * args.num_envs,
                  "step_seconds": timings, "elapsed_seconds": time.perf_counter() - started}
        write_json(directory / "result.json", report)
        event(directory, "complete", valid_actions=valid_actions)
    except BaseException as error:
        traceback.print_exc()
        write_json(directory / "result.json", {"status": "failed", "error": repr(error)})
        raise
    finally:
        if venv is not None:
            event(directory, "failure_cleanup")
            venv.close(clear_cache=True)
            venv.env_thread_pool.shutdown(wait=True)
        faulthandler.cancel_dump_traceback_later()


def parent(args):
    args.output.mkdir(parents=True, exist_ok=False)
    # Resolve the pinned gitlink directly, never a remote branch tip.
    base = subprocess.check_output(["git", "-C", str(ROBOTWIN), "rev-parse", "HEAD"], text=True).strip()
    gitlink = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-tree", "HEAD", "third_party/robotwin"], text=True
    ).split()[2]
    if base != gitlink:
        raise ValueError("RoboTwin HEAD differs from the parent checkout's pinned commit")
    source = subprocess.check_output(["git", "-C", str(ROBOTWIN), "show", f"{base}:{VECTOR}"])
    (args.output / "upstream_vector_env.py").write_bytes(source)
    (args.output / "local_vector_env.py").write_bytes((ROBOTWIN / VECTOR).read_bytes())
    write_json(args.output / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "upstream_commit": base,
        "upstream_vector_sha256": hashlib.sha256(source).hexdigest(),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "saved_config_sha256": hashlib.sha256(args.saved_config.read_bytes()).hexdigest(),
        "backend_sha256": {name: hashlib.sha256((ROBOTWIN / name).read_bytes()).hexdigest()
                           for name in ["envs/_base_task.py", "envs/camera/camera.py"]},
        "scope": "unchanged pinned upstream vector wrapper; current task/camera backend; raster/none",
        "gpu_requested": args.gpu, "cycles": args.cycles, "actions": args.actions,
        "render_pci_requested": args.render_pci,
        "chunk": args.chunk, "policy_loaded": False, "reward_model_loaded": False,
        "optimization_steps": 0, "video_saved": False,
    })
    sys.path.insert(0, str(ROOT / "scripts"))
    from collect_motus_failures import runtime_environment

    environment = runtime_environment(str(args.gpu), args.output)
    environment["ASSETS_PATH"] = str(ROBOTWIN)
    results = {}
    for case in args.cases:
        mode, number = case.split(":")
        directory = args.output / case.replace(":", "_")
        directory.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--output", str(directory), "--mode", mode, "--num-envs", number,
                   "--cycles", str(args.cycles), "--actions", str(args.actions),
                   "--chunk", str(args.chunk), "--saved-config", str(args.saved_config)]
        if args.render_pci:
            command.extend(["--render-pci", args.render_pci])
        with (directory / "native.log").open("x") as log:
            process = subprocess.Popen(command, cwd=ROBOTWIN, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print(f"{case}: pid={process.pid}; {directory / 'native.log'}", flush=True)
            start = time.monotonic()
            reason = None
            try:
                while process.poll() is None:
                    progress = directory / "progress.json"
                    last = json.loads(progress.read_text()) if progress.exists() else {}
                    if time.monotonic() - start > args.timeout:
                        reason = "total_timeout"
                        break
                    if last and time.time() - last["time"] > args.stall_timeout:
                        reason = f"stalled_at_{last['stage']}"
                        break
                    time.sleep(1)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
            result_file = directory / "result.json"
            result = json.loads(result_file.read_text()) if result_file.exists() else {}
            progress_file = directory / "progress.json"
            result.update(exit_code=process.returncode, watchdog_reason=reason,
                          last_progress=json.loads(progress_file.read_text()) if progress_file.exists() else None,
                          wall_seconds=time.monotonic() - start)
            if reason or process.returncode != 0:
                result["status"] = "failed"
            results[case] = result
            write_json(args.output / "summary.json", results)
            print(f"{case}: {result.get('status')} {reason or ''}", flush=True)
    return 0 if all(r.get("status") == "passed" for r in results.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--render-pci", help="Optional physical Vulkan PCI address, e.g. 0000:d1:00.0")
    parser.add_argument("--cases", nargs="+", default=["local:1", "upstream:1", "upstream:2"])
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--actions", type=int, default=400)
    parser.add_argument("--chunk", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--stall-timeout", type=float, default=65)
    parser.add_argument("--saved-config", type=Path, default=ROOT / "outputs/motus_noise20_move_can_pot_progress_pbrs_beta03_arm_context_lowmem/move_can_pot/icon_train/tensorboard/config.yaml")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=["local", "upstream"], help=argparse.SUPPRESS)
    parser.add_argument("--num-envs", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.expanduser().absolute()
    args.saved_config = args.saved_config.expanduser().absolute()
    if args.cycles < 1 or args.chunk < 1 or args.actions < args.chunk or args.actions % args.chunk:
        parser.error("Require positive cycles and action limit divisible by chunk size")
    if any(case.split(":")[0] not in {"local", "upstream"} or int(case.split(":")[1]) < 1 for case in args.cases):
        parser.error("Cases must be local:N or upstream:N for positive N")
    if args.worker:
        child(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
