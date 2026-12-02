"""Paired, bounded one-scene native resets with separate tiny CUDA SAC work.

One warm reset and two measured reset seeds run in each of two fresh native
processes: SAC then reset, versus SAC concurrent with reset. Each case owns at
most one native renderer and one tiny SAC child, both on the selected GPU.
There are no policy actions, checkpoints, reward inference, Ray, videos or replay.
The synthetic SAC work is matched, but is not a production throughput benchmark.
"""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import importlib.util
import json
import os
import pickle
import random
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

CANDIDATE = Path(__file__).resolve().parents[1]
VECTOR = "robotwin/envs/vector_env.py"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def event(directory, stage, **details):
    value = {"stage": stage, "pid": os.getpid(), "time": time.time(), **details}
    atomic_json(directory / "progress.json", value)
    print(json.dumps(value), flush=True)


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def inspect_inputs(args):
    import yaml

    checkout = args.checkout_root.resolve(strict=True)
    saved = yaml.safe_load(args.saved_config.read_text())
    task = saved["env"]["train"]["task_config"]["task_name"]
    seed_path = Path(saved["env"]["train"].get("seeds_path") or
                     checkout / "third_party/rlinf/rlinf/envs/sim/robotwin/seeds/train_seeds.json")
    seed_data = json.loads(seed_path.read_text())
    seeds = args.seeds or seed_data[task]["success_seeds"][:3]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Require exactly three distinct seeds: one warmup and two measured")
    robotwin = checkout / "third_party/robotwin"
    base = subprocess.check_output(["git", "-C", str(robotwin), "rev-parse", "HEAD"], text=True).strip()
    gitlink = subprocess.check_output(["git", "-C", str(checkout), "ls-tree", "HEAD", "third_party/robotwin"], text=True).split()[2]
    if base != gitlink:
        raise ValueError("RoboTwin HEAD differs from the parent checkout gitlink")
    source = subprocess.check_output(["git", "-C", str(robotwin), "show", f"{base}:{VECTOR}"])
    paths = [Path(__file__), args.saved_config, seed_path,
             CANDIDATE / "tests/test_reset_overlap.py", CANDIDATE / "src/icl_reward/suite_context.py",
             checkout / "scripts/check_robotwin_vector_rendering.py",
             robotwin / "envs/_base_task.py", robotwin / "envs/camera/camera.py",
             robotwin / f"envs/{task}.py"]
    return {"task": task, "seeds": list(map(int, seeds)), "seed_file": str(seed_path),
            "checkout_root": str(checkout), "candidate_root": str(CANDIDATE),
            "upstream_commit": base, "upstream_vector_sha256": digest_bytes(source),
            "pins": {str(path): digest_bytes(path.read_bytes()) for path in paths},
            "num_native_envs": 1, "warmup_resets": 1, "measured_resets": 2,
            "sac_blocks_per_measured_reset": args.sac_blocks,
            "critic_updates_per_reset": 20 * args.sac_blocks,
            "actor_updates_per_reset": 10 * args.sac_blocks,
            "gpu": args.gpu, "render_pci": args.render_pci,
            "native_action_cap": saved["env"]["train"]["task_config"]["step_lim"],
            "scope": "One native scene; paired separate-process GPU contention; no policy actions or production throughput claim."}, source


def verify_pins(plan):
    for path, expected in plan["pins"].items():
        if digest_bytes(Path(path).read_bytes()) != expected:
            raise RuntimeError(f"Pinned diagnostic input changed: {path}")


def stop_owned(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def wait_file(path, process, timeout=35):
    started = time.monotonic()
    while not path.exists():
        if process.poll() is not None:
            raise RuntimeError(f"Owned SAC child exited {process.returncode} before {path.name}")
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(.01)
    return json.loads(path.read_text())


def rng_fingerprint(torch, np):
    return {
        "python": digest_bytes(pickle.dumps(random.getstate(), protocol=5)),
        "numpy": digest_bytes(pickle.dumps(np.random.get_state(), protocol=5)),
        "torch_cpu": digest_bytes(torch.get_rng_state().numpy().tobytes()),
        "torch_cuda": digest_bytes(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()),
    }


def scene_snapshot(venv, task_name, torch, np):
    from icl_reward.suite_context import cached_identity, refresh_instruction

    sub = venv.envs[0]
    # Match the suite's accepted-scene instruction/initial-arm refresh exactly.
    with sub.global_lock:
        with sub.lock:
            refresh_instruction(sub)
            sub._icr_suite_context_identity = None
            context = cached_identity(task_name, sub)
    obs = venv.get_obs()[0]
    images = {}
    for key in ("full_image", "left_wrist_image", "right_wrist_image"):
        array = np.asarray(obs[key])
        if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8 or array.std() < 1:
            raise ValueError(f"Invalid initial camera image {key}")
        images[key] = {"sha256": digest_bytes(np.ascontiguousarray(array).tobytes()),
                       "shape": list(array.shape), "dtype": str(array.dtype),
                       "mean": float(array.mean()), "std": float(array.std())}
    poses = {}
    for name, actor in vars(sub.task).items():
        if name.startswith("_") or not callable(getattr(actor, "get_pose", None)):
            continue
        try:
            pose = actor.get_pose()
            if hasattr(pose, "p") and hasattr(pose, "q"):
                poses[name] = {"p": json_safe(pose.p), "q": json_safe(pose.q)}
        except (TypeError, AttributeError):
            continue
    state = np.asarray(obs["state"])
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Invalid initial 14-D joint state")
    device = sub.task.scene.render_system.device
    return {"actual_seed": int(sub.task.ep_num), "instruction": obs["instruction"],
            "native_info": json_safe(sub.task.get_info()), "context": json_safe(context),
            "object_poses": poses, "state": state.tolist(), "cameras": images,
            "render_pci": device.pci_string.lower(), "rng_after": rng_fingerprint(torch, np)}


def sac_worker(args):
    import torch

    helper = load_module("native_reset_tiny_sac", CANDIDATE / "tests/test_reset_overlap.py")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    torch.manual_seed(76123)
    torch.cuda.manual_seed(76123)
    worker = helper.tiny_sac("cuda")
    torch.cuda.reset_peak_memory_stats()
    directory = args.output / "sac"
    atomic_json(directory / "ready.json", {"pid": os.getpid()})
    for cycle in (1, 2):
        deadline = time.monotonic() + 120
        while not (directory / f"start_{cycle}.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("SAC start marker was not received")
            time.sleep(.01)
        generator = torch.Generator().manual_seed(3000 + cycle)
        states = torch.randn(128, 4, generator=generator)
        batch = {"curr_obs": {"states": states}, "next_obs": {"states": states + .01},
                 "actions": torch.randn(128, 20, 32, generator=generator).tanh(),
                 "rewards": torch.zeros(128, 20),
                 "terminations": torch.zeros(128, 20, dtype=torch.bool)}
        batch["rewards"][:, -1] = .1
        batch["terminations"][0, -1] = True
        started = time.perf_counter()
        actor_updates = 0
        for update in range(20 * args.sac_blocks):
            worker.buffer_dataloader_iter = iter([batch])
            metrics = helper.inspect.unwrap(helper.EmbodiedSACFSDPPolicy.update_one_epoch)(worker)
            actor_updates += int("sac/actor_loss" in metrics)
            worker.update_step += 1
            if update == 0:
                torch.cuda.synchronize()
                atomic_json(directory / f"active_{cycle}.json", {"time": time.time()})
            if time.perf_counter() - started > 30:
                raise TimeoutError("Tiny SAC work exceeded its 30-second per-reset bound")
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        if peak >= 512 * 1024**2:
            raise RuntimeError("Tiny SAC probe exceeded its 512 MiB allocation bound")
        digest = hashlib.sha256()
        for name, value in sorted(worker.model.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        atomic_json(directory / f"done_{cycle}.json", {
            "seconds": time.perf_counter() - started,
            "critic_updates": 20 * args.sac_blocks, "actor_updates": actor_updates,
            "online_state_sha256": digest.hexdigest(),
            "peak_cuda_allocated_bytes": peak,
        })
    atomic_json(directory / "complete.json", {"status": "passed"})


def native_worker(args):
    faulthandler.enable()
    faulthandler.dump_traceback_later(45, repeat=True)
    plan = json.loads((args.output.parent / "provenance.json").read_text())
    verify_pins(plan)
    import numpy as np
    import torch
    import yaml
    checkout, robotwin = args.checkout_root, args.checkout_root / "third_party/robotwin"
    sys.path[:0] = [str(CANDIDATE / "src"), str(CANDIDATE / "third_party/rlinf"), str(robotwin)]
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.empty(1, device="cuda")
    import sapien
    from sapien.pysapien.render import SapienRenderer as NativeRenderer

    sapien.render.set_global_config(max_num_materials=50000, max_num_textures=50000)
    renderer_keeper = NativeRenderer(sapien.Device("pci:" + args.render_pci))
    vector_path = args.output.parent / "upstream_vector_env.py"
    if digest_bytes(vector_path.read_bytes()) != plan["upstream_vector_sha256"]:
        raise RuntimeError("Copied upstream VectorEnv source differs from its pinned hash")
    vector = load_module("native_reset_vector", vector_path)
    config = yaml.safe_load(args.saved_config.read_text())["env"]["train"]["task_config"]
    config.update(single_thread_render=False, save_data=False, collect_data=False,
                  eval_video_log=False, render_freq=0, save_path=str(args.output / "unused_native_data"))
    random.seed(173)
    np.random.seed(173)
    torch.manual_seed(173)
    torch.cuda.manual_seed(173)
    venv, process, sac_log = None, None, None
    rows = []
    try:
        event(args.output, "construct", task=plan["task"])
        venv = vector.VectorEnv(config, 1, [plan["seeds"][0]])
        for cycle, seed in enumerate(plan["seeds"]):
            if cycle == 1:
                event(args.output, "tiny_sac_initialize")
                (args.output / "sac").mkdir()
                sac_log = (args.output / "sac.log").open("x")
                process = subprocess.Popen(worker_command(args, "sac"), cwd=robotwin,
                                           stdin=subprocess.DEVNULL, stdout=sac_log,
                                           stderr=subprocess.STDOUT)
                wait_file(args.output / "sac/ready.json", process)
            pair_started = time.perf_counter()
            if cycle:
                event(args.output, "sac_start", cycle=cycle, mode=args.mode)
                atomic_json(args.output / f"sac/start_{cycle}.json", {})
                wait_file(args.output / f"sac/active_{cycle}.json", process)
                if args.mode == "baseline":
                    wait_file(args.output / f"sac/done_{cycle}.json", process)
            event(args.output, "reset", cycle=cycle, seed=seed, mode=args.mode)
            before = rng_fingerprint(torch, np)
            reset_started = time.perf_counter()
            venv.reset(env_seeds=[seed])
            row = scene_snapshot(venv, plan["task"], torch, np)
            row.update(cycle=cycle, requested_seed=seed, warmup=cycle == 0,
                       reset_seconds=time.perf_counter() - reset_started, rng_before=before)
            if row["render_pci"] != args.render_pci.lower():
                raise RuntimeError(f"Wrong Vulkan renderer: {row['render_pci']}")
            if cycle:
                row["sac"] = wait_file(args.output / f"sac/done_{cycle}.json", process)
                row["pair_seconds"] = time.perf_counter() - pair_started
            rows.append(row)
            atomic_json(args.output / "scenes.json", rows)
            event(args.output, "reset_complete", cycle=cycle, seconds=row["reset_seconds"])
        process.wait(timeout=5)
        if process.returncode != 0:
            raise RuntimeError(f"Tiny SAC child exited {process.returncode}")
        atomic_json(args.output / "result.json", {"status": "passed", "rows": rows})
    except BaseException as error:
        atomic_json(args.output / "result.json", {"status": "failed", "error": repr(error), "rows": rows})
        traceback.print_exc()
        raise
    finally:
        stop_owned(process)
        if sac_log is not None:
            sac_log.close()
        if venv is not None:
            event(args.output, "close")
            venv.close(clear_cache=True)
            venv.env_thread_pool.shutdown(wait=True)
        faulthandler.cancel_dump_traceback_later()


def compare_results(baseline, overlap):
    comparisons = []
    identity = ("requested_seed", "actual_seed", "instruction", "native_info", "context", "object_poses", "render_pci")
    for left, right in zip(baseline["rows"], overlap["rows"], strict=True):
        differences = [key for key in identity if left[key] != right[key]]
        camera_mismatch = [key for key in left["cameras"]
                           if left["cameras"][key] != right["cameras"][key]]
        row = {"cycle": left["cycle"], "warmup": left["warmup"],
               "identity_exact": not differences, "identity_mismatches": differences,
               "state_exact": left["state"] == right["state"],
               "state_max_abs_difference": max(abs(a-b) for a, b in zip(left["state"], right["state"])),
               "pixels_exact": not camera_mismatch, "camera_mismatches": camera_mismatch,
               "rng_before_exact": left["rng_before"] == right["rng_before"],
               "rng_after_exact": left["rng_after"] == right["rng_after"],
               "baseline_reset_seconds": left["reset_seconds"],
               "overlap_reset_seconds": right["reset_seconds"]}
        if not left["warmup"]:
            row.update(baseline_pair_seconds=left["pair_seconds"], overlap_pair_seconds=right["pair_seconds"],
                       observed_pair_seconds_saved=left["pair_seconds"] - right["pair_seconds"],
                       sac_weights_exact=left["sac"]["online_state_sha256"] == right["sac"]["online_state_sha256"],
                       baseline_sac_seconds=left["sac"]["seconds"], overlap_sac_seconds=right["sac"]["seconds"])
        row["exact"] = all(row[key] for key in ("identity_exact", "state_exact", "pixels_exact", "rng_before_exact", "rng_after_exact"))
        comparisons.append(row)
    exact = len(comparisons) == 3 and all(row["exact"] and row.get("sac_weights_exact", True) for row in comparisons)
    return {"status": "passed" if exact else "mismatch", "comparisons": comparisons,
            "limitation": "One environment and two measured resets. Synthetic matched tiny-head SAC work; times include barriers/hashing and are only an overlap estimate. Does not establish eight-environment concurrency, production memory safety, end-to-end throughput or identical future trajectories."}


def worker_command(args, kind):
    return [sys.executable, str(Path(__file__).resolve()), "--worker", kind,
            "--checkout-root", str(args.checkout_root), "--saved-config", str(args.saved_config),
            "--output", str(args.output), "--gpu", str(args.gpu), "--render-pci", args.render_pci,
            "--mode", args.mode, "--sac-blocks", str(args.sac_blocks)]


def parent(args):
    plan, source = inspect_inputs(args)
    if args.check_only:
        print(json.dumps(plan, indent=2))
        return 0
    if args.render_pci is None:
        rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"], text=True)
        raw = next(row.split(",")[1].strip().lower() for row in rows.splitlines() if int(row.split(",")[0]) == args.gpu)
        domain, bus, device = raw.split(":")
        args.render_pci = f"{int(domain,16):04x}:{bus}:{device}"
    plan["render_pci"] = args.render_pci
    plan["started_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "provenance.json", plan)
    (args.output / "upstream_vector_env.py").write_bytes(source)
    fixtures = load_module("reset_overlap_runtime", args.checkout_root / "scripts/collect_motus_failures.py")
    environment = fixtures.runtime_environment(str(args.gpu), args.output)
    environment.update(ASSETS_PATH=str(args.checkout_root / "third_party/robotwin"),
                       CUBLAS_WORKSPACE_CONFIG=":4096:8",
                       PYTHONPATH=":".join(map(str, [CANDIDATE / "src", CANDIDATE / "third_party/rlinf",
                                                     args.checkout_root / "third_party/robotwin"])))
    started = time.monotonic()
    results = {}
    original_output = args.output
    try:
        for mode in ("baseline", "overlap"):
            verify_pins(plan)
            args.mode, args.output = mode, original_output / mode
            args.output.mkdir()
            with (args.output / "native.log").open("x") as log:
                process = subprocess.Popen(worker_command(args, "native"), env=environment,
                                           cwd=args.checkout_root / "third_party/robotwin",
                                           stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                atomic_json(original_output / "experiment_status.json", {"stage": mode, "child_pid": process.pid})
                try:
                    while process.poll() is None:
                        if time.monotonic() - started > args.timeout:
                            raise TimeoutError("Paired native diagnostic exceeded its total watchdog")
                        time.sleep(.2)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=5)
                if process.returncode != 0:
                    raise RuntimeError(f"{mode} native child exited {process.returncode}; see native.log")
            results[mode] = json.loads((args.output / "result.json").read_text())
        summary = compare_results(results["baseline"], results["overlap"])
        summary["elapsed_seconds"] = time.monotonic() - started
        verify_pins(plan)
        atomic_json(original_output / "summary.json", summary)
        atomic_json(original_output / "experiment_status.json", {"stage": summary["status"], "child_pid": None})
        print(json.dumps(summary, indent=2))
        return 0 if summary["status"] == "passed" else 1
    except BaseException as error:
        atomic_json(original_output / "experiment_status.json", {"stage": "failed", "child_pid": None, "error": repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout-root", type=Path, required=True)
    parser.add_argument("--saved-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1, choices=(0, 1))
    parser.add_argument("--render-pci")
    parser.add_argument("--seeds", type=int, nargs=3)
    parser.add_argument("--sac-blocks", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--worker", choices=("native", "sac"), help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("baseline", "overlap"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.checkout_root = args.checkout_root.resolve(strict=True)
    args.saved_config = args.saved_config.resolve(strict=True)
    args.output = args.output.absolute()
    if not 1 <= args.sac_blocks <= 20 or not 0 < args.timeout <= 180:
        parser.error("SAC blocks must be 1..20 and total watchdog must be <=180 seconds")
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.worker == "sac":
        sac_worker(args)
        return 0
    if args.worker == "native":
        native_worker(args)
        return 0
    return parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
