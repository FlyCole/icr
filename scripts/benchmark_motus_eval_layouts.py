"""Time two-GPU frozen Motus evaluation on a shared subset of held-out microwave scenes."""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal

import torch
import yaml

import run_motus_task_suite as suite
from rlinf.envs.sim.robotwin.seed_utils import partition_success_seeds


ROOT = suite.ROOT
TASK = "open_microwave"
RANKS = 2
EXTENSION = "icl_reward.eval_layout_probe"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene_plan(official, count, base_seed, lanes):
    if not lanes or len(set(lanes)) != len(lanes) or any(lane < 1 for lane in lanes):
        raise ValueError("Supply distinct positive scene counts per GPU")
    if not 0 < count <= len(official) or any(count % (RANKS * lane) for lane in lanes):
        raise ValueError("The scene budget must split into complete waves for every layout")
    if min(count // (RANKS * lane) for lane in lanes) < 2:
        raise ValueError("Need at least two waves per layout to measure warmed throughput")
    def partition(values, lane):
        return {rank: partition_success_seeds(torch.tensor(values), base_seed=base_seed, seed_offset=rank,
                    total_num_processes=RANKS, num_group=lane).tolist() for rank in range(RANKS)}
    official_parts = partition(official, 1)
    expected = {rank: seeds[:count // RANKS] for rank, seeds in official_parts.items()}
    # The smaller file is independently shuffled by the production wrapper.
    # Invert that shuffle so each rank sees its real production prefix.
    flat = expected[0] + expected[1]
    subset = [0] * count
    permutation = torch.randperm(count, generator=torch.Generator().manual_seed(base_seed))
    for target, index in zip(flat, permutation.tolist(), strict=True):
        subset[index] = target
    if any(partition(subset, lane) != expected for lane in lanes):
        raise RuntimeError("Layout changes the requested scene ID sequence")
    return subset, expected


def prepare(args):
    source = args.suite_root
    cfg_path = suite.config_path(source, TASK, "motus", "eval")
    cfg = yaml.safe_load(cfg_path.read_text())
    vector = source / "upstream_vector_env.py"
    pins = read(source / "source_pins.json")
    if str(cfg_path) not in pins or str(vector) not in pins:
        raise RuntimeError("Expected the original frozen configuration and renderer in the suite pins")
    suite.base.verify_pins(pins)
    suite.validate_config(cfg, TASK, "motus", "eval", envs=2, iterations=400, cap=1500)
    env = cfg["env"]["eval"]
    if (env["total_num_envs"], env["rollout_epoch"], env["group_size"], env["skip_intermediate_renders"],
        env["video_cfg"]["save_video"], env["auto_reset"], env["ignore_terminations"]) != (2, 75, 1, False, False, True, True):
        raise RuntimeError("Unexpected reference evaluation layout or observation/termination protocol")
    seed_path = suite.validated_eval_file(source, TASK)
    proof_path = seed_path.with_suffix(".validation.json")
    proof = read(proof_path)
    seeds = read(seed_path)[TASK]["success_seeds"]
    if (Path(env["seeds_path"]) != seed_path or not proof["passed"] or proof["task"] != TASK
        or proof["accepted_seeds"] != seeds or len(set(seeds)) != len(seeds) or len(seeds) != 150
        or proof["output_sha256"] != sha(seed_path)):
        raise RuntimeError("Held-out scene IDs differ from the native validation record")
    subset, expected = scene_plan(seeds, args.scenes, env["seed"], args.lanes)
    ref = {"task": TASK, "model": cfg["rollout"]["model"]["model_path"], "official_config": str(cfg_path),
           "official_config_sha256": sha(cfg_path), "validated_seeds_sha256": sha(seed_path),
           "validation_receipt": str(proof_path), "renderer_sha256": sha(vector),
           "scenes": args.scenes, "lanes_per_gpu": args.lanes, "expected_by_rank": expected}
    return cfg, vector, subset, expected, ref


class Stage:
    owned_process = suite.Suite.owned_process

    def __init__(self, root, out, lanes):
        self.root, self.out, self.lanes = root, out, lanes
        self.child = self.server = None
        self.state = {"supervisor_pid": os.getpid(), "lanes_per_gpu": lanes}

    def status(self, stage, **details):
        self.state.update(stage=stage, updated_at_utc=suite.noise.utc_now(), **details)
        suite.base.write_json(self.root / "status.json", self.state)


def evaluate(args, lane, reference, subset_path, expected, vector):
    from icl_reward.eval_layout_probe import validate_receipts

    out = args.output_root / f"lanes_{lane}"
    out.mkdir()
    render, evidence = out / "render_receipts", out / "scene_receipts"
    render.mkdir()
    evidence.mkdir()
    stage = Stage(args.output_root, out, lane)
    cfg = copy.deepcopy(reference)
    env_cfg = cfg["env"]["eval"]
    rounds = args.scenes // (RANKS * lane)
    env_cfg.update(total_num_envs=RANKS * lane, rollout_epoch=rounds, seeds_path=str(subset_path))
    env_cfg["video_cfg"]["video_base_dir"] = str(out / "video/eval")
    cfg["runner"]["logger"]["log_path"] = str(out)
    cfg_path = out / "eval.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    vector_sha = sha(vector)
    inventory = suite.probe.gpu_sample()
    env = suite.base.native_environment(f"evl{lane}")
    env.update(RLINF_EXT_MODULE=EXTENSION, ICR_EVAL_LAYOUT_RECEIPTS=str(evidence),
               ICR_ROBOTWIN_UPSTREAM_VECTOR=str(vector), ICR_ROBOTWIN_UPSTREAM_SHA256=vector_sha,
               ICR_ROBOTWIN_RENDER_RECEIPTS=str(render), SAPIEN_DISABLE_RAY_TRACING="1",
               PYTHONDONTWRITEBYTECODE="1")
    cmd = [str(ROOT / "rlinf/bin/python"), "-u", str(ROOT / "third_party/rlinf/evaluations/eval_embodied_agent.py"),
           "--config-path", str(out), "--config-name", "eval", f"hydra.run.dir={out}", "hydra.output_subdir=null"]
    log = out / "process.log"
    stage.status("starting", log_path=str(log))
    try:
        process = stage.owned_process(cmd, log, env, ROOT / "third_party/rlinf", f"eval/{lane}", timeout=3600)
    finally:
        # owned_process cleans its own child, including on interrupts/timeouts.
        # Only discard the dedicated short Ray directory once shutdown is verified.
        ray = Path(env["RAY_TMPDIR"])
        if stage.child is None and stage.state.get("stage", "").endswith("_exited") and ray.exists():
            shutil.rmtree(ray)
    actual = yaml.safe_load((out / "tensorboard/config.yaml").read_text())
    if suite.legacy.arm.differences(cfg, actual, runtime=True):
        raise RuntimeError(f"Resolved configuration changed in {out}")
    n = suite.base.scalar_series(out, "eval/num_trajectories")
    rates = suite.base.scalar_series(out, "eval/success_once")
    if n != [float(args.scenes)] or len(rates) != 1:
        raise RuntimeError(f"Expected {args.scenes} completed, scored scenes; got counts {n}, rates {rates}")
    measurements = validate_receipts(evidence, expected_by_rank=expected, lanes=lane, task=TASK)
    successes = measurements["successes"]
    if measurements["episodes"] != args.scenes or not math.isclose(rates[0], successes / args.scenes, abs_tol=1e-6):
        raise RuntimeError("Native episode receipts disagree with RLInf final evaluation")
    rendering = suite.legacy.eight.verify_render_receipts(render, vector_sha, inventory,
                    num_envs_per_rank=lane, minimum_resets=rounds, source_path=vector)
    checkpoint = Path(cfg["rollout"]["model"]["model_path"])
    loaded = suite.base.load_evidence(log.read_text(errors="replace"), checkpoint, method=None)
    seconds = measurements["elapsed_seconds"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise RuntimeError(f"Invalid measured evaluation duration {seconds}")
    result = dict(passed=True, task=TASK, lanes_per_gpu=lane, total_envs=lane * RANKS, rounds=rounds,
                  scenes=args.scenes, successes=successes, evaluation_seconds=seconds,
                  scenes_per_minute=60 * args.scenes / seconds, wall_seconds=process["wall_seconds"],
                  steady_seconds_per_scene=measurements["steady_seconds_per_scene"],
                  total_executed_actions=measurements["total_executed_actions"],
                  scene_measurements=measurements, renderer_placement=rendering, model_evidence=loaded,
                  diagnostic_config_sha256=sha(cfg_path))
    suite.base.write_json(out / "measurements.json", result)
    return result


def scene_identity(result):
    return {row["requested_seed"]: (row["actual_seed"], row["instruction"], row["scene"])
            for row in result["scene_measurements"]["scene_evidence"]}


def run(args):
    cfg, vector, seeds, expected, ref = prepare(args)
    if args.check_only:
        print(json.dumps(ref, indent=2))
        return
    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupt)
    root = args.output_root
    with (ROOT / "outputs/.motus_gpu_experiment.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(args.suite_root / "experiment_status.json")["stage"] != "stopped":
            raise RuntimeError("Pause the production queue before GPU benchmarking")
        root.mkdir(parents=True, exist_ok=False)
        def progress(message):
            with (root / "progress.log").open("a") as log:
                log.write(f"[{suite.noise.utc_now()}] {message}\n")
            print(message, flush=True)
        suite.base.write_json(root / "protocol.json", ref)
        subset_path = root / "seeds.json"
        suite.base.write_json(subset_path, {TASK: {"success_seeds": seeds}})
        completed = {}
        failures = {}
        try:
            for lane in args.lanes:
                progress(f"Starting {lane} scenes/GPU, {RANKS*lane} scenes concurrently")
                try:
                    result = evaluate(args, lane, cfg, subset_path, expected, vector)
                    if completed and scene_identity(result) != scene_identity(next(iter(completed.values()))):
                        raise ValueError("Accepted native seeds, scene metadata, or instructions differ between layouts")
                    completed[lane] = result
                    progress(f"Verified {lane} scenes/GPU: {args.scenes} scenes in {result['evaluation_seconds']:.1f}s")
                except Exception as error:
                    failures[lane] = repr(error)
                    progress(f"Failed {lane} scenes/GPU: {error}")
                    if "session remains live" in str(error):
                        raise
            summary = {"protocol": ref, "failures": failures, "cases": []}
            for lane, res in completed.items():
                summary["cases"].append({key: value for key, value in res.items()
                                         if key not in ("renderer_placement", "scene_measurements", "model_evidence")})
            ranked = sorted(completed, key=lambda k: completed[k]["evaluation_seconds"])
            summary["fastest_tested_lanes_per_gpu"] = ranked[0] if ranked else None
            summary["fastest_direct_150_layout_lanes_per_gpu"] = next((k for k in ranked if 150 % (RANKS*k) == 0), None)
            suite.base.write_json(root / "summary.json", summary)
            state = "complete" if not failures else "complete_with_failures"
            suite.base.write_json(root / "status.json", {"stage": state, "failures": failures, "pid": os.getpid()})
            progress(state)
            if failures:
                raise SystemExit(1)
        except KeyboardInterrupt:
            suite.base.write_json(root / "status.json", {"stage": "stopped", "pid": os.getpid()})
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-root", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--scenes", type=int, default=24)
    p.add_argument("--lanes", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    # Match path spelling in the existing archived suite/pin identities.
    args.suite_root = args.suite_root.absolute()
    args.output_root = args.output_root.absolute()
    run(args)


if __name__ == "__main__":
    main()
