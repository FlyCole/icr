"""Bounded, disposable four-environment Motus/SAC integration diagnostic.

This is a new smoke recipe, not an override of a managed training proof. It
uses the pinned upstream RoboTwin vector wrapper through an isolated extension,
two GPU ranks, two environments per rank, and two real SAC collections. No
reward service or final evaluation is launched. Successful validation deletes
this smoke's controller, replay, and full decoder checkpoint.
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
import re
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "dca9ec682688821c42944eacd7f5dd9bfb15396f"
CONFIG = "robotwin_move_can_pot_motus_pi05_dsrl_simulator_noise20"
TASK = "move_can_pot"
DEFAULT_OUTPUT = ROOT / "outputs/diagnostics/robotwin_four_envs_20261123/sac"
EXTENSION = ROOT / "src/icl_reward/robotwin_upstream_probe.py"
BOOTSTRAP = ROOT / "scripts/train_motus_upstream_probe.py"

SPEC = importlib.util.spec_from_file_location(
    "four_env_queue_helpers", ROOT / "scripts/run_motus_click_bell_noise20_queue.py"
)
queue = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = queue
SPEC.loader.exec_module(queue)
noise, base = queue.noise, queue.base


def upstream_source() -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT / "third_party/robotwin"), "show",
         UPSTREAM + ":robotwin/envs/vector_env.py"],
        check=True, capture_output=True,
    ).stdout


def stage_path(out: Path) -> Path:
    return queue.stage_path("simulator", "smoke", out=out, task=TASK)


def stage_overrides(out: Path) -> tuple[str, ...]:
    return (*queue.stage_overrides("simulator", "smoke", out=out, task=TASK,
                                   low_gpu_memory=True),
            "env.train.total_num_envs=4",
            "env.train.task_config.single_thread_render=false")


def differences(expected, actual, path="", *, runtime=False):
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = expected.keys() if runtime else expected.keys() | actual.keys()
        return [item for key in sorted(keys) for item in differences(
            expected.get(key), actual.get(key),
            f"{path}.{key}" if path else key, runtime=runtime,
        )]
    return [] if expected == actual else [path]


def resolved_config(out: Path) -> tuple[dict, dict]:
    """Compose the diagnostic and compare it with the validated two-env smoke."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    baseline = queue.resolved_configs(
        out=out, task=TASK, methods=("simulator",), low_gpu_memory=True,
    )["simulator"]["smoke"]
    expected = copy.deepcopy(baseline)
    expected["env"]["train"]["total_num_envs"] = 4
    expected["env"]["train"]["task_config"]["single_thread_render"] = False
    environment = {"EMBODIED_PATH": str(ROOT / "third_party/rlinf/examples/embodiment"),
                   "REPO_PATH": str(ROOT / "third_party/rlinf"),
                   "ROBOTWIN_PATH": str(ROOT / "third_party/robotwin")}
    old = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)
    try:
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            cfg = OmegaConf.to_container(compose(
                config_name=CONFIG, overrides=list(stage_overrides(out)),
            ), resolve=True)
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    changed = differences(expected, cfg)
    if changed:
        raise RuntimeError("Unexpected four-env diagnostic config: " + ", ".join(changed))
    return cfg, baseline


def pci(value: str) -> str:
    match = re.fullmatch(r"([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-9a-f])",
                         value.lower())
    if not match:
        raise RuntimeError(f"Invalid physical GPU PCI identity: {value!r}")
    domain, bus, device, function = match.groups()
    return f"{int(domain, 16):04x}:{bus}:{device}.{function}"


def gpu_sample(child_sid=None) -> dict:
    """Sample all graphics/compute PIDs, retaining attribution and shared usage."""
    completed = subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True,
                               text=True, timeout=10, check=True)
    result = {"time_utc": noise.utc_now(), "gpus": []}
    for element in ET.fromstring(completed.stdout).findall("gpu"):
        processes = []
        for item in element.findall("processes/process_info"):
            pid_value = int(item.findtext("pid"))
            info = noise.process_info(pid_value)
            processes.append({
                "pid": pid_value, "type": item.findtext("type"),
                "used_memory": item.findtext("used_memory"),
                "owned_session": bool(child_sid and info and info["sid"] == child_sid),
            })
        result["gpus"].append({
            "uuid": element.findtext("uuid"), "pci": pci(element.attrib["id"]),
            "name": element.findtext("product_name"),
            "total_memory": element.findtext("fb_memory_usage/total"),
            "used_memory": element.findtext("fb_memory_usage/used"),
            "free_memory": element.findtext("fb_memory_usage/free"),
            "gpu_utilization": element.findtext("utilization/gpu_util"),
            "processes": processes,
        })
    if len(result["gpus"]) != 2:
        raise RuntimeError("This diagnostic requires the reference two-GPU host")
    return result


def require_fresh(out: Path):
    if not out.is_dir():
        raise RuntimeError("Prepare the dedicated NVMe output directory before launching")
    queue.require_fresh(out=out, task=TASK, methods=("simulator",))
    for name in ("diagnostic_run", "experiment_status.json", "validation_report.json",
                 "upstream_vector_env.py", "render_receipts", "gpu_memory_samples.jsonl"):
        if (out / name).exists():
            raise RuntimeError(f"Diagnostic destination is not fresh: {out / name}")


def collect_pins(bootstrap: Path) -> dict:
    pins = noise.collect_pins("simulator")
    paths = {Path(__file__), bootstrap, EXTENSION,
             ROOT / f"third_party/robotwin/envs/{TASK}.py",
             ROOT / "third_party/rlinf/rlinf/utils/dsrl_bootstrap.py"}
    paths.update(base.config_dependencies(ROOT / "configs" / (CONFIG + ".yaml")))
    pins.update({str(path): base.file_identity(path) for path in sorted(paths)})
    return pins


def preflight(args) -> dict:
    require_fresh(args.output_root)
    cfg, baseline = resolved_config(args.output_root)
    consumers = queue.deferred.source_consumers({
        "repo_root": str(ROOT),
        "stage_root": str(ROOT / "outputs/staged_rollout_defaults_20261105/repo"),
    })
    if consumers:
        raise RuntimeError("Other main-checkout experiments are active: " + json.dumps(consumers))
    pins = collect_pins(args.bootstrap_entrypoint)
    base.verify_pins(pins)
    source = upstream_source()
    return {
        "passed": True, "diagnostic_only": True, "task": TASK,
        "training_collections": 2, "episode_attempts_per_collection": 4,
        "episode_attempts": 8, "reward": "native_simulator_success",
        "reward_service_loaded": False, "final_evaluation": False,
        "upstream_vector_commit": UPSTREAM,
        "upstream_vector_sha256": hashlib.sha256(source).hexdigest(),
        "upstream_scope": "exact pinned vector wrapper; existing task/camera backend",
        "configuration": cfg, "matched_two_env_smoke": baseline,
        "config_differences": differences(baseline, cfg),
        "storage": base.require_storage(out=args.output_root),
        "initial_gpu_sample": gpu_sample(),
        "source_model_pins": pins,
        "lock_scope": "dedicated output lock plus cooperative diagnostic GPU lock; legacy queues use a process snapshot",
    }


def verify_render_receipts(directory: Path, expected_sha: str, gpu_inventory: dict) -> dict:
    def uuid_key(value):
        return value.lower().removeprefix("gpu-")

    gpu_pci = {uuid_key(gpu["uuid"]): gpu["pci"] for gpu in gpu_inventory["gpus"]}
    ranks = {}
    files = sorted(directory.glob("*.json"))
    for path in files:
        value = json.loads(path.read_text())
        rank = value.get("worker_rank")
        expected = pci(value.get("render_pci_expected", ""))
        actual = value.get("render_pci_actual")
        uuid = uuid_key(value.get("cuda_uuid", ""))
        if (type(rank) is not int or rank not in (0, 1) or value.get("num_envs") != 2
                or value.get("upstream_vector_sha256") != expected_sha
                or uuid not in gpu_pci or gpu_pci[uuid] != expected
                or not isinstance(actual, list) or len(actual) != 2
                or any(pci(item) != expected for item in actual)
                or value.get("pid", 0) < 1 or value.get("status") != "passed"
                or value.get("reset_count", 0) < 2
                or value.get("single_thread_render") is not False
                or Path(value.get("upstream_vector_path", "")) != directory.parent / "upstream_vector_env.py"
                or value.get("vector_class_source") != value.get("upstream_vector_path")):
            raise RuntimeError(f"Upstream wrapper/GPU/render ownership proof failed: {path}")
        if rank in ranks and uuid_key(ranks[rank]["cuda_uuid"]) != uuid:
            raise RuntimeError("A worker changed its physical render GPU")
        ranks[rank] = value
    if set(ranks) != {0, 1} or len({uuid_key(v["cuda_uuid"]) for v in ranks.values()}) != 2:
        raise RuntimeError("Need two ranks with two environments each on distinct physical GPUs")
    return {"receipts": [str(path) for path in files], "ranks": ranks,
            "four_environments_on_two_verified_physical_gpus": True}


def verify_smoke(out: Path, audit: dict) -> dict:
    import yaml

    directory = stage_path(out)
    saved = yaml.safe_load((directory / "tensorboard/config.yaml").read_text())
    changed = differences(audit["configuration"], saved, runtime=True)
    if changed:
        raise RuntimeError("Runtime diagnostic config drifted: " + ", ".join(changed))
    metrics = {}
    for tag in ("train/sac/critic_loss", "train/sac/actor_loss",
                "train/actor/grad_norm", "train/critic/grad_norm"):
        metrics[tag] = base.require_metric_series(
            base.scalar_series(directory, tag), tag, count=2,
            positive=tag.endswith("grad_norm"),
        )
    for tag, expected in (("env/num_trajectories", [4., 4.]),
                          ("train/actor/noise_event_dim", [640., 640.])):
        metrics[tag] = base.scalar_series(directory, tag)
        if metrics[tag] != expected:
            raise RuntimeError(f"Unexpected four-env smoke metric {tag}: {metrics[tag]}")
    checkpoint = queue.verify_checkpoint("simulator", smoke=True, out=out, task=TASK)
    return {
        "passed": True, "diagnostic_only": True, "metrics": metrics,
        "checkpoint": checkpoint,
        "rendering": verify_render_receipts(
            out / "render_receipts", audit["upstream_vector_sha256"], audit["initial_gpu_sample"],
        ),
        "model_load_evidence": noise.noise_load_evidence(
            directory.with_suffix(".log").read_text(), base.MODEL,
        ),
        "time_metrics": {tag: base.scalar_series(directory, tag) for tag in
                         ("time/step", "time/generate_rollouts", "time/actor_training")},
        "success_is_not_a_gate": True,
    }


def stop_owned(child):
    if child is None:
        return
    try:
        child.stop()
    except subprocess.TimeoutExpired:
        child.process.wait(timeout=30)
        if noise.session_members(child.pid):
            raise RuntimeError("Owned diagnostic workers survived reaping")


def dispose_checkpoint(out: Path) -> dict:
    checkpoint = queue.checkpoint_path("simulator", smoke=True, out=out, task=TASK)
    if checkpoint.is_symlink() or not checkpoint.resolve().is_relative_to(out.resolve()):
        raise RuntimeError("Refusing to remove a checkpoint outside this diagnostic")
    size = sum(path.stat().st_size for path in checkpoint.rglob("*") if path.is_file())
    shutil.rmtree(checkpoint)
    return {"path": str(checkpoint), "removed_bytes": size,
            "controller_replay_and_decoder_removed": not checkpoint.exists()}


def run(args) -> dict:
    require_fresh(args.output_root)
    child = None
    ray_path = None
    run_dir = args.output_root / "diagnostic_run"
    state = {"diagnostic_only": True, "supervisor_pid": os.getpid()}

    def status(stage, **details):
        state.update(stage=stage, updated_at_utc=noise.utc_now(), **details)
        base.write_json(args.output_root / "experiment_status.json", state)

    # Legacy launchers do not share the cooperative lock, so also require their
    # normal source-consumer audit. Never signal a process outside our session.
    with (ROOT / "outputs/.motus_gpu_experiment.lock").open("a") as gpu_lock, \
            (args.output_root / "experiment.lock").open("a") as output_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = preflight(args)
        run_dir.mkdir(exist_ok=False)
        try:
            with (args.output_root / "upstream_vector_env.py").open("xb") as handle:
                handle.write(upstream_source())
            snapshot = args.output_root / "upstream_vector_env.py"
            if hashlib.sha256(snapshot.read_bytes()).hexdigest() != audit["upstream_vector_sha256"]:
                raise RuntimeError("Pinned upstream wrapper changed during snapshot")
            audit["source_model_pins"][str(snapshot)] = base.file_identity(snapshot)
            (args.output_root / "render_receipts").mkdir(exist_ok=False)
            base.write_json(run_dir / "experiment_manifest.json", audit)
            environment = base.native_environment("m4")
            ray_path = Path(environment["RAY_TMPDIR"])
            environment.update({
                "RLINF_EXT_MODULE": "icl_reward.robotwin_upstream_probe",
                "ICR_ROBOTWIN_UPSTREAM_VECTOR": str(snapshot),
                "ICR_ROBOTWIN_UPSTREAM_SHA256": audit["upstream_vector_sha256"],
                "ICR_ROBOTWIN_RENDER_RECEIPTS": str(args.output_root / "render_receipts"),
                "SAPIEN_DISABLE_RAY_TRACING": "1",
            })
            command = [str(ROOT / "rlinf/bin/python"), "-u", str(args.bootstrap_entrypoint),
                       "--config-path", str(ROOT / "configs"), "--config-name", CONFIG,
                       *stage_overrides(args.output_root)]
            base.verify_pins(audit["source_model_pins"])
            log_path = stage_path(args.output_root).with_suffix(".log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("x") as log:
                child = noise.OwnedChild(subprocess.Popen(
                    command, cwd=ROOT / "third_party/rlinf", env=environment,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                ))
                base.write_json(run_dir / "launch.json", {
                    "argv": command, "child_pid": child.pid,
                    "child_identity": noise.process_info(child.pid),
                    "ray_tempdir": str(ray_path), "created_at_utc": noise.utc_now(),
                    "timeout_seconds": args.timeout_seconds,
                })
                started = time.monotonic()
                with (args.output_root / "gpu_memory_samples.jsonl").open("x") as samples:
                    while True:
                        elapsed = time.monotonic() - started
                        status("smoke", child_pid=child.pid, elapsed_seconds=elapsed,
                               log_path=str(log_path), **noise.log_progress(log_path))
                        try:
                            sample = gpu_sample(child.pid)
                        except (OSError, RuntimeError, subprocess.SubprocessError, ET.ParseError) as exc:
                            sample = {"time_utc": noise.utc_now(), "sample_error": str(exc)}
                        sample["elapsed_seconds"] = elapsed
                        samples.write(json.dumps(sample, allow_nan=False) + "\n")
                        samples.flush()
                        code = child.process.poll()
                        if code is not None:
                            break
                        if elapsed > args.timeout_seconds:
                            raise TimeoutError(f"Four-env SAC smoke exceeded {args.timeout_seconds}s")
                        time.sleep(2)
                stop_owned(child)
                child = None
                if code:
                    raise RuntimeError(f"Four-env SAC smoke exited {code}; see {log_path}")
            base.verify_pins(audit["source_model_pins"])
            status("validating", child_pid=None)
            # Worker receipts record canonical paths; outputs may be NVMe symlinks.
            report = verify_smoke(args.output_root.resolve(), audit)
            report.update(elapsed_seconds=time.monotonic() - started,
                          source_model_pins_verified=True,
                          gpu_samples=str(args.output_root / "gpu_memory_samples.jsonl"),
                          memory_sampling_note="Two-second samples; total usage includes unrelated GPU jobs")
            base.write_json(args.output_root / "validation_report.json", report)
            report["disposal"] = dispose_checkpoint(args.output_root)
            base.write_json(args.output_root / "validation_report.json", report)
            status("complete", validation_report=str(args.output_root / "validation_report.json"))
            return report
        except BaseException as exc:
            status("stopped" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise
        finally:
            stop_owned(child)
            if ray_path is not None:
                expected = Path(f"/dev/shm/mm-{os.getpid()}-m4")
                if ray_path != expected or ray_path.is_symlink():
                    raise RuntimeError("Unexpected diagnostic Ray cleanup path")
                if ray_path.exists():
                    shutil.rmtree(ray_path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-entrypoint", type=Path, default=BOOTSTRAP)
    parser.add_argument("--timeout-seconds", type=float, default=1200)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    args.output_root = args.output_root.absolute()
    args.bootstrap_entrypoint = args.bootstrap_entrypoint.absolute()
    if not math.isfinite(args.timeout_seconds) or not 60 <= args.timeout_seconds <= 3600:
        parser.error("timeout-seconds must be finite and between 60 and 3600")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.check_only:
        audit = preflight(args)
        print(json.dumps({key: value for key, value in audit.items()
                          if key not in {"configuration", "matched_two_env_smoke", "source_model_pins"}},
                         indent=2, allow_nan=False))
        return 0

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Diagnostic received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        print(json.dumps(run(args), indent=2, allow_nan=False))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Four-env diagnostic did not pass: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
