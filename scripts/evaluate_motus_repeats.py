"""Repeat final RoboTwin policy evaluations. Edit the settings below, then run

    ./rlinf/bin/python scripts/evaluate_motus_repeats.py --check
    ./rlinf/bin/python -u scripts/evaluate_motus_repeats.py

To follow an existing run from another terminal:
    watch -n 3 ./rlinf/bin/python scripts/evaluate_motus_repeats.py --progress

Each task has three sets of 150 distinct held-out scene IDs. Set 0 borrows
directly verified historical IDs and the native expert fills any gaps. Sets 1
and 2 reuse earlier native validation work. All policies must load the exact
published IDs. The policy RNG seed and evaluation width stay fixed.
results.csv holds one row per task, method and scene set. summary.csv gives the
mean and sample standard deviation of success rate across completed scene sets.
Each trial's episodes.csv lists all 150 requested and observed scene IDs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager, nullcontext
import csv
import fcntl
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import yaml

# ----------------------------- Edit here ----------------------------------
TASKS = ("shake_bottle", "place_a2b_right", "click_alarmclock")
METHODS = ("motus", "simulator", "icon", "robometer")
SCENE_SET_SEEDS = (0, 1, 2)
POLICY_SEED = 0        # Fixed across all scene sets. Frozen Motus uses Gaussian noise.
DSRL_NOISE = "policy"  # Official deterministic mean. "sample" is an optional comparison.
SCENES_PER_GPU = 4     # Two GPUs. Supported values: 1, 2, 3, 4.
VALIDATION_WORKERS = 2  # Each new scene set can use its own GPU.
ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "outputs/experiments/motus_50tasks/batch01_20261125"
HISTORICAL_BANK = ROOT / "configs/robotwin_eval_scenes"
SCENE_BANK = ROOT / "configs/robotwin_eval_scenes_distinct"
LEGACY_OUTPUT = ROOT / "outputs/motus_eval_repeats"
PREVIOUS_OUTPUT = ROOT / "outputs/motus_eval_shared_sets"
OUTPUT = ROOT / "outputs/motus_eval_distinct_sets"
# --------------------------------------------------------------------------

EPISODES = 150
MAX_CANDIDATES = 3000
RESULT_FIELDS = ("task", "method", "noise", "scene_set_seed", "policy_seed", "successes", "episodes",
                 "success_rate", "unique_actual_scenes", "reset_fallbacks", "seconds",
                 "scenes_per_gpu", "checkpoint", "attempt")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def writing_directory(directory, *, wait=True):
    """Coordinate writers of the same trial or the same pair of result CSVs."""
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another evaluator is writing this trial: {directory}") from error
        yield
    finally:
        os.close(descriptor)


def write_csv(path, rows, fields):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def register():
    """RLInf imports this same file inside its workers via RLINF_EXT_MODULE."""
    from icl_reward import eval_layout_final

    eval_layout_final.register()
    if os.environ.get("GROUP_NAME") != "RolloutGroup":
        return
    from rlinf.models.embodiment.openpi.tasks.dsrl import Pi0DSRL
    from rlinf.models.embodiment.openpi.tasks.eval import Pi0Eval
    from rlinf.utils.utils import seed_everything

    noise = os.environ["ICR_REPEAT_NOISE"]
    cls = Pi0Eval if noise == "native" else Pi0DSRL
    predict = cls.predict_action_batch
    if getattr(predict, "_repeat_seed_hook", False):
        return
    initialized = False

    @functools.wraps(predict)
    def seeded_predict(self, env_obs, mode="eval", **kwargs):
        nonlocal initialized
        if not initialized:
            if mode != "eval" or (noise != "native" and self.dsrl_cfg.eval_noise_mode != noise):
                raise RuntimeError("Unexpected rollout mode in an evaluation-only trial")
            rank = int(os.environ["RANK"])
            effective_seed = 2 * int(os.environ["ICR_REPEAT_SEED"]) + rank
            seed_everything(effective_seed)
            path = Path(os.environ["ICR_EVAL_LAYOUT_RECEIPTS"]) / f"seed_{rank}.json"
            path.write_text(json.dumps(dict(rank=rank, seed=effective_seed, noise=noise)))
            initialized = True
        return predict(self, env_obs, mode=mode, **kwargs)

    seeded_predict._repeat_seed_hook = True
    cls.predict_action_batch = seeded_predict


def policy_owner(suite, task, method):
    continuation = Path(read(BATCH / "active_continuation.json")["execution_root"])
    owners = [root for root in (BATCH, continuation)
              if (suite.stage_directory(root, task, method, "eval") / "completed.json").is_file()]
    if len(owners) != 1:
        raise ValueError(f"{task}/{method} needs exactly one completed source evaluation; found {owners}")
    return owners[0]


def load_policy(suite, task, method):
    owner = policy_owner(suite, task, method)
    path = suite.config_path(owner, task, method, "eval")
    cfg = yaml.safe_load(path.read_text())
    env = cfg["env"]["eval"]
    receipt = read(suite.stage_directory(owner, task, method, "eval") / "completed.json")
    table = Path(env["seeds_path"])
    seeds = read(table)[task]["success_seeds"]
    split = read(table.with_suffix(".validation.json"))
    checkpoint = Path(cfg["rollout"]["model"]["model_path"])
    if (not receipt["passed"] or receipt["config_sha256"] != sha(path)
            or receipt["checkpoint"] != str(checkpoint) or receipt["episodes"] != EPISODES
            or not cfg["runner"]["only_eval"] or cfg["reward"]["use_reward_model"]):
        raise ValueError(f"Unexpected evaluation config or checkpoint for {task}/{method}")
    if (not split["passed"] or split["output_sha256"] != sha(table)
            or split["accepted_seeds"] != seeds or len(seeds) != len(set(seeds)) or len(seeds) != EPISODES):
        raise ValueError(f"Invalid held-out scene table for {task}")
    if method == "motus":
        weights = checkpoint / "model.safetensors"
        identity = read(owner / "source_pins.json")[str(weights)]
    else:
        training = read(suite.stage_directory(owner, task, method, "train") / "completed.json")
        proof = training["checkpoint_validation"]
        if not training["passed"] or not proof["passed"] or proof["checkpoint"] != str(checkpoint):
            raise ValueError(f"Unexpected training checkpoint for {task}/{method}")
        weights = checkpoint / "actor/model_state_dict/full_weights.pt"
        identity = proof["full_weights_identity"]
    if suite.base.file_identity(weights, hash_contents="sha256" in identity) != identity:
        raise ValueError(f"Saved weights changed: {weights}")
    vector = owner / "upstream_vector_env.py"
    inputs = dict(config_sha256=sha(path), checkpoint=str(checkpoint), weights=identity,
                  original_held_out_sha256=sha(table), renderer_sha256=sha(vector))
    return cfg, owner, vector, inputs


def candidate_sets(task, excluded, splits_to_build=None):
    """Choose potential scene IDs without replacement across all sets of this task."""
    used = set(excluded)
    splits = {}
    # Reproduce the old streams in order, even if only set 2 is requested.
    selected = SCENE_SET_SEEDS if splits_to_build is None else splits_to_build
    for seed in range(1, max(selected) + 1):
        rng = random.Random(f"motus-eval-scenes-v1/{task}/{seed - 1}")
        candidates = []
        while len(candidates) < MAX_CANDIDATES:
            scene = rng.randrange(500_000_000, 2_000_000_000)
            if scene not in used:
                candidates.append(scene)
                used.add(scene)
        if seed in selected:
            splits[seed] = candidates
    return splits


def distinct_plan(task, history, training, upstream):
    """Reserve the existing random streams first so their receipts remain reusable."""
    _, requested, overrides = history
    actual = [overrides.get(seed, seed) for seed in requested]
    borrowed = [seed for seed, seen in zip(requested, actual) if seed == seen]
    excluded = set(training).union(requested, actual)
    pools = candidate_sets(task, excluded, (1, 2))
    if len(borrowed) == EPISODES:
        return borrowed, pools

    reserved = set(training).union(borrowed, *pools.values())
    # Retry the scenes that were only seen through fallback, directly by their
    # actual seed. Previously unstable requests are excluded from the reserve.
    candidates = list(dict.fromkeys(seed for seed in actual if seed not in reserved))
    unavailable = excluded.union(reserved, candidates)
    for seed in upstream:
        if seed not in unavailable:
            candidates.append(seed)
            unavailable.add(seed)
    rng = random.Random(f"motus-distinct-held-out-v1/{task}/0")
    while len(candidates) < MAX_CANDIDATES:
        seed = rng.randrange(500_000_000, 2_000_000_000)
        if seed not in unavailable:
            candidates.append(seed)
            unavailable.add(seed)
    return borrowed, {0: candidates[:MAX_CANDIDATES], **pools}


def _load_set(directory, task, split, excluded):
    table = directory / "held_out.json"
    proof = read(directory / "provenance.json")
    ids = read(table)[task]["success_seeds"]
    overrides = {int(k): v for k, v in proof["actual_seed_overrides"].items()}
    sources = {"historical_suite", "historical_and_native_expert"} if split == 0 else {"native_expert_verified"}
    if (proof["schema_version"] != 1 or proof["task"] != task or proof["set_id"] != split
            or proof["episodes"] != EPISODES or proof["provenance"] not in sources
            or proof["held_out_sha256"] != sha(table) or len(ids) != EPISODES
            or any(type(s) is not int or s < 0 for s in ids) or len(set(ids)) != len(ids)
            or not overrides.keys() <= set(ids) or (proof["provenance"] != "historical_suite" and overrides)
            or any(type(v) is not int or v < 0 for v in overrides.values())
            or set(excluded).intersection(ids + list(overrides.values()))):
        raise ValueError(f"Invalid frozen scene set: {directory}")
    return table, ids, overrides


def read_scene_set(bank, task, split, excluded=()):
    return _load_set(bank / task / f"set_{split}", task, split, excluded)


def publish_scene_set(bank, task, split, source_path, provenance):
    """Publish a checked table and its metadata together; never replace a bank entry."""
    directory = bank / task / f"set_{split}"
    directory.parent.mkdir(parents=True, exist_ok=True)
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
            entry = Path(temp) / "entry"
            entry.mkdir()
            shutil.copyfile(source_path, entry / "held_out.json")
            (entry / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
            _load_set(entry, task, split, ())
            try:
                entry.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    saved = read_scene_set(bank, task, split)
    if sha(saved[0]) != sha(source_path) or read(directory / "provenance.json") != provenance:
        raise ValueError(f"Different scenes or provenance already published at {directory}")
    return saved


def validate_episode_ids(scenes, allowed_overrides):
    for s in scenes:
        requested = s["requested_seed"]
        expected = allowed_overrides.get(requested, requested)
        if s["actual_seed"] != expected:
            raise ValueError(f"Requested scene {requested} should reset to {expected}, got {s['actual_seed']}")


def available_sets(bank, task, training):
    """Only admit distinct scene sets that can be evaluated with exact resets."""
    used = set(training)
    result = {}
    for split in (0, 1, 2):
        if not (bank / task / f"set_{split}").exists():
            continue
        table, seeds, mapping = read_scene_set(bank, task, split, used)
        if mapping:
            raise ValueError(f"{task} set {split} permits scene substitutions; use the distinct scene bank.")
        used.update(seeds)
        result[split] = table, seeds, mapping
    return result


def historical_inputs(suite, task, owner, training):
    original = suite.validated_eval_file(owner, task)
    validation = original.with_suffix(".validation.json")
    history = read_scene_set(HISTORICAL_BANK, task, 0, training)
    proof = read(history[0].parent / "provenance.json")
    receipt = read(validation)
    if (proof["original_validation_sha256"] != sha(validation) or sha(history[0]) != sha(original)
            or receipt.get("passed") is not True or receipt["output_sha256"] != sha(original)
            or receipt["accepted_seeds"] != history[1]):
        raise ValueError(f"{task}: historical scene bank differs from its archived validation")
    return history


def check_distinct_sources(cached, borrowed, pools, history):
    for split, (table, ids, _) in cached.items():
        if split == 0:
            if ids[:len(borrowed)] != borrowed:
                raise ValueError(f"Historical direct matches changed at {table}")
            added = ids[len(borrowed):]
            if added:
                proof = read(table.parent / "provenance.json")
                if (proof["provenance"] != "historical_and_native_expert"
                        or proof["historical_provenance_sha256"] != sha(history[0].parent / "provenance.json")
                        or proof["borrowed_ids"] != borrowed or proof["native_expert_ids"] != added):
                    raise ValueError(f"Missing distinct set-0 provenance at {table}")
        else:
            added = ids
        if added and not set(added).issubset(pools[split]):
            raise ValueError(f"Scenes outside the assigned candidate stream at {table}")


def progress_line(log):
    """Report only completed native scenes. Both ranks can finish waves at different times."""
    if log.name == "process.log":
        attempt = log.parent
        scene_ids = set()
        for receipt in (attempt / "scenes").glob("rank_*.jsonl"):
            with receipt.open("rb") as rows:
                for row in rows:
                    if row.endswith(b"\n"):  # A writer can still be appending the last row.
                        scene_ids.update(s["requested_seed"] for s in json.loads(row)["scenes"])
        # Spare lanes in the final wave reuse an earlier requested ID.
        count = len(scene_ids)
        split = attempt.parent
        method = split.parent.parent
        label = f"Evaluating {method.parent.name} / {method.name} / {split.name}"
        unit = "episodes"
    else:
        split = log.parent
        note = read(split / "work.json") if (split / "work.json").exists() else {}
        work = Path(note.get("directory", split))
        state_file = work / "validation/state.json"
        state = read(state_file) if state_file.exists() else {}
        borrowed = note.get("borrowed", 0)
        count = borrowed + len(state.get("accepted_seeds", []))
        label = f"Preparing {split.parent.name} / {split.name}"
        unit = f"scenes ({borrowed} borrowed, {len(state.get('checks', []))} candidates checked)"
    filled = 20 * count // EPISODES
    return f"{label} [{'#' * filled}{'.' * (20 - filled)}] {count}/{EPISODES} {unit}"


def show_progress(output, task=None):
    """Show the most recently active stage in the requested task scope."""
    pattern = task or "*"
    logs = list(output.glob(f"scene_sets/{pattern}/set_*/validation_*.log"))
    logs.extend(output.glob(f"trials/{pattern}/*/*/set_*/attempt_*/process.log"))
    if logs:
        latest = max(logs, key=lambda path: path.stat().st_mtime_ns)
        if latest.name == "process.log":
            print(progress_line(latest))
        else:
            for directory in sorted(latest.parent.parent.glob("set_*")):
                files = list(directory.glob("validation_*.log"))
                if files:
                    print(progress_line(max(files, key=lambda path: path.stat().st_mtime_ns)))
    else:
        print(f"No validation or evaluation logs yet in {output}")
    finished = sum(1 for _ in output.glob(f"trials/{pattern}/*/*/set_*/result.json"))
    print(f"Verified policy evaluations: {finished}")


def run_process(suite, command, log, env, cwd, cancel=None):
    """Run one eval or seed validator in its own session and clean up its workers."""
    print(f"  log: {log}", flush=True)
    start = time.monotonic()
    child = None
    previous = None
    terminal = sys.stdout.isatty() and cancel is None
    try:
        with log.open("x") as out:
            child = suite.noise.OwnedChild(subprocess.Popen(
                command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True))
        while True:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Stopping sibling validator")
            code = child.process.poll()
            line = progress_line(log)
            if line != previous:
                print(line, end="\r" if terminal else "\n", flush=True)
                previous = line
            if code is not None:
                break
            try:
                child.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        if code != 0:
            raise RuntimeError(f"Process failed; see {log}")
    finally:
        if terminal and previous is not None:
            print(flush=True)
        if child is not None:
            child.stop()
        shutil.rmtree(env["RAY_TMPDIR"], ignore_errors=True)
    return time.monotonic() - start


def checked_scene_setup(setup, receipt_path, identity):
    """Check each scene on its owning thread, including scenes recreated after reset."""
    observed = False

    @functools.wraps(setup)
    def setup_scene(task, *args, **kwargs):
        nonlocal observed
        result = setup(task, *args, **kwargs)
        try:
            actual = task.scene.render_system.device.pci_string.lower()
            if actual != identity["render_pci_expected"]:
                raise ValueError(f"expected {identity['render_pci_expected']}, got {actual}")
            if not observed:
                import prepare_motus_suite_seeds as validator
                validator.atomic_json(receipt_path, dict(identity, render_pci_actual=actual, passed=True))
                observed = True
        except Exception as error:
            # The native expert catches ordinary exceptions as infeasible candidate scenes.
            # Placement or receipt failures apply to the worker itself.
            raise SystemExit(f"Scene-validator placement check failed: {error}") from error
        return result

    return setup_scene


def validation_identity(validator, settings, target):
    """Use the original identity for full sets; bind a top-up scan to its exact target."""
    if type(target) is not int or not 1 <= target <= EPISODES:
        raise ValueError(f"Validation target must be an integer from 1 to {EPISODES}")
    return dict(validator.state_identity(settings), target=target)


def validation_receipt(validator, settings, identity, target):
    if identity["target"] != target:
        raise ValueError("The requested validation count differs from the input identity")
    if target == EPISODES:
        return validator.completed_receipt(settings, identity)
    receipt_path = settings.output.with_suffix(".validation.json")
    if not receipt_path.exists():
        return None
    receipt = read(receipt_path)
    accepted = validator.read_seeds(settings.output, settings.task)
    state = read(settings.state_dir / "state.json")
    candidates = set(validator.read_seeds(settings.candidate_eval, settings.task))
    training = set(validator.read_seeds(settings.train_seeds, settings.task))
    native = [row for row in state["checks"] if row.get("accepted")]
    if (receipt.get("passed") is not True or receipt.get("provenance") != "native_expert_verified"
            or receipt.get("task") != settings.task or receipt.get("identity") != identity
            or len(accepted) != target or receipt.get("episodes") != target
            or receipt.get("accepted_seeds") != accepted or receipt.get("output_sha256") != sha(settings.output)
            or state.get("identity") != identity or state.get("phase") != "complete"
            or state.get("accepted_seeds") != accepted or receipt.get("checks_completed") != len(state["checks"])
            or [row["requested_seed"] for row in native] != accepted
            or any(row.get("actual_seed") != row["requested_seed"]
                   or not validator.seed_result(row["requested_seed"], row)["accepted"] for row in native)
            or not set(accepted).issubset(candidates) or training.intersection(accepted)):
        raise RuntimeError(f"Frozen validation top-up differs from its native proofs: {receipt_path}")
    return receipt


def _run_validation_scan(validator, settings, target):
    if target == EPISODES:
        return validator.worker(settings)
    identity = validation_identity(validator, settings, target)
    with validator.exclusive(settings.state_dir / ".validation.lock"):
        checker = validator.NativeExpertChecker(settings)
        try:
            return validator.validate_candidates(
                task=settings.task, candidates=validator.read_seeds(settings.candidate_eval, settings.task),
                training=validator.read_seeds(settings.train_seeds, settings.task), output=settings.output,
                state_dir=settings.state_dir, identity=identity, checker=checker, target=target,
                max_attempts=settings.max_attempts, max_seconds=settings.max_seconds)
        finally:
            checker.close()


def _run_parallel_validation_scan(validator, settings, target, width):
    """One writer commits checks in the original candidate order for this set."""
    from motus_scene_prefetch import OrderedExpertPool

    identity = validation_identity(validator, settings, target)
    candidates = validator.read_seeds(settings.candidate_eval, settings.task)
    training = validator.read_seeds(settings.train_seeds, settings.task)
    ordered = validator.candidate_stream(candidates, set(training), settings.max_attempts)
    with validator.exclusive(settings.state_dir / ".validation.lock"):
        state_path = settings.state_dir / "state.json"
        state = read(state_path) if state_path.exists() else None
        if state is not None and state.get("identity") != identity:
            raise RuntimeError("Seed validation inputs changed; refusing incompatible resume")
        cursor = state["next_candidate_index"] if state is not None else 0
        if type(cursor) is not int or not 0 <= cursor <= len(ordered):
            raise RuntimeError(f"Invalid saved candidate index in {state_path}")
        accepted = len(state["accepted_seeds"]) if state is not None else 0
        pool = (OrderedExpertPool(settings, ordered, cursor, min(width, len(ordered) - cursor))
                if accepted < target and cursor < len(ordered) else nullcontext())
        with pool as checker:
            return validator.validate_candidates(
                task=settings.task, candidates=candidates, training=training, output=settings.output,
                state_dir=settings.state_dir, identity=identity, checker=checker, target=target,
                max_attempts=settings.max_attempts, max_seconds=settings.max_seconds)


@contextmanager
def _native_placement(args):
    import prepare_motus_suite_seeds as validator
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the UUID of one physical GPU")
    os.environ["LOCAL_RANK"] = "0"
    os.environ["SAPIEN_DISABLE_RAY_TRACING"] = "1"
    import torch
    from icl_reward.robotwin_upstream_probe import _physical_device

    cuda_uuid, pci = _physical_device(torch)
    if torch.cuda.device_count() != 1 or visible[4:].lower() != cuda_uuid.lower().removeprefix("gpu-"):
        raise RuntimeError(f"CUDA assignment mismatch: requested {visible}, found {cuda_uuid}")

    import sapien
    from sapien.pysapien.render import SapienRenderer

    sapien.render.set_global_config(max_num_materials=50000, max_num_textures=50000)
    # Keep the explicitly selected Vulkan engine alive across native scene recreation.
    keeper = SapienRenderer(sapien.Device("pci:" + pci))
    sys.path.insert(0, str(validator.ROOT / "third_party/robotwin"))
    from envs._base_task import Base_Task

    proof = args.state_dir / f"placement-{os.getpid()}.json"
    identity = dict(task=args.task, pid=os.getpid(), cuda_uuid=visible,
                    render_pci_expected=pci, validator_sha256=validator.sha256_file(validator.__file__),
                    wrapper_sha256=validator.sha256_file(__file__), worker_started_utc=validator.utc_now())
    original = Base_Task.setup_scene
    Base_Task.setup_scene = checked_scene_setup(original, proof, identity)
    try:
        yield proof
    finally:
        Base_Task.setup_scene = original
        del keeper


def run_native_worker(args, target=EPISODES):
    import prepare_motus_suite_seeds as validator

    width = int(os.environ.get("ICR_REPEAT_CANDIDATES_PER_SET", "1"))
    if width < 1:
        raise ValueError("ICR_REPEAT_CANDIDATES_PER_SET must be positive")
    if width > 1:
        return _run_parallel_validation_scan(validator, args, target, width)
    with _native_placement(args) as proof:
        result = _run_validation_scan(validator, args, target)
        if not proof.is_file():
            raise RuntimeError("Native expert completed without a scene-placement receipt")
        return result


@contextmanager
def _pipe_expert(argv):
    import prepare_motus_suite_seeds as validator

    args = validator.parse_args(argv)
    with _native_placement(args) as placement, closing(validator.NativeExpertChecker(args)) as native:
        def score(seed):
            proof = native(seed)
            if proof["setup_demo_success"] and not placement.is_file():
                raise RuntimeError("Native expert completed scene setup without a placement receipt")
            return proof
        yield score


def scene_validator_main(argv):
    """Use the original expert and its watchdog, with physical renderer placement in each child."""
    import prepare_motus_suite_seeds as validator

    args = validator.parse_args(argv)
    # The watchdog launches a fresh Python process on each retry; all inherit this target.
    target = int(os.environ.get("ICR_REPEAT_VALIDATION_TARGET", str(EPISODES)))
    if not 1 <= target <= EPISODES:
        raise ValueError(f"Validation target must be between 1 and {EPISODES}")
    if args.native_worker:
        run_native_worker(args, target)
        return
    args.state_dir.mkdir(parents=True, exist_ok=True)
    # The unchanged watchdog starts "<its own file> --native-worker". Redirect only
    # that launch to this file; the child imports the original validation/identity code.
    original_file = validator.__file__
    try:
        validator.__file__ = str(Path(__file__).resolve())
        validator.supervise(args)
    finally:
        validator.__file__ = original_file


def prepare_scenes(suite, task, directory, owner, candidates, cap, bank, split, gpu, cancel,
                   borrowed=(), history=None):
    """Reuse a completed legacy stream or resume its validator at its original paths."""
    import prepare_motus_suite_seeds as validator

    directory.mkdir(parents=True, exist_ok=True)
    target = EPISODES - len(borrowed)
    source_note = directory / "work.json"
    payload = {task: {"task_name": task, "success_seeds": candidates}}
    work = directory
    if source_note.is_file():
        work = Path(read(source_note)["directory"])
    elif split > 0:
        previous = PREVIOUS_OUTPUT / "scene_sets" / task / f"set_{split}"
        legacy = LEGACY_OUTPUT / "scene_sets" / task / f"set_{split - 1}"
        if (previous / "work.json").is_file():
            previous = Path(read(previous / "work.json")["directory"])
        for prior in (previous, legacy):
            if (prior / "candidates.json").is_file() and read(prior / "candidates.json") == payload:
                work = prior
                break
    if not source_note.is_file():
        validator.atomic_json(source_note, {"directory": str(work), "borrowed": len(borrowed)})
    candidate_file, held_out = work / "candidates.json", work / "held_out.json"
    training = suite.seed_files(owner)[0]
    if not candidate_file.exists():
        validator.atomic_json(candidate_file, payload)
    if read(candidate_file) != payload:
        raise ValueError(f"Different scene-set settings at {candidate_file}; choose a fresh --output.")
    args = ["--task", task, "--candidate-eval", str(candidate_file), "--train-seeds", str(training),
            "--output", str(held_out), "--state-dir", str(work / "validation"),
            "--max-actions", str(cap), "--max-attempts", str(len(candidates))]
    settings = validator.parse_args(args)
    identity = validation_identity(validator, settings, target)
    receipt = validation_receipt(validator, settings, identity, target)
    if receipt is None:
        print(f"Validating {task} set {split} on {gpu}", flush=True)
        cmd = [str(ROOT / "rlinf/bin/python"), "-u", str(Path(__file__).resolve()), "--scene-validator", *args]
        env = suite.base.native_environment(f"set{split}")
        env.update(CUDA_VISIBLE_DEVICES=gpu, LOCAL_RANK="0", SAPIEN_DISABLE_RAY_TRACING="1",
                   ICR_REPEAT_VALIDATION_TARGET=str(target))
        run_process(suite, cmd, directory / f"validation_{time.time_ns()}.log", env, ROOT, cancel)
        receipt = validation_receipt(validator, settings, identity, target)
    if receipt is None or receipt["provenance"] != "native_expert_verified":
        raise ValueError(f"Missing native expert proof for {held_out}")
    seeds = receipt["accepted_seeds"]
    if len(set(seeds)) != target or not set(seeds).issubset(candidates) or set(seeds).intersection(borrowed):
        raise ValueError(f"Unexpected accepted scene IDs in {held_out}")
    provenance = dict(schema_version=1, task=task, set_id=split, episodes=EPISODES,
                      held_out_sha256=sha(held_out), provenance="native_expert_verified",
                      actual_seed_overrides={},
                      candidate_sha256=sha(candidate_file), training_sha256=sha(training),
                      validator_sha256=sha(Path(validator.__file__)),
                      validation_receipt_sha256=sha(held_out.with_suffix(".validation.json")))
    if split == 0:
        combined = directory / "combined.json"
        validator.atomic_json(combined, {task: {"task_name": task, "success_seeds": [*borrowed, *seeds]}})
        provenance.update(provenance="historical_and_native_expert", held_out_sha256=sha(combined),
                          borrowed_ids=list(borrowed), native_expert_ids=seeds,
                          historical_provenance_sha256=sha(history[0].parent / "provenance.json"))
        return publish_scene_set(bank, task, split, combined, provenance)
    provenance["candidate_stream"] = split - 1
    return publish_scene_set(bank, task, split, held_out, provenance)


def prepare_new_sets(suite, task, output, owner, pools, cap, bank, workers, borrowed=(), history=None):
    """Independent validation state per split and one set at a time on each GPU."""
    missing = [split for split in pools if not (bank / task / f"set_{split}").is_dir()]
    if not missing:
        return
    devices = [item["uuid"] for item in suite.probe.gpu_sample()["gpus"]][:workers]
    if len(set(devices)) != workers:
        raise ValueError("Cannot assign the requested validation workers to different GPUs")
    cancel = threading.Event()

    def validate_on_gpu(gpu, splits):
        for split in splits:
            if cancel.is_set():
                return
            prepare_scenes(suite, task, output / "scene_sets" / task / f"set_{split}",
                           owner, pools[split], cap, bank, split, gpu, cancel,
                           borrowed=borrowed if split == 0 else (), history=history)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(validate_on_gpu, gpu, missing[index::workers])
                for index, gpu in enumerate(devices) if missing[index::workers]]
        try:
            for job in as_completed(jobs):
                job.result()
        finally:
            cancel.set()


def run_trial(suite, directory, trial, inputs, cfg, table, seeds, vector, overrides):
    from icl_reward.eval_layout_final import production_evidence
    from resume_motus_with_eval_layout import runtime_eval_config

    lanes = trial["scenes_per_gpu"]
    cfg = runtime_eval_config(cfg, {"total_envs": 2 * lanes, "rounds": math.ceil(75 / lanes)})
    if trial["noise"] != "native":
        cfg["rollout"]["model"]["openpi"]["dsrl_eval_noise_mode"] = trial["noise"]
    attempt = directory / f"attempt_{time.time_ns()}"
    scene_dir, render_dir = attempt / "scenes", attempt / "render"
    scene_dir.mkdir(parents=True)
    render_dir.mkdir()
    cfg["runner"]["logger"]["log_path"] = str(attempt)
    cfg["env"]["eval"]["seeds_path"] = str(table)
    cfg["env"]["eval"]["video_cfg"]["video_base_dir"] = str(attempt / "video")
    (attempt / "eval.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    cmd = [str(ROOT / "rlinf/bin/python"), "-u", str(ROOT / "third_party/rlinf/evaluations/eval_embodied_agent.py"),
           "--config-path", str(attempt), "--config-name", "eval",
           f"hydra.run.dir={attempt}", "hydra.output_subdir=null"]
    inventory = suite.probe.gpu_sample()
    env = suite.base.native_environment("repeat")
    env.update(RLINF_EXT_MODULE=Path(__file__).stem, PYTHONPATH=str(ROOT / "scripts") + os.pathsep + env["PYTHONPATH"],
               ICR_REPEAT_SEED=str(trial["policy_seed"]), ICR_REPEAT_NOISE=trial["noise"],
               ICR_FINAL_EVAL_LANES=str(lanes), ICR_EVAL_LAYOUT_RECEIPTS=str(scene_dir),
               ICR_ROBOTWIN_RENDER_RECEIPTS=str(render_dir), ICR_ROBOTWIN_UPSTREAM_VECTOR=str(vector),
               ICR_ROBOTWIN_UPSTREAM_SHA256=inputs["renderer_sha256"], SAPIEN_DISABLE_RAY_TRACING="1",
               RAY_DEDUP_LOGS="0")
    log = attempt / "process.log"
    elapsed = run_process(suite, cmd, log, env, ROOT / "third_party/rlinf")

    # Verify the evaluator loaded the requested checkpoint and scored only the real slots.
    method = trial["method"]
    suite.base.load_evidence(log.read_text(errors="replace"), Path(inputs["checkpoint"]),
                             method=None if method == "motus" else method)
    suite.legacy.eight.verify_render_receipts(render_dir, inputs["renderer_sha256"], inventory,
        num_envs_per_rank=lanes, minimum_resets=cfg["env"]["eval"]["rollout_epoch"], source_path=vector)
    for rank in (0, 1):
        expected = dict(rank=rank, seed=2 * trial["policy_seed"] + rank, noise=trial["noise"])
        if read(scene_dir / f"seed_{rank}.json") != expected:
            raise ValueError(f"Unexpected policy RNG on rollout rank {rank}")
    coverage = production_evidence(scene_dir, seeds=seeds, seed=cfg["env"]["eval"]["seed"],
                                   lanes=lanes, task=trial["task"])
    successes = coverage["successes"]
    rates = suite.base.scalar_series(attempt, "eval/success_once")
    if (coverage["episodes"] != EPISODES or suite.base.scalar_series(attempt, "eval/num_trajectories") != [EPISODES]
            or len(rates) != 1 or not math.isclose(rates[0], successes / EPISODES, abs_tol=1e-6)):
        raise ValueError(f"Per-scene outcomes and TensorBoard disagree: {attempt}")
    scenes = coverage["scene_evidence"]
    write_csv(attempt / "episodes.csv", sorted(scenes, key=lambda s: s["requested_seed"]),
              ("requested_seed", "actual_seed", "success", "executed_actions", "rank", "wave", "lane", "instruction"))
    validate_episode_ids(scenes, overrides)
    return dict(**trial, successes=successes, episodes=EPISODES, success_rate=successes / EPISODES,
                unique_actual_scenes=len({s["actual_seed"] for s in scenes}),
                reset_fallbacks=sum(s["requested_seed"] != s["actual_seed"] for s in scenes),
                seconds=round(elapsed, 2), checkpoint=inputs["checkpoint"], attempt=str(attempt), inputs=inputs)


def publish(output):
    with writing_directory(output):
        rows = [read(path) for path in sorted((output / "trials").glob("*/*/*/set_*/result.json"))]
        write_csv(output / "results.csv", rows, RESULT_FIELDS)
        groups = {}
        for r in rows:
            key = (r["task"], r["method"], r["noise"], r["policy_seed"], r["scenes_per_gpu"])
            groups.setdefault(key, []).append(r["success_rate"])
        fields = ("task", "method", "noise", "policy_seed", "scenes_per_gpu", "completed_sets", "mean_sr", "sample_sd_sr")
        summary = [dict(zip(fields, (*key, len(rates), statistics.mean(rates),
                                     statistics.stdev(rates) if len(rates) > 1 else None)))
                   for key, rates in groups.items()]
        write_csv(output / "summary.csv", summary, fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, help="Run one task from the configured comparison.")
    parser.add_argument("--check", action="store_true", help="Check all inputs without starting evaluations.")
    parser.add_argument("--progress", action="store_true", help="Print the latest stage and its progress, then exit.")
    parser.add_argument("--prepare-only", action="store_true", help="Freeze the scene sets using the native expert, then stop.")
    parser.add_argument("--scene-bank", type=Path, default=SCENE_BANK, help="Directory for reusable distinct sets.")
    parser.add_argument("--validation-workers", type=int, choices=(1, 2), default=VALIDATION_WORKERS)
    parser.add_argument("--output", type=Path, help="Directory for results and logs.")
    args = parser.parse_args()
    tasks = (args.task,) if args.task else TASKS
    output = (args.output or OUTPUT).absolute()
    bank = args.scene_bank.absolute()
    if args.progress:
        show_progress(output, args.task)
        return

    import run_motus_task_suite as suite
    import prepare_motus_suite_seeds as validator
    if (DSRL_NOISE not in ("sample", "policy") or SCENES_PER_GPU not in (1, 2, 3, 4)
            or any(not values or len(set(values)) != len(values) for values in (tasks, METHODS, SCENE_SET_SEEDS))
            or any(type(s) is not int or s not in (0, 1, 2) for s in SCENE_SET_SEEDS)
            or type(POLICY_SEED) is not int or not 0 <= POLICY_SEED < 2**62):
        parser.error("Check the task, method, seed, noise, and GPU settings at the top of this file.")
    if output.resolve() in {LEGACY_OUTPUT.resolve(), PREVIOUS_OUTPUT.resolve()} or bank.resolve() == HISTORICAL_BANK.resolve():
        parser.error("The distinct protocol needs its own output and bank. Use the defaults or fresh directories.")
    policies = {} if args.prepare_only else {(t, m): load_policy(suite, t, m) for t in tasks for m in METHODS}
    count = len(tasks) * len(METHODS) * len(SCENE_SET_SEEDS)
    print(f"{count} evaluations × {EPISODES} episodes = {count * EPISODES:,} scored episodes.", flush=True)
    for (task, method), (cfg, _, _, inputs) in policies.items():
        print(f"  {task} / {method} ({cfg['env']['eval']['max_episode_steps']} actions): {inputs['checkpoint']}")
    plans = {}
    upstream = read(validator.UPSTREAM_EVAL)
    for task in tasks:
        owner = policy_owner(suite, task, "motus")
        training = read(suite.seed_files(owner)[0])[task]["success_seeds"]
        cached = available_sets(bank, task, training)
        history = historical_inputs(suite, task, owner, training)
        borrowed, pools = distinct_plan(task, history, training, upstream.get(task, {}).get("success_seeds", []))
        check_distinct_sources(cached, borrowed, pools, history)
        plans[task] = owner, training, history, borrowed, pools
        print(f"{task}: {len(borrowed)} direct historical scenes for set 0; "
              f"{EPISODES - len(borrowed)} set-0 additions; published distinct sets {sorted(cached)}", flush=True)
    if args.check:
        print(f"Checked shared scene bank {bank}; validation workers: {args.validation_workers}.")
        return
    output.mkdir(parents=True, exist_ok=True)
    if not args.prepare_only:
        publish(output)
    for task in tasks:
        owner, training, history, borrowed, pools = plans[task]
        if len(borrowed) == EPISODES:
            publish_scene_set(bank, task, 0, history[0], read(history[0].parent / "provenance.json"))
        prepare_new_sets(suite, task, output, owner, pools, suite.native_caps()[task], bank,
                         args.validation_workers, borrowed=borrowed, history=history)
        cached = available_sets(bank, task, training)
        check_distinct_sources(cached, borrowed, pools, history)
        if set(cached) != {0, 1, 2} or len({s for _, ids, _ in cached.values() for s in ids}) != 3 * EPISODES:
            raise ValueError(f"{task}: expected 450 distinct held-out scene IDs across three sets")
        print(f"{task}: verified 450 distinct held-out scene seeds in {bank / task}", flush=True)
        if args.prepare_only:
            continue
        for seed in SCENE_SET_SEEDS:
            table, seeds, overrides = cached[seed]
            for method in METHODS:
                cfg, _, vector, archived = policies[task, method]
                inputs = dict(archived, scene_set_sha256=sha(table),
                              scene_provenance_sha256=sha(table.parent / "provenance.json"))
                noise = "native" if method == "motus" else DSRL_NOISE
                trial = dict(task=task, method=method, noise=noise, scene_set_seed=seed,
                             policy_seed=POLICY_SEED, scenes_per_gpu=SCENES_PER_GPU)
                variant = f"{noise}_rng{POLICY_SEED}_lanes{SCENES_PER_GPU}"
                directory = output / "trials" / task / method / variant / f"set_{seed}"
                receipt = directory / "result.json"
                label = f"{task} / {method} / {noise} / scene set {seed}"
                with writing_directory(directory, wait=False):
                    if receipt.is_file():
                        prior = read(receipt)
                        if prior["inputs"] != inputs or any(prior[k] != v for k, v in trial.items()):
                            raise ValueError(f"Different inputs at {receipt}; choose a fresh --output.")
                        print(f"Already complete: {label}", flush=True)
                        continue
                    print(f"Evaluating: {label}", flush=True)
                    result = run_trial(suite, directory, trial, inputs, cfg, table, seeds, vector, overrides)
                    suite.base.write_json(receipt, result)
                    publish(output)
                    print(f"Finished: {label} = {result['successes']}/{EPISODES}", flush=True)


if __name__ == "__main__":
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    if "--expert-pipe" in sys.argv:
        from motus_scene_prefetch import serve_expert_pipe

        serve_expert_pipe(lambda: _pipe_expert([arg for arg in sys.argv[1:] if arg != "--expert-pipe"]))
    elif "--scene-validator" in sys.argv or "--native-worker" in sys.argv:
        scene_validator_main([arg for arg in sys.argv[1:] if arg != "--scene-validator"])
    else:
        main()
