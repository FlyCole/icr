"""Verify the matched Motus timing evidence and select a layout for 150 scenes."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import yaml

import benchmark_motus_eval_layouts as benchmark
from icl_reward.eval_layout_probe import validate_receipts


TARGET = 150


def digest_record(data):
    body = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def projected_wall_seconds(lanes, measured_scenes, wall_seconds, eval_seconds):
    concurrent = 2 * lanes
    if measured_scenes % concurrent or not 0 < eval_seconds <= wall_seconds:
        raise ValueError("Need full measured waves and positive, nested timings")
    startup_and_teardown = wall_seconds - eval_seconds
    return startup_and_teardown + eval_seconds * math.ceil(TARGET / concurrent) / (measured_scenes // concurrent)


def build_selection(summary_path):
    summary_path = Path(summary_path).resolve(strict=True)
    root = summary_path.parent
    summary = benchmark.read(summary_path)
    ref = benchmark.read(root / "protocol.json")
    if summary["protocol"] != ref or summary_path.name != "summary.json":
        raise ValueError("Summary and benchmark protocol differ")
    suite_root = Path(ref["official_config"]).parents[2]
    args = SimpleNamespace(suite_root=suite_root, scenes=ref["scenes"], lanes=ref["lanes_per_gpu"])
    cfg, vector, seeds, expected, original_ref = benchmark.prepare(args)
    # JSON encodes the integer rank keys as strings.
    if json.loads(json.dumps(original_ref)) != ref or benchmark.read(root / "seeds.json") != {
        benchmark.TASK: {"success_seeds": seeds}
    }:
        raise ValueError("Benchmark no longer matches the pinned suite or its held-out scenes")
    runner_path = Path(benchmark.__file__).resolve()
    probe_path = benchmark.ROOT / "src/icl_reward/eval_layout_probe.py"
    evidence_files = {summary_path, root / "protocol.json", root / "seeds.json", runner_path, probe_path,
                      Path(ref["official_config"]), Path(ref["validation_receipt"]), vector,
                      Path(cfg["env"]["eval"]["seeds_path"])}
    if set(ref["lanes_per_gpu"]) != {c["lanes_per_gpu"] for c in summary["cases"]} | {
        int(lane) for lane in summary["failures"]
    }:
        raise ValueError("Benchmark did not account for every requested layout")
    seen = set()
    identities = None
    gpu_order = None
    cases = []
    for reported in summary["cases"]:
        lanes = reported["lanes_per_gpu"]
        if lanes in seen or str(lanes) in summary["failures"]:
            raise ValueError(f"Duplicate or failed timed case: {lanes}")
        seen.add(lanes)
        out = root / f"lanes_{lanes}"
        result_path = out / "measurements.json"
        result = benchmark.read(result_path)
        if result["passed"] is not True or any(result[k] != v for k, v in reported.items()):
            raise ValueError(f"Summary differs from case receipt: {lanes}")
        input_cfg = out / "eval.yaml"
        saved_cfg = out / "tensorboard/config.yaml"
        candidate = yaml.safe_load(input_cfg.read_text())
        # The launcher permits a symlink to the large experiment volume.
        # Check the targets first, and retain their original spelling for the resolved config proof.
        output_path = Path(candidate["runner"]["logger"]["log_path"])
        seed_path = Path(candidate["env"]["eval"]["seeds_path"])
        video_path = Path(candidate["env"]["eval"]["video_cfg"]["video_base_dir"])
        if (output_path.resolve() != out or seed_path.resolve() != root / "seeds.json"
                or video_path.resolve() != out / "video/eval"):
            raise ValueError(f"Case output or scene path changed: {lanes}")
        case_cfg = copy.deepcopy(cfg)
        case_cfg["runner"]["logger"]["log_path"] = str(output_path)
        case_cfg["env"]["eval"].update(total_num_envs=2*lanes, rollout_epoch=args.scenes // (2*lanes),
                                      seeds_path=str(seed_path))
        case_cfg["env"]["eval"]["video_cfg"]["video_base_dir"] = str(video_path)
        suite = benchmark.suite
        if (benchmark.sha(input_cfg) != result["diagnostic_config_sha256"]
                or candidate != case_cfg
                or suite.legacy.arm.differences(case_cfg, yaml.safe_load(saved_cfg.read_text()), runtime=True)):
            raise ValueError(f"Case changed the frozen policy, evaluation, or scenes: {lanes}")
        scene = validate_receipts(out / "scene_receipts", expected_by_rank=expected, lanes=lanes, task=benchmark.TASK)
        if result["scene_measurements"] != scene or result["evaluation_seconds"] != scene["elapsed_seconds"]:
            raise ValueError(f"Timing evidence changed: {lanes}")
        identity = benchmark.scene_identity(result)
        if identities is None:
            identities = identity
        if (identity != identities or any(actual != requested for requested, (actual, _, _) in identity.items())
                or scene["episodes"] != args.scenes
                or suite.base.scalar_series(out, "eval/num_trajectories") != [args.scenes]):
            raise ValueError(f"Scene sets or actual trajectory counts differ: {lanes}")
        rates = suite.base.scalar_series(out, "eval/success_once")
        if len(rates) != 1 or not math.isclose(rates[0], scene["successes"]/args.scenes, abs_tol=1e-6):
            raise ValueError(f"Successes differ between raw and scored scene records: {lanes}")
        samples = out / "gpu_samples.jsonl"
        with samples.open() as gpu_log:
            inventory = json.loads(gpu_log.readline())
        render = suite.legacy.eight.verify_render_receipts(output_path / "render_receipts", ref["renderer_sha256"],
                      inventory, num_envs_per_rank=lanes, minimum_resets=args.scenes // (2*lanes), source_path=vector)
        if json.loads(json.dumps(render)) != result["renderer_placement"]:
            raise ValueError(f"Renderer proof changed for {lanes}")
        gpus = [render["ranks"][rank]["cuda_uuid"] for rank in range(2)]
        if gpu_order is None:
            gpu_order = gpus
        if gpus != gpu_order:
            raise ValueError(f"Rank to physical GPU assignment changed: {lanes}")
        log = out / "process.log"
        loaded = suite.base.load_evidence(log.read_text(errors="replace"), Path(ref["model"]), method=None)
        if loaded != result["model_evidence"]:
            raise ValueError(f"Checkpoint load evidence changed for {lanes}")
        evidence_files.update([result_path, saved_cfg, input_cfg, samples, log])
        for pattern in ("scene_receipts/*.jsonl", "render_receipts/*.json", "tensorboard/**/events.out.tfevents*"):
            evidence_files.update(out.glob(pattern))
        wall, evaluation = result["wall_seconds"], scene["elapsed_seconds"]
        waves = math.ceil(TARGET/(2*lanes))
        cases.append(dict(lanes_per_gpu=lanes, scenes=scene["episodes"], successes=scene["successes"],
                          total_executed_actions=scene["total_executed_actions"], evaluation_seconds=evaluation,
                          wall_seconds=wall, steady_seconds_per_scene=scene["steady_seconds_per_scene"],
                          target_waves=waves, target_physical_slots=waves*lanes*2,
                          projected_150_wall_seconds=projected_wall_seconds(lanes, args.scenes, wall, evaluation)))
    if not cases:
        raise ValueError("No completed verified cases")
    selected = min(cases, key=lambda c: (c["projected_150_wall_seconds"], c["lanes_per_gpu"]))
    record = dict(schema_version=1, passed=True, task=benchmark.TASK, target_episodes=TARGET, world_size=2,
                  benchmark_args=dict(suite_root=str(suite_root), output_root=str(root),
                                      scenes=args.scenes, lanes=args.lanes),
                  action_limit=cfg["env"]["eval"]["max_episode_steps"],
                  action_chunk=cfg["rollout"]["model"]["num_action_chunks"],
                  projection="one_startup_plus_consumed_waves", gpu_uuid_by_rank=gpu_order,
                  selected_lanes_per_gpu=selected["lanes_per_gpu"], selected_total_envs=2*selected["lanes_per_gpu"],
                  selected_projected_150_wall_seconds=selected["projected_150_wall_seconds"],
                  benchmark_summary=str(summary_path), benchmark_summary_sha256=benchmark.sha(summary_path),
                  protocol_sha256=benchmark.sha(root / "protocol.json"), runner_sha256=benchmark.sha(runner_path),
                  probe_sha256=benchmark.sha(probe_path), cases=cases, failures=summary["failures"],
                  evidence_sha256={str(p): benchmark.sha(p) for p in sorted(evidence_files)})
    record["selection_sha256"] = digest_record(record)
    return record


def verify_selection(selection_path):
    data = benchmark.read(Path(selection_path))
    content = dict(data)
    checksum = content.pop("selection_sha256")
    if checksum != digest_record(content):
        raise ValueError("Selection proof checksum differs")
    if data != build_selection(data["benchmark_summary"]):
        raise ValueError("Selected layout differs from the verified benchmark evidence")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    record = build_selection(args.benchmark_summary)
    if args.output.exists():
        if verify_selection(args.output) != record:
            raise RuntimeError(f"Existing selection belongs to a different benchmark: {args.output}")
    else:
        benchmark.suite.base.write_json(args.output, record)
    keys = ("selected_lanes_per_gpu", "selected_projected_150_wall_seconds", "selection_sha256", "cases")
    print(json.dumps({key: record[key] for key in keys}, indent=2))


if __name__ == "__main__":
    main()
