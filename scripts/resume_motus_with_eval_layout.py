#!/usr/bin/env python3
"""Resume the staged ICON queue with a benchmark-selected final evaluation layout."""

import argparse
import copy
import json
import math
import shutil
import time
from pathlib import Path

import yaml

from resume_motus_with_staged_icon_gates import StagedIconGatedSuite, continuation

suite = continuation.suite
ROOT = suite.ROOT
EXTENSION = "icl_reward.eval_layout_final"


def select_layout(out, selection_path):
    from select_motus_eval_layout import verify_selection

    selected = verify_selection(selection_path)
    summary = continuation.read_json(Path(selected["benchmark_summary"]))
    reference = summary["protocol"]
    microwave = suite.config_path(out, "open_microwave", "motus", "eval")
    if (selected["target_episodes"] != 150
            or type(selected["selected_lanes_per_gpu"]) is not int
            or selected["selected_lanes_per_gpu"] not in (1, 2, 3, 4)
            or reference["official_config_sha256"] != continuation.sha(microwave)
            or reference["renderer_sha256"] != continuation.sha(out / "upstream_vector_env.py")
            or reference["validated_seeds_sha256"] != continuation.sha(suite.validated_eval_file(out, "open_microwave"))):
        raise RuntimeError("Benchmark selection does not describe this two-GPU continuation")
    lanes = selected["selected_lanes_per_gpu"]
    return dict(selection_path=str(selection_path), selection_sha256=continuation.sha(selection_path),
                lanes_per_gpu=lanes, total_envs=2 * lanes, rounds=math.ceil(75 / lanes),
                scored_episodes=150)


def runtime_eval_config(canonical, layout):
    """Keep every field outside batch width and synchronized round count canonical."""
    cfg = copy.deepcopy(canonical)
    env = cfg["env"]["eval"]
    if (env["total_num_envs"], env["rollout_epoch"], env["group_size"], env["auto_reset"],
            env["ignore_terminations"], env["skip_intermediate_renders"]) != (2, 75, 1, True, True, False):
        raise RuntimeError("Unexpected canonical held-out evaluator")
    env.update(total_num_envs=layout["total_envs"], rollout_epoch=layout["rounds"])
    return cfg


class EvalLayoutSuite(StagedIconGatedSuite):
    def __init__(self, args, manifest):
        super().__init__(args, manifest)
        self.layout = select_layout(self.out, args.eval_layout_selection)
        paths = [Path(self.layout["selection_path"]), Path(__file__), ROOT / "scripts/select_motus_eval_layout.py",
                 ROOT / "src/icl_reward/eval_layout_probe.py", ROOT / "src/icl_reward/eval_layout_final.py"]
        self.layout_inputs = {str(path): continuation.sha(path) for path in paths}
        layout_identity = dict(final_evaluation_layout=self.layout, final_evaluation_inputs=self.layout_inputs)
        saved_state = continuation.read_json(self.out / "experiment_status.json")
        for key, value in layout_identity.items():
            if key in saved_state and saved_state[key] != value:
                raise RuntimeError(f"Saved continuation evaluation identity changed: {key}")
        self.state.update(layout_identity)

    def _verify_layout_inputs(self):
        for path, digest in self.layout_inputs.items():
            if continuation.sha(Path(path)) != digest:
                raise RuntimeError(f"Final evaluation input changed since launch: {path}")

    def preflight(self):
        check = super().preflight()
        self._verify_layout_inputs()
        return dict(check, final_evaluation_layout=self.layout, final_evaluation_inputs=self.layout_inputs)

    def run_stage(self, task, method, stage, envs, **kwargs):
        if stage != "eval" or kwargs:
            return super().run_stage(task, method, stage, envs, **kwargs)
        directory = suite.stage_directory(self.out, task, method, stage, self.tasks)
        receipt = directory / "completed.json"
        prior = continuation.read_json(receipt) if receipt.exists() else None
        # Historical stages must validate using the renderer and config they actually ran.
        if ((prior is not None and "final_evaluation_layout" not in prior)
                or (prior is None and self.layout["lanes_per_gpu"] == 1)):
            return super().run_stage(task, method, stage, envs)

        path = suite.config_path(self.out, task, method, stage)
        canonical = yaml.safe_load(path.read_text())
        suite.validate_config(canonical, task, method, stage, envs=envs, iterations=self.args.iterations,
                              cap=self.recipe["native_action_caps"][task], **self.performance_options)
        cfg = runtime_eval_config(canonical, self.layout)
        self._verify_layout_inputs()
        suite.base.verify_pins(self.pins)
        if prior is None:
            if directory.exists():
                if not self.args.restart_incomplete:
                    raise RuntimeError(f"Incomplete stage requires --restart-incomplete: {directory}")
                directory.rename(directory.with_name(f"{directory.name}.interrupted-{time.time_ns()}"))
            directory.mkdir(parents=True)
            (directory / "runtime_eval.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            process = self._run_eval(task, method, directory)
        else:
            process = {key: prior[key] for key in ("exit_code", "wall_seconds", "pid", "argv")}
            if process["exit_code"] != 0 or prior["final_evaluation_layout"] != self.layout:
                raise RuntimeError(f"Completed evaluation has incompatible layout or process status: {receipt}")
        result = self._verify_eval(task, method, directory, path, cfg, process)
        if prior is not None:
            if json.loads(json.dumps(result)) != prior:
                raise RuntimeError(f"Final evaluation evidence changed: {receipt}")
            return prior
        suite.base.verify_pins(self.pins)
        self._verify_layout_inputs()
        suite.base.write_json(receipt, result)
        return result

    def _run_eval(self, task, method, directory):
        for subdir in ("render_receipts", "scene_receipts"):
            (directory / subdir).mkdir()
        environment = suite.base.native_environment(f"f{self.tasks.index(task)}{method[0]}")
        ray_dir = Path(environment["RAY_TMPDIR"])
        environment.update(RLINF_EXT_MODULE=EXTENSION, ICR_FINAL_EVAL_LANES=str(self.layout["lanes_per_gpu"]),
                           ICR_EVAL_LAYOUT_RECEIPTS=str(directory / "scene_receipts"),
                           ICR_ROBOTWIN_RENDER_RECEIPTS=str(directory / "render_receipts"),
                           ICR_ROBOTWIN_UPSTREAM_VECTOR=str(self.out / "upstream_vector_env.py"),
                           ICR_ROBOTWIN_UPSTREAM_SHA256=self.audit["upstream_sha256"],
                           SAPIEN_DISABLE_RAY_TRACING="1", PYTHONDONTWRITEBYTECODE="1")
        command = [str(ROOT / "rlinf/bin/python"), "-u", str(ROOT / "third_party/rlinf/evaluations/eval_embodied_agent.py"),
                   "--config-path", str(directory), "--config-name", "runtime_eval",
                   f"hydra.run.dir={directory}", "hydra.output_subdir=null"]
        try:
            return self.owned_process(command, directory / "process.log", environment, ROOT / "third_party/rlinf",
                                      f"{task}/{method}/eval")
        finally:
            sid = self.state.get("child_session")
            if ray_dir.exists() and self.child is None and not (sid and suite.noise.session_members(sid)):
                shutil.rmtree(ray_dir)

    def _verify_eval(self, task, method, directory, canonical_path, cfg, process):
        from icl_reward.eval_layout_final import production_evidence

        runtime_path = directory / "runtime_eval.yaml"
        actual = yaml.safe_load((directory / "tensorboard/config.yaml").read_text())
        if (yaml.safe_load(runtime_path.read_text()) != cfg
                or suite.legacy.arm.differences(cfg, actual, runtime=True)):
            raise RuntimeError(f"Unexpected runtime evaluation config: {directory}")
        motion = cfg["env"]["eval"]
        seeds_path = suite.validated_eval_file(self.out, task)
        seeds = continuation.read_json(seeds_path)[task]["success_seeds"]
        if Path(motion["seeds_path"]) != seeds_path or len(seeds) != 150 or len(set(seeds)) != 150:
            raise RuntimeError(f"Unexpected held-out scene table for {task}")
        coverage = production_evidence(directory / "scene_receipts", seeds=seeds, seed=motion["seed"],
                                       lanes=self.layout["lanes_per_gpu"], task=task)
        successes = coverage["successes"]
        rates = suite.base.scalar_series(directory, "eval/success_once")
        if (coverage["episodes"] != 150 or coverage["padded_slots"] != self.layout["total_envs"] * self.layout["rounds"] - 150
                or type(successes) is not int or not 0 <= successes <= 150
                or suite.base.scalar_series(directory, "eval/num_trajectories") != [150.]
                or len(rates) != 1 or not math.isclose(rates[0], successes / 150, abs_tol=1e-6)):
            raise RuntimeError(f"Per-scene outcomes differ from the final 150-episode metrics: {directory}")
        rendering = suite.legacy.eight.verify_render_receipts(
            directory / "render_receipts", self.audit["upstream_sha256"], self.audit["initial_gpu_sample"],
            num_envs_per_rank=self.layout["lanes_per_gpu"], minimum_resets=self.layout["rounds"],
            source_path=self.out / "upstream_vector_env.py")
        model = Path(cfg["rollout"]["model"]["model_path"])
        loaded = suite.base.load_evidence((directory / "process.log").read_text(errors="replace"),
                                          model, method=None if method == "motus" else method)
        return dict(passed=True, task=task, method=method, stage="eval", episodes=150, successes=successes,
                    success_rate=successes / 150, checkpoint=str(model), model_load_evidence=loaded,
                    config_sha256=continuation.sha(canonical_path), runtime_config_sha256=continuation.sha(runtime_path),
                    held_out_sha256=continuation.sha(seeds_path), final_evaluation_layout=self.layout,
                    final_evaluation_inputs=self.layout_inputs, scene_coverage=coverage, rendering=rendering, **process)


def main(argv=None):
    layout_args = argparse.ArgumentParser(add_help=False)
    layout_args.add_argument("--eval-layout-selection", required=True, type=Path)
    layout, rest = layout_args.parse_known_args(argv)
    args = continuation.parse_args(rest)
    if args.prepare_only or not (args.resume or args.check_only):
        raise SystemExit("Use --resume or --check-only on the existing continuation")
    args.eval_layout_selection = layout.eval_layout_selection.absolute()
    for name in ("continuation_manifest.json", "experiment_status.json", "source_pins.json"):
        if not (args.output_root / name).is_file():
            raise RuntimeError(f"Missing continuation file: {name}")
    manifest = continuation.prepare_continuation(args.output_root, args.source_suite)
    instance = EvalLayoutSuite(args, manifest)
    if args.check_only:
        print(json.dumps(instance.preflight(), indent=2))
    else:
        instance.execute()


if __name__ == "__main__":
    main()
