#!/usr/bin/env python3
"""Benchmark CPU collation only; never load model weights or contact a service.

Uses real selected arm contexts and the checkpoint's local Qwen processor.
Not a measurement of GPU throughput or collection wall time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--context-bank", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 3 or args.output.exists():
        parser.error("At least three repeats and a fresh output path are required")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(args.source_root / "third_party/robometer_v2"))
    import numpy as np
    import torch
    import yaml
    from transformers import AutoProcessor
    from robometer.data.collators.rbm_heads import RBMBatchCollator
    from robometer.evals.context_demo import ContextDemoBank

    torch.set_num_threads(1)
    config = yaml.safe_load(args.config.read_text())
    model_id = config["model"]["base_model_id"]
    processor = AutoProcessor.from_pretrained(
        model_id, local_files_only=True, do_sample_frames=False, padding_side="right"
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    for token in ("<|split_token|>", "<|reward_token|>", "<|pref_token|>", "<|sim_token|>", "<|prog_token|>"):
        if token not in processor.tokenizer.get_vocab():
            processor.tokenizer.add_special_tokens({"additional_special_tokens": [token]})
    data = config["data"]
    names = ("resized_height", "resized_width", "use_multi_image", "use_per_frame_progress_token",
             "add_context_progress_tokens", "shuffle_progress_frames", "conditioning_mode",
             "include_language_with_context", "language_condition_dropout_prob", "context_condition_dropout_prob")
    collator = RBMBatchCollator(processor, base_model_id=model_id, inference=True,
                               prog_pref=config["training"]["predict_pref_progress"],
                               **{key: data[key] for key in names})
    if not hasattr(collator, "context_preprocessing_cache_enabled"):
        raise RuntimeError("Candidate context preprocessing cache is missing")
    bank = ContextDemoBank.load(str(args.context_bank), config)
    keys = sorted(bank.demos)
    raw = {key: np.load(bank.demos[key].path, mmap_mode="r", allow_pickle=False) for key in keys}
    checked_tensor_fields = set()
    checked_other_fields = set()

    def check_equal(before, after):
        if before.keys() != after.keys():
            raise AssertionError("Collated fields differ")
        for key, value in before.items():
            other = after[key]
            if isinstance(value, torch.Tensor):
                if value.dtype != other.dtype or value.device != other.device or not torch.equal(value, other):
                    raise AssertionError(f"Changed processor tensor: {key}")
                checked_tensor_fields.add(key)
            elif value != other:
                raise AssertionError(f"Changed processor metadata: {key}")
            else:
                checked_other_fields.add(key)

    def make_samples(size, query_frames, variant=0):
        samples = []
        for row in range(size):
            key = keys[(row + variant) % len(keys)]
            demo = bank.demos[key]
            endpoint = max(0, (len(raw[key]) - 1) * (row + 2) // (size + 2))
            indices = np.linspace(0, endpoint, query_frames, dtype=int)
            frames = np.ascontiguousarray(raw[key][indices])
            text = demo.metadata["task_instruction"]
            if row % 2:
                text += " Please complete the task successfully."
            samples.append({"sample_type": "progress", "trajectory": {
                "frames": frames, "frames_shape": frames.shape,
                "task": text, "id": f"cpu-bench:{variant}:{size}:{query_frames}:{row}",
                "metadata": {"context_object_key": key},
            }})
        attached, selected = bank.attach_with_selections(samples)
        for item, identity in zip(attached, selected):
            key = identity["context_object_key"]
            assert item["context_trajectory"]["metadata"]["context_demo_sha256"] == bank.demos[key].metadata["frames_sha256"]
        return attached, selected

    report = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU full progress collation only; no model, GPU, HTTP, simulator, or optimizer",
        "other_workloads_controlled": False,
        "source_root": str(args.source_root),
        "source_sha256": {name: hashlib.sha256((args.source_root / name).read_bytes()).hexdigest()
            for name in ("third_party/robometer_v2/robometer/data/collators/rbm_heads.py",
                         "third_party/robometer_v2/robometer/data/collators/context_preprocessing_cache.py")},
        "config": str(args.config),
        "context_bank": str(args.context_bank), "processor_class": type(processor).__name__,
        "image_processor_class": type(processor.image_processor).__name__,
        "torch_version": torch.__version__, "torch_num_threads": torch.get_num_threads(),
        "context_identities": {key: demo.metadata["frames_sha256"] for key, demo in bank.demos.items()},
        "parity_cases": [], "timings": [], "passed": False,
    }
    for size in (2, 4, 8):
        for query_frames in (1, 2, 8):
            for variant in (0, 1):
                attached, identities = make_samples(size, query_frames, variant)
                collator.context_preprocessing_cache_enabled = False
                baseline = collator(attached)["progress_inputs"]
                collator.context_preprocessing_cache_enabled = True
                cached = collator(attached)["progress_inputs"]
                repeated = collator(attached)["progress_inputs"]
                check_equal(baseline, cached)
                check_equal(baseline, repeated)
                report["parity_cases"].append({"batch_size": size, "query_frames": query_frames,
                    "context_order": [item["context_object_key"] for item in identities], "passed": True})
        # Fixed logical set: only request partitioning changes across 2/4/8.
        attached, _ = make_samples(8, 8)
        groups = [attached[offset:offset + size] for offset in range(0, 8, size)]

        def collate_groups():
            for group in groups:
                output = collator(group)
                del output

        for _ in range(2):
            collator.context_preprocessing_cache_enabled = False
            collate_groups()
            collator.context_preprocessing_cache_enabled = True
            collate_groups()
        timings = {"baseline": [], "cached": []}
        for repeat in range(args.repeats):
            order = ("baseline", "cached") if repeat % 2 == 0 else ("cached", "baseline")
            for mode in order:
                collator.context_preprocessing_cache_enabled = mode == "cached"
                started = time.perf_counter()
                collate_groups()
                timings[mode].append(time.perf_counter() - started)
        before = statistics.median(timings["baseline"])
        after = statistics.median(timings["cached"])
        entry = {"batch_size": size, "query_frames": 8, "logical_samples": 8,
                 "requests_per_iteration": len(groups), "timings_seconds": timings,
                 "baseline_median_seconds": before, "cached_median_seconds": after,
                 "reduction_percent": 100 * (1 - after / before),
                 "baseline_median_request_seconds": before / len(groups),
                 "cached_median_request_seconds": after / len(groups),
                 "cached_ms_per_query": 1000 * after / 8,
                 "cache": collator.context_preprocessing_cache_info()}
        report["timings"].append(entry)
        print(json.dumps(entry), flush=True)
    report["checked_tensor_fields"] = sorted(checked_tensor_fields)
    report["checked_other_fields"] = sorted(checked_other_fields)
    report["passed"] = True
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
