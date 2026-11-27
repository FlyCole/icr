"""Run the standard trainer with benchmark-only source/device/action receipts."""

import os
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    for key in ("ICR_ROBOTWIN_UPSTREAM_VECTOR", "ICR_ROBOTWIN_RENDER_RECEIPTS",
                "ICR_COLLECTION_BENCHMARK_RECEIPTS", "ICR_COLLECTION_BENCHMARK_ROUNDS"):
        if key not in os.environ:
            raise RuntimeError(f"Collection benchmark supervisor must supply {key}")
    os.environ["RLINF_EXT_MODULE"] = "icl_reward.collection_benchmark"
    runpy.run_path(str(ROOT / "third_party/rlinf/examples/embodiment/train_embodied_agent.py"),
                   run_name="__main__")
