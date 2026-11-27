"""Run the unchanged RLInf trainer with its opt-in diagnostic extension.

The supervising smoke launcher supplies a pinned official VectorEnv snapshot,
fresh output directories, the explicit four-environment contract and cleanup.
"""

from __future__ import annotations

import os
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    for name in ("ICR_ROBOTWIN_UPSTREAM_VECTOR", "ICR_ROBOTWIN_RENDER_RECEIPTS"):
        if name not in os.environ:
            raise RuntimeError(f"Diagnostic supervisor must supply {name}")
    os.environ["RLINF_EXT_MODULE"] = "icl_reward.robotwin_upstream_probe"
    runpy.run_path(
        str(ROOT / "third_party/rlinf/examples/embodiment/train_embodied_agent.py"),
        run_name="__main__",
    )
