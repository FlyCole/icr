"""Exercise the repeat evaluator at the pinned VectorEnv constructor boundary."""

import json
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from icl_reward import validated_scene_reset
from icl_reward.suite_context import refresh_instruction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import evaluate_motus_repeats as repeats
finally:
    sys.path.pop(0)


TASK = "shake_bottle"
IDS = list(range(100, 250))
VECTOR = "robotwin.envs.vector_env"


def bank_table(root):
    parent = root / TASK / "set_0"
    parent.mkdir(parents=True)
    path = parent / "held_out.json"
    path.write_text(json.dumps({TASK: {"task_name": TASK, "success_seeds": IDS}}))
    (parent / "provenance.json").write_text(json.dumps(dict(
        task=TASK, set_id=0, episodes=150, schema_version=1, provenance="historical_suite",
        held_out_sha256=repeats.sha(path), actual_seed_overrides={},
    )))
    return path


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    module = ModuleType(VECTOR)
    table = bank_table(tmp_path)
    calls = []

    class Task:
        def __init__(self):
            self.setups = []
            self.closed = []
            self.fail_seed = None
            self.with_different_id = False

        def setup_demo(self, now_ep_num, seed, **kwargs):
            assert now_ep_num == seed
            self.setups.append(seed)
            self.scene = SimpleNamespace(step=lambda: None)
            assert self.check_stable() == (True, [])
            if seed == self.fail_seed:
                raise RuntimeError("deliberate setup failure")
            self.ep_num = seed + int(self.with_different_id)
            self.run_steps = self.reward_step = 5

        def check_stable(self):
            pytest.fail("the published scene was checked for stability again")

        def play_once(self):
            pytest.fail("the scripted expert was executed")

        def close_env(self, clear_cache=False):
            assert self.setups, "attempted to tear down an uninitialized native scene"
            self.closed.append(clear_cache)

        def get_info(self):
            return {"object_id": self.ep_num}

        def set_instruction(self, text):
            self.instruction = text

    class SubEnv:
        def __init__(self, seed):
            self.task = Task()
            self.task_name = TASK
            self.env_seed = seed
            self.env_id = 0
            self.instruction = None
            self.args = {"step_lim": 700}
            self.clear_cache_freq = 2
            self.reset_count = 0
            self.global_lock = threading.Lock()
            self.lock = threading.Lock()

        def setup_task(self):
            calls.append("legacy startup probe")

        def reset(self, env_seed=None):
            calls.append("legacy reset with retry")

        def close(self, clear_cache=True):
            self.task.close_env(clear_cache=clear_cache)

        def check_seed(self, seed):
            pytest.fail("the native seed validator was called")

        def create_instruction(self):
            return f"object {self.episode_info_list[0]['object_id']} with seed {self.env_seed}"

    module.SubEnv = SubEnv
    monkeypatch.setitem(sys.modules, VECTOR, module)

    class Env:
        def __init__(self, is_eval=True, path=table):
            self.task_name = TASK
            self.cfg = SimpleNamespace(is_eval=is_eval, seeds_path=str(path))
            self.num_envs = 2
            self.seed_offset = 0
            self.initial_seeds = IDS[:self.num_envs]

        def _init_env(self):
            # Native upstream reloads this module before entering the wrapped initializer.
            cls = sys.modules[VECTOR].SubEnv
            self.venv = SimpleNamespace(envs=[cls(seed) for seed in self.initial_seeds])
            for sub in self.venv.envs:
                sub.setup_task()

    validated_scene_reset.install(Env, repeats.read_scene_set)
    return SimpleNamespace(env=Env, sub=SubEnv, module=module, table=table, calls=calls)


def test_eval_initializes_only_requested_scenes_and_refreshes_native_instructions(runtime):
    env = runtime.env()
    env._init_env()
    first, other = env.venv.envs
    assert runtime.module.SubEnv is runtime.sub
    assert not first.task.setups and not other.task.setups
    other.close()
    assert not other.task.closed

    # Include repeated padding and the post-final wrap to a first-wave seed.
    for seed in (100, 140, 100, 100):
        first.reset(env_seed=seed)
        refresh_instruction(first)  # Existing outer suite wrapper after each successful reset.
        assert first.instruction == first.task.instruction == f"object {seed} with seed {seed}"
        assert (first.task.step_lim, first.task.run_steps, first.task.reward_step) == (700, 0, 0)
    other.reset(env_seed=np.int64(101))
    assert first.task.setups == [100, 140, 100, 100]
    assert other.task.setups == [101]
    assert first.reset_count == 4
    assert first.task.closed == [True, False, True]
    assert runtime.calls == []


def test_setup_failure_and_native_id_drift_cannot_substitute_another_scene(runtime):
    env = runtime.env()
    env._init_env()
    sub = env.venv.envs[0]
    sub.task.fail_seed = 110
    with pytest.raises(RuntimeError):
        sub.reset(env_seed=110)
    assert sub.task.setups == [110]
    assert sub.task.closed == [True]
    sub.task.with_different_id = True
    with pytest.raises((ValueError, RuntimeError)):
        sub.reset(env_seed=111)
    assert sub.task.setups == [110, 111]
    with pytest.raises((ValueError, RuntimeError)):
        sub.reset(env_seed=999)
    assert sub.task.setups == [110, 111]


@pytest.mark.parametrize("mode", ["digest", "substitution", "wrong_filename"])
def test_uncertified_table_is_rejected_before_native_construction(runtime, mode):
    path = runtime.table
    if mode == "wrong_filename":
        path = path.with_name("unpublished.json")
        path.write_bytes(runtime.table.read_bytes())
    else:
        proof_path = path.parent / "provenance.json"
        proof = json.loads(proof_path.read_text())
        if mode == "substitution":
            proof["actual_seed_overrides"] = {"100": 101}
        else:
            proof["held_out_sha256"] = "different"
        proof_path.write_text(json.dumps(proof))
    env = runtime.env(path=path)
    with pytest.raises((ValueError, RuntimeError)):
        env._init_env()
    assert not hasattr(env, "venv")
    assert runtime.module.SubEnv is runtime.sub


def test_non_eval_initialization_keeps_native_behavior(runtime):
    train_env = runtime.env(is_eval=False, path=runtime.table.with_name("train.json"))
    train_env._init_env()
    assert type(train_env.venv.envs[0]) is runtime.sub
    assert runtime.calls == ["legacy startup probe", "legacy startup probe"]


def test_invalid_initial_lane_restores_native_constructor(runtime):
    env = runtime.env()
    env.initial_seeds = [100, 999]
    with pytest.raises(ValueError):
        env._init_env()
    assert runtime.module.SubEnv is runtime.sub
    assert all(not sub.task.setups for sub in env.venv.envs)


@pytest.mark.parametrize("is_repeat", [True, False], ids=["repeat-evaluation", "historical-evaluation"])
def test_extension_registration_selects_exact_resets_before_renderer_hook(monkeypatch, is_repeat):
    from icl_reward import eval_layout_final, eval_layout_probe

    class Env:
        pass

    module = ModuleType("rlinf.envs.sim.robotwin.robotwin_env")
    module.RoboTwinEnv = Env
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("GROUP_NAME", "EnvGroup")
    monkeypatch.setenv("ICR_FINAL_EVAL_LANES", "4")
    extension = repeats if is_repeat else eval_layout_final
    monkeypatch.setenv("RLINF_EXT_MODULE", extension.__name__)
    calls = []
    monkeypatch.setattr(validated_scene_reset, "install",
                        lambda cls, reader: calls.append(("exact", cls, reader)))
    monkeypatch.setattr(eval_layout_probe, "register", lambda: calls.append(("renderer",)))
    monkeypatch.setattr(eval_layout_final, "install_final_layout",
                        lambda cls, lanes: calls.append(("layout", cls, lanes)))

    extension.register()
    expected = [("renderer",), ("layout", Env, 4)]
    if is_repeat:
        expected.insert(0, ("exact", Env, repeats.read_scene_set))
    assert calls == expected
