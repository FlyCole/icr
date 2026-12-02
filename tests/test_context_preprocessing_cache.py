"""CPU-only exact tensor tests using the locally installed production processor."""
import copy
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from types import MethodType
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
CANDIDATE = Path(__file__).resolve().parents[1]


class ContextPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        location = Path(os.environ.get("ICON_TEST_PROCESSOR", str(CANDIDATE / "checkpoints/Qwen3-VL-4B-Instruct")))
        required = ("preprocessor_config.json", "tokenizer_config.json", "tokenizer.json")
        if not all((location / name).is_file() for name in required):
            raise unittest.SkipTest("Local ICON processor unavailable; set ICON_TEST_PROCESSOR")
        global np, torch, RBMBatchCollator, Trajectory
        try:
            import numpy as np
            import torch
            from transformers import AutoProcessor, Qwen3VLProcessor
        except ImportError as error:
            raise unittest.SkipTest(f"Qwen3-VL processor dependencies unavailable: {error}") from error
        cls.processor = AutoProcessor.from_pretrained(location, local_files_only=True)
        if not isinstance(cls.processor, Qwen3VLProcessor):
            raise unittest.SkipTest("The local processor is not Qwen3VLProcessor")
        sys.path.insert(0, str(CANDIDATE / "third_party/robometer_v2"))
        try:
            from robometer.data.collators.rbm_heads import RBMBatchCollator
            from robometer.data.dataset_types import Trajectory
        except ImportError as error:
            raise unittest.SkipTest(f"ICON collator dependencies unavailable: {error}") from error
        rng = np.random.default_rng(294)
        cls.left = rng.integers(0, 256, (8, 240, 320, 3), dtype=np.uint8)
        cls.right = rng.integers(0, 256, (8, 192, 288, 3), dtype=np.uint8)
        cls.query = rng.integers(0, 256, (8, 240, 320, 3), dtype=np.uint8)

    def collator(self, **kwargs):
        return RBMBatchCollator(processor=self.processor,
            base_model_id="Qwen3-VL-4B-Instruct", use_multi_image=True,
            use_per_frame_progress_token=True, add_context_progress_tokens=True,
            conditioning_mode="language_context", include_language_with_context=True,
            inference=True, **kwargs)

    def samples(self, arms=("left", "right"), query_count=2, instruction="move the can"):
        return [{"sample_type": "progress", "trajectory": {
            "task": instruction + f" variant {index}", "frames": self.query[:query_count].copy()},
            "context_trajectory": {"task": "context task", "id": "selected-demo:" + arm,
                "frames": (self.left if arm == "left" else self.right).copy(),
                "metadata": {"context_demo_sha256": arm, "context_object_key": arm}}}
            for index, arm in enumerate(arms)]

    def assert_inputs_equal(self, first, second):
        self.assertEqual(set(first), set(second))
        for key in first:
            if isinstance(first[key], torch.Tensor):
                self.assertEqual(first[key].dtype, second[key].dtype, key)
                self.assertEqual(first[key].device, second[key].device, key)
                self.assertTrue(torch.equal(first[key], second[key]), key)
            else:
                self.assertEqual(first[key], second[key], key)

    def parity(self, collator, samples):
        collator.context_preprocessing_cache_enabled = False
        expected = collator(samples)["progress_inputs"]
        collator.context_preprocessing_cache_enabled = True
        actual = collator(samples)["progress_inputs"]
        self.assert_inputs_equal(expected, actual)
        return actual

    def test_mixed_selected_contexts_orders_and_prompt_query_changes(self):
        collator = self.collator()
        for arms, count, prompt in [(('left', 'right'), 1, "first task"),
                                     (('right', 'left'), 2, "different instruction"),
                                     (('left', 'left', 'right'), 8, "another task")]:
            self.parity(collator, self.samples(arms, count, prompt))
        stats = collator.context_preprocessing_cache_info()
        self.assertEqual(stats["entries"], 2)
        self.assertEqual(stats["tensor_misses"], 2)
        self.assertEqual(stats.get("fallbacks", 0), 0)
        self.assertGreater(stats["tensor_hits"], 2)

    def test_mutated_raw_context_with_stale_claimed_hash_is_not_reused(self):
        collator = self.collator()
        samples = self.samples(("left",))
        first = self.parity(collator, samples)
        samples[0]["context_trajectory"]["frames"][:] = 255
        second = self.parity(collator, samples)
        self.assertFalse(torch.equal(first["pixel_values"], second["pixel_values"]))
        self.assertEqual(collator.context_preprocessing_cache_info()["tensor_misses"], 2)

    def test_caller_tensor_and_pil_mutation_cannot_corrupt_cache(self):
        collator = self.collator()
        samples = self.samples(("left",))
        actual = self.parity(collator, samples)
        actual["pixel_values"].fill_(999)
        actual["image_grid_thw"].fill_(1)
        cached = collator._context_preprocessing_cache
        _, images = cached.context(Trajectory(**samples[0]["context_trajectory"]), self.processor.image_processor)
        images[0].paste((0, 0, 0), (0, 0, *images[0].size))
        self.parity(collator, samples)

    def test_processor_configuration_mutation_invalidates_cache(self):
        # Private copy so other tests/shared collators keep the original config.
        collator = self.collator()
        collator.processor = copy.deepcopy(self.processor)
        self.parity(collator, self.samples())
        collator.processor.image_processor.image_mean = [0.3, 0.4, 0.5]
        self.parity(collator, self.samples())
        self.assertEqual(collator.context_preprocessing_cache_info()["invalidations"], 1)

    def test_configuration_change_between_prepare_and_process_falls_back(self):
        collator = self.collator()
        collator.processor = copy.deepcopy(self.processor)
        cache = collator._context_preprocessing_cache
        trajectory = Trajectory(**self.samples(("left",))[0]["context_trajectory"])
        entry, images = cache.context(trajectory, collator.processor.image_processor)
        collator.processor.image_processor.image_mean = [0.1, 0.2, 0.3]
        result = cache.process(collator.processor, [], [], [entry], {}, 1024)
        self.assertIsNone(result)
        self.assertEqual(cache.info()["fallbacks"], 1)
        self.assertEqual(cache.info()["invalidations"], 1)

    def test_unsupported_image_processor_keeps_uncached_path(self):
        class UnsupportedImageProcessor:
            def __init__(self, original):
                self.original = original
            def __getattr__(self, name):
                return getattr(self.original, name)
            def __call__(self, *args, **kwargs):
                return self.original(*args, **kwargs)
        collator = self.collator()
        collator.processor = copy.copy(self.processor)
        collator.processor.image_processor = UnsupportedImageProcessor(self.processor.image_processor)
        self.parity(collator, self.samples())
        self.assertEqual(collator.context_preprocessing_cache_info()["entries"], 0)

    def test_custom_context_image_resize_options_fall_back_exactly(self):
        collator = self.collator()
        original = collator._add_vision_content_to_list
        def add_options(instance, content, frames, extras, add_progress_tokens=True):
            start = len(content)
            original(content, frames, extras, add_progress_tokens=add_progress_tokens)
            if len(frames) == 8:  # This case has two query frames and eight context frames.
                for item in content[start:]:
                    if item.get("type") == "image":
                        item.update(resized_height=224, resized_width=320)
        collator._add_vision_content_to_list = MethodType(add_options, collator)
        self.parity(collator, self.samples())
        self.assertEqual(collator.context_preprocessing_cache_info()["fallbacks"], 1)
        self.assertEqual(collator.context_preprocessing_cache_info().get("processed_batches", 0), 0)

    def test_limits_clear_and_deepcopy_preserve_results(self):
        collator = self.collator(context_preprocessing_cache_max_entries=1)
        self.parity(collator, self.samples())
        stats = collator.context_preprocessing_cache_info()
        self.assertLessEqual(stats["entries"], 1)
        self.assertLessEqual(stats["bytes"], stats["max_bytes"])
        clone = copy.deepcopy(collator)
        self.assertEqual(clone.context_preprocessing_cache_info()["entries"], 0)
        self.parity(clone, self.samples(("right",)))
        self.assertEqual(clone.clear_context_preprocessing_cache()["entries"], 0)
        tiny = self.collator(context_preprocessing_cache_max_bytes=1)
        self.parity(tiny, self.samples())
        self.assertEqual(tiny.context_preprocessing_cache_info()["bytes"], 0)

    def test_training_and_no_context_keep_original_processor_path(self):
        collator = self.collator()
        collator.inference = False
        collator.language_condition_dropout_prob = 0
        collator.context_condition_dropout_prob = 0
        self.parity(collator, self.samples())
        self.assertEqual(collator.context_preprocessing_cache_info()["entries"], 0)
        collator.inference = True
        samples = self.samples()
        for sample in samples:
            sample.pop("context_trajectory")
        self.parity(collator, samples)
        self.assertEqual(collator.context_preprocessing_cache_info()["entries"], 0)

    def test_shared_processor_is_unchanged_with_concurrent_collators(self):
        original = self.processor.image_processor
        first, second = self.collator(), self.collator()
        samples = [self.samples(), self.samples(("right", "left"), 8, "second task")]
        expected = []
        for collator, batch in zip((first, second), samples):
            collator.context_preprocessing_cache_enabled = False
            expected.append(collator(batch)["progress_inputs"])
            collator.context_preprocessing_cache_enabled = True
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(c, batch) for c, batch in zip((first, second), samples)]
            for baseline, future in zip(expected, futures):
                self.assert_inputs_equal(baseline, future.result()["progress_inputs"])
        self.assertIs(self.processor.image_processor, original)


if __name__ == "__main__":
    unittest.main()
