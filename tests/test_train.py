import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from opd_tfm.train import make_plan


class TrainTests(unittest.TestCase):
    def test_budget_and_comparable_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = SimpleNamespace(method="grpo", profile="main", seed=46, steps=25, save_every=5, mode="lora",
                                   data=path, cache=path, model=path, out=path / "run", gpus=2, lr=None,
                                   temperature=0.7, rollout_memory=0.5, max_num_seqs=16)
            manifest = {"counts": {"adapt": 512}, "prompt_limit": 7000, "response_limit": 16,
                        "sft_max": 7009, "cache_sha256": "abc"}
            _, _, main, main_profile = make_plan(args, manifest)
            args.profile = "k8"
            _, _, k8, k8_profile = make_plan(args, manifest)
            self.assertEqual((main_profile["B"], main_profile["K"], main_profile["M"]), (16, 16, 8))
            self.assertEqual((k8_profile["B"], k8_profile["K"], k8_profile["M"]), (8, 8, 4))
            self.assertIn("actor_rollout_ref.actor.ppo_mini_batch_size=8", main)
            self.assertIn("actor_rollout_ref.rollout.n=16", main)
            self.assertIn("actor_rollout_ref.rollout.n=8", k8)
            self.assertIn("actor_rollout_ref.rollout.max_model_len=7016", main)
            self.assertIn("algorithm.rollout_correction.bypass_mode=false", main)
            self.assertIn('actor_rollout_ref.actor.fsdp_config.model_dtype="bf16"', main)
            args.profile, args.rollouts_per_query = "main", 8
            _, _, same_query_k8, profile = make_plan(args, manifest)
            self.assertEqual((profile["B"], profile["K"], profile["M"]), (16, 8, 8))
            self.assertIn("actor_rollout_ref.rollout.n=8", same_query_k8)
            self.assertIn("actor_rollout_ref.actor.ppo_mini_batch_size=8", same_query_k8)
            args.rollouts_per_query = 1
            with self.assertRaisesRegex(ValueError, "at least two candidates"):
                make_plan(args, manifest)
            args.rollouts_per_query = None
            args.gpus = 3
            with self.assertRaisesRegex(ValueError, "actor DP"):
                make_plan(args, manifest)
            args.method, args.profile, args.gpus, args.lr = "sft", "main", 2, 1e-5
            _, _, sft, sft_profile = make_plan(args, manifest)
            self.assertEqual(sft_profile, {"B": 16, "K": 4, "M": 8, "normalize_std": True})
            self.assertFalse(any("rollout.n=" in override for override in sft))
            self.assertIn("model.lora_rank=16", sft)
            self.assertIn("model.lora_alpha=32", sft)
            self.assertIn('engine.strategy="fsdp2"', sft)
            self.assertIn('engine.model_dtype="bf16"', sft)

            args.mode = "full"
            for method in ("sft", "grpo"):
                with self.subTest(method=method):
                    args.method = method
                    _, _, full, _ = make_plan(args, manifest)
                    self.assertFalse(any("model_dtype=" in override for override in full))

            manifest["schedule"] = {"queries_per_round": 16, "rounds": 25}
            for method, shuffle in (("sft", "+data.shuffle=false"), ("grpo", "data.shuffle=false")):
                with self.subTest(scheduled_method=method):
                    args.method = method
                    args.profile = None
                    _, _, ordered, _ = make_plan(args, manifest)
                    self.assertIn(shuffle, ordered)
                    self.assertIn("trainer.total_epochs=1", ordered)
                    self.assertIn("data.train_batch_size=16", ordered)
                    self.assertIn("trainer.total_training_steps=25", ordered)
                    if method == "grpo":
                        self.assertIn("actor_rollout_ref.rollout.n=16", ordered)
            args.steps = 26
            with self.assertRaisesRegex(ValueError, "prepared context schedule"):
                make_plan(args, manifest)
            args.steps, args.profile = 25, "smoke"
            with self.assertRaisesRegex(ValueError, "prepared context schedule"):
                make_plan(args, manifest)
