"""Offline checks for PhyMem. Run with python -m unittest discover -s tests."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phymem_inference"))
sys.path.insert(0, str(ROOT / "phymem_phygenbench" / "scripts"))

import generate
import run_all
from aggregate_scores import combined_score
from vlm_client import ChatCompletionVLM, VLMConfig


class InferenceTests(unittest.TestCase):
    def test_memory_shape_and_padding(self):
        adapter = generate.SelfAttentionMemoryAdapter().eval()
        valid = torch.tensor([[True, True, True, False, False]])
        gates = generate.build_inference_soft_gates(valid)
        mask = generate.generate_wan_attention_mask(valid)
        with torch.inference_mode():
            output = adapter(torch.randn(1, 5, 200, 1408), gates)
        self.assertEqual(output.shape, (1, 1000, 1536))
        self.assertTrue(mask[:, :600].all())
        self.assertFalse(mask[:, 600:].any())
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreater(output[:, :600].abs().max().item(), 0)
        self.assertEqual(torch.count_nonzero(output[:, 600:]).item(), 0)

    def test_caption_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv = root / "captions.csv"
            csv.write_text("video,caption\na.mp4,basketball hoop\nb.mp4,wet cloth\n", encoding="utf-8")
            (root / "b.mp4").touch()
            best, = generate.SimpleVideoRetriever(csv, root).retrieve("wet cloth", top_k=1)
            self.assertEqual(best["video_id"], "b.mp4")
            self.assertTrue(best["file_exists"])


class EvaluationTests(unittest.TestCase):
    def test_provider_keys_are_isolated(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "stub", "ANTHROPIC_API_KEY": "stub"}, clear=True):
            for provider in ("kimi", "openrouter", "custom", "kimi_coding"):
                with self.subTest(provider=provider), self.assertRaises(RuntimeError):
                    ChatCompletionVLM(VLMConfig(provider=provider))._resolve_api_key()
            with self.assertRaises(RuntimeError):
                ChatCompletionVLM(VLMConfig(provider="openai", api_key_env="MISSING"))._resolve_api_key()
            os.environ["MOONSHOT_API_KEY"] = "test"
            self.assertEqual(ChatCompletionVLM(VLMConfig(provider="kimi"))._resolve_api_key(), "test")

    def test_failed_generation_stops_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", [
            "run_all.py", "--output-dir", str(Path(tmp) / "outputs" / "trial")
        ]), patch.object(run_all.subprocess, "run") as run, patch.object(run_all, "run_evaluation") as score:
            run.return_value.returncode = 1
            with self.assertRaises(SystemExit):
                run_all.main()
            score.assert_not_called()

    def test_evaluation_range_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", [
            "run_all.py", "--output-dir", str(Path(tmp) / "outputs" / "trial"),
            "--skip-generation", "--start_idx", "31", "--end_idx", "31",
            "--api-key", "dummy",
        ]), patch.object(run_all.subprocess, "Popen") as launch, patch.object(run_all, "run_aggregate") as aggregate:
            launch.return_value.communicate.return_value = (b"", None)
            launch.return_value.returncode = 1
            with self.assertRaises(SystemExit):
                run_all.main()
            aggregate.assert_not_called()
            self.assertEqual(launch.call_count, 6)
            for call in launch.call_args_list:
                cmd = call.args[0]
                self.assertEqual(cmd[cmd.index("--start_idx") + 1], "31")
                self.assertEqual(cmd[cmd.index("--end_idx") + 1], "31")
                self.assertNotIn("dummy", cmd)
                key = cmd[cmd.index("--api-key-env") + 1]
                self.assertEqual(call.kwargs["env"][key], "dummy")

    def test_combined_score(self):
        self.assertEqual(combined_score(3, 1, 1), 2)
        self.assertIsNone(combined_score(3, None, 1))
