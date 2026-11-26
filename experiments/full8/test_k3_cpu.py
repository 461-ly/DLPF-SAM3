"""CPU checks for the frozen K3 selection, arithmetic and context routing."""

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ablation_runtime import _sensitivity
from k3_context import load_k3_plan, use_k3_replacement_context
from prompt_choices import DATASETS


class K3Qualification(unittest.TestCase):
    def test_all_eight_plans_extend_the_frozen_prefix(self):
        bundle = HERE / "portable_project/server_experiments/activesam_v2_abcd"
        for dataset in DATASETS:
            classes = json.loads((bundle / f"manifests/selected_prompts/{dataset}.json").read_text())["classes"]
            frozen = {i: row["selected_prompts"] for i, row in enumerate(classes)}
            runtime = SimpleNamespace(dataset=dataset, paths={"bundle_root": str(bundle)},
                                      names=[row["class_name"] for row in classes],
                                      generator=SimpleNamespace(selected_prompts=frozen))
            plan, digest = load_k3_plan(runtime)
            self.assertEqual(len(plan), len(classes))
            self.assertEqual(len(digest), 64)
            for cid, prefix in frozen.items():
                self.assertEqual(plan[cid][:len(prefix)], prefix)
                self.assertLessEqual(len(plan[cid]), 3)

    def test_k3_only_changes_classes_with_three_decodes(self):
        import torch
        anchor = torch.tensor([[[0.6]], [[0.2]]], dtype=torch.float32)
        canonical = torch.tensor([[[0.4]], [[0.3]]], dtype=torch.float32)
        decoded = {0: [torch.tensor([[0.1]]), torch.tensor([[0.3]]), torch.tensor([[0.5]])],
                   1: [torch.tensor([[0.8]]), torch.tensor([[0.7]])]}
        actual = _sensitivity(canonical, anchor, decoded, 0.5, 3)
        self.assertAlmostEqual(float(actual[0, 0, 0]), 0.45, places=6)
        self.assertEqual(float(actual[1, 0, 0]), float(canonical[1, 0, 0]))

    def test_extended_context_restores_frozen_top2_even_on_failure(self):
        frozen = {0: ["Q1", "Q2"]}
        plan = {0: ["Q1", "Q2", "Q3"]}
        generator = SimpleNamespace(selected_prompts=frozen)
        seen = []

        @contextmanager
        def fake_context(current, bank, enabled):
            seen.append((current.selected_prompts, bank, enabled))
            yield

        with patch("k3_context.use_role_context", fake_context):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with use_k3_replacement_context(generator, object(), plan):
                    self.assertIs(generator.selected_prompts, frozen)
                    raise RuntimeError("probe")
        self.assertIs(generator.selected_prompts, frozen)
        self.assertIs(seen[0][0], plan)

    def test_diagnostics_enable_only_fatal_signal_backtraces(self):
        import a10_bootstrap
        with (patch("faulthandler.enable") as enable,
              patch("faulthandler.dump_traceback_later") as timed):
            a10_bootstrap.enable_stack_diagnostics()
        enable.assert_called_once()
        timed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
