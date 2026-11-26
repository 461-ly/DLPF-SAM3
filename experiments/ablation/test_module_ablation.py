"""CPU qualification for ablation routes and paired receipt/evaluation."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image

import full8_common as common
from fullmethod_evaluate import score
from module_inference import infer_rows, raw_sam3
from runtime_support import import_file


class Qualification(TestCase):
    def test_registered_counts_are_complete(self):
        groups = dict.fromkeys(common.TOP4)
        top4 = dict(scope_id="top4", formal_full8=False, datasets=groups)
        self.assertEqual(sum(common.expected_counts(top4).values()), 9054)
        with self.assertRaises(ValueError):
            common.expected_counts(dict(top4, datasets={"voc21": {}}))
        full8 = dict(scope_id="full8", formal_full8=True, full8_explicitly_authorized=True,
                     datasets=dict.fromkeys(common.DATASETS))
        self.assertEqual(sum(common.expected_counts(full8).values()), 25608)
        remaining = dict(scope_id="remaining4", formal_full8=False, datasets=dict.fromkeys(common.REMAINING4))
        counts = common.expected_counts(remaining)
        self.assertEqual(counts, dict(context60=5105, coco_object=5000, voc20=1449, coco_stuff164k=5000))
        self.assertFalse(set(counts) & set(groups))
        self.assertEqual(set(counts) | set(groups), set(common.DATASETS))
        with self.assertRaisesRegex(ValueError, "REMAINING4_SCOPE_CHANGED"):
            common.expected_counts(dict(remaining, datasets=groups))

    def test_raw_decodes_every_prompt_and_merges_aliases(self):
        import torch
        calls = []
        device = torch.device("cpu")

        def encode(state, ids, with_context):
            self.assertFalse(with_context)
            calls.extend(ids.tolist())
            return {}, dict(vis_feat_sizes=None, encoder_hidden_states=None), ids, None

        def decoder(encoded, tokens, mask):
            semantic = torch.stack([torch.full((1, 1, 1), value) for value in (.1, .8, .6)])
            n = len(tokens)
            return dict(semantic_seg=semantic[tokens], presence_logit_dec=torch.zeros(n),
                        pred_logits=torch.zeros(n, 1, 1), pred_masks=torch.zeros(n, 1, 1, 1)), None

        model = SimpleNamespace(text_encoder=SimpleNamespace(cache={}), device=device, bucket_size=2,
            processor=SimpleNamespace(set_image=lambda _: {}), class_of_prompt=torch.tensor([0, 1, 0]),
            prompts=["zero", "one", "zero-alias"], encode=encode, run_decoder=decoder,
            sam3=SimpleNamespace(_run_segmentation_heads=lambda **_: None),
            fuse_heads=lambda semantic, *_: semantic)
        runtime = SimpleNamespace(model=model, torch=torch, names=["zero", "one"], background=None,
                                  start_image=lambda: None)
        labels, trace = raw_sam3(runtime, Image.new("RGB", (1, 1)))
        self.assertEqual(calls, [0, 1, 2])
        self.assertEqual(labels.item(), 1)
        self.assertEqual(trace["anchor_decoder_buckets"], 2)
        self.assertEqual(trace["preview_calls"], 0)

    def test_shared_routes_use_same_spe_scores(self):
        import torch
        base_cache = {"anchor": object()}
        model = SimpleNamespace(tau=.1, context=SimpleNamespace(tokens=torch.empty(1, 0, 4)),
                                text_encoder=SimpleNamespace(cache=base_cache))
        runtime = SimpleNamespace(model=model, names=["a", "b"], background=None, paths={"wrapper": ""},
            contract={"numeric_policy": {}}, old=SimpleNamespace(numeric_policy=lambda *_: None),
            generator=object(), torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)))
        spe_enabled = False
        fixed_scores = torch.tensor([[[.75]], [[.25]]])
        stored_input = []

        @contextmanager
        def spe(*_):
            nonlocal spe_enabled
            spe_enabled = True
            try:
                yield
            finally:
                spe_enabled = False

        def shared(runtime, rgb, plans, *, selected_methods, score_transform=None):
            self.assertIn("safe_k3", plans)
            if not spe_enabled:
                self.assertEqual(selected_methods, {"awm", "safe_k3"})
                return {"safe_k3": np.ones((1, 1), np.uint16)}, {}
            self.assertEqual(selected_methods, {"anchor", "awm", "safe_k3"})
            return {"anchor": score_transform("anchor", fixed_scores.flip(0)),
                    "safe_k3": score_transform("safe_k3", fixed_scores)}, {}

        class Chain:
            last_diagnostics = {}
            def __call__(self, rgb, scores):
                stored_input.append(scores.copy())
                return scores[::-1].copy()

        with (patch("module_inference.raw_sam3", return_value=(np.zeros((1, 1), np.uint16), {})),
              patch("module_inference.run_image", side_effect=shared),
              patch("module_inference.use_k3_replacement_context", side_effect=spe),
              patch("module_inference.scoped_bounded_heads", side_effect=lambda *_, **__: nullcontext()),
              patch("module_inference.scoped_bounded_segmentation", side_effect=lambda *_, **__: nullcontext())):
            predictions, trace = infer_rows(runtime, Image.new("RGB", (1, 1)), object(), base_cache, {}, Chain())
        self.assertEqual({arm: y.item() for arm, y in predictions.items()}, dict(M0=0, M1=1, M2=1, M3=0, M4=1))
        np.testing.assert_array_equal(stored_input[0], fixed_scores.numpy())
        self.assertIs(model.text_encoder.cache, base_cache)
        self.assertEqual(trace["full_image_encoder_calls"], 3)

    def test_paired_evaluation_and_resume_hash(self):
        dataset = "voc21"
        task = "voc21_000000"
        ref = import_file("_module_cpu_test_metrics", common.TTA / "evaluate.py")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "registration.json"
            gt_path = root / "truth.png"
            gt = np.array([[0, 1], [1, 255]], dtype=np.uint8)
            Image.fromarray(gt).save(gt_path)
            row = dict(dataset=dataset, task_id=task, image_hw=[2, 2])
            reg = dict(datasets={dataset: {"rows": [row]}}, source_binding={}, runtime_paths={},
                       class_names={dataset: ["a", "b"]}, method={}, bundle_root="unused")
            common.publish(path, reg)
            predroot = root / "predictions"
            folder = predroot / dataset
            ident = folder / "identity.json"
            common.publish(ident, dict(class_names=reg["class_names"][dataset], AWM_frozen=True,
                source_binding={}, runtime_paths={}, registration_sha256=common.sha(path),
                arms=list(common.ARMS), ECD=False, inference_GT_read=False))
            base = np.array([[0, 0], [1, 0]], dtype=np.uint16)
            good = np.array([[0, 1], [1, 1]], dtype=np.uint16)
            labels = dict(M0=base, M1=base, M2=base, M3=base, M4=good)
            pred = folder / (task + ".npz")
            common.save_npz(pred, **labels)
            common.publish(pred.with_suffix(".json"), dict(row=row, complete=True,
                GT_USED_IN_INFERENCE=False, identity_sha256=common.sha(ident),
                prediction_file_sha256=common.sha(pred),
                prediction_sha256={key: common.sha_array(value) for key, value in labels.items()},
                trace={"total_seconds": .5}))
            with patch.object(common, "verify_context_cache"):
                self.assertEqual(common.inspect_dataset(path, dataset, reg=reg), {task})
            gt_row = dict(row, gt_path=str(gt_path), num_classes=2, ignore_index=255, gt_sha256=None)
            stage = root / "evaluating"
            stage.mkdir()
            output = root / "evaluation"
            result = score(path, reg, predroot, output, stage, [dataset], {dataset: 1}, {task: gt_row},
                           ref, SimpleNamespace(load_gt=lambda *_: gt))
            self.assertEqual(result["macro"][-1]["miou"], 100)
            self.assertEqual(result["macro"][-1]["fixed_M0_miou"], 100)
            self.assertIn("voc21,M3,M4,50.0,50.0,1,0,0,1,1,3",
                          (output / "pairwise.csv").read_text())
            with pred.open("ab") as stream:
                stream.write(b"test corruption")
            with patch.object(common, "verify_context_cache"), self.assertRaisesRegex(ValueError, "PREDICTION_FILE_CHANGED"):
                common.inspect_dataset(path, dataset, reg=reg)


if __name__ == "__main__":
    main()
