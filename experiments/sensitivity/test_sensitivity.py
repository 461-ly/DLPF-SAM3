from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, main
import csv
import json

import numpy as np
from PIL import Image
import torch

import full8_common as common
from ablation_runtime import _run_shared, _validate_plans
from fullmethod_evaluate import REFERENCES, score
from sensitivity_context import add_fourth_context, load_sweep_plans
from role_context import ContextBank, RoleContextBundle, _tensor_hash
from runtime_support import import_file


class ReleaseChecks(TestCase):
    def test_all_eight_plans_keep_the_ranked_prefix(self):
        bundle = common.PROJECT / "server_experiments/activesam_v2_abcd"
        sizes = []
        for dataset in common.DATASETS:
            classes = json.loads((bundle / f"manifests/selected_prompts/{dataset}.json").read_text())["classes"]
            runtime = NS(dataset=dataset, names=[c["class_name"] for c in classes],
                paths={"bundle_root": str(bundle)},
                generator=NS(selected_prompts={i: c["selected_prompts"] for i, c in enumerate(classes)}))
            k3, k4, _ = load_sweep_plans(runtime)
            _validate_plans(runtime.generator.selected_prompts, {"safe_k3": k3, "safe_k4": k4})
            sizes.append(sum(len(q) == 4 for q in k4.values()))
        self.assertGreater(sum(sizes), 0)

    def test_q4_bank_keeps_all_deployed_rows_and_reference_tokens(self):
        embedding = {"a": [0., 4.], "b": [0., 8.], "c": [0., 12.], "d": [0., 16.]}
        class Encoder:
            cache = {}
            def __call__(self, texts):
                return torch.tensor([embedding[text] for text in texts])
        encoder = Encoder()
        device = torch.device("cpu")
        identity = torch.nn.Linear(2, 2, bias=False)
        identity.weight.data.copy_(torch.eye(2))
        model = NS(text_encoder=encoder, device=device,
                   sam3=NS(backbone=NS(language_backbone=NS(resizer=identity))))
        anchor = ContextBank(torch.tensor([[[5., 5.], [2., 3.], [8., 9.]]]), torch.zeros(1, 3, dtype=torch.bool))
        aux = ContextBank(torch.ones(3, 3, 2), torch.zeros(3, 3, dtype=torch.bool))
        old_texts = ("b", "c", "d")
        metadata = {"prototype_sources": {"0": ["a", *old_texts]}, "reference_classes": {"0": [3, 4]},
                    "candidate_tokens_sha256": _tensor_hash(torch.cat([anchor.tokens, aux.tokens]))}
        initial = RoleContextBundle(anchor, aux, {(0, t): i for i, t in enumerate(old_texts)}, {0: 0},
            {0: old_texts}, metadata, model, None)
        new = add_fourth_context(initial, {0: (*old_texts, "e")}, pool_fn=lambda matrix: matrix)
        self.assertIs(new.anchor_bank, initial.anchor_bank)
        torch.testing.assert_close(new.auxiliary_bank.tokens[:3], aux.tokens, rtol=0, atol=0)
        torch.testing.assert_close(new.auxiliary_bank.tokens[3], torch.tensor([[0., 10.], [2., 3.], [8., 9.]]))
        self.assertEqual(new.auxiliary_rows[0, "e"], 3)
        self.assertEqual(new.metadata["q4_context_rows"][0]["own_sources"], ["a", *old_texts])
        self.assertNotIn("e", new.metadata["prototype_sources"]["0"])

    def test_all_rows_share_one_preview_and_image_and_keep_fallbacks(self):
        device = torch.device("cpu")
        bundle = common.PROJECT / "server_experiments/activesam_v2_abcd"
        import sys
        sys.path[:0] = [str(bundle / "src"), str(bundle), str(bundle / "vendor/activesam_v2")]
        calls = []
        anchors = torch.tensor([.6, .9, .3])
        values = {"a": .1, "b": .2, "c": .4, "d": .6, "e": .1}
        rows = {}
        def preview(_):
            calls.append("preview")
            return torch.arange(3)
        def image(_):
            calls.append("full_image")
            return {}
        def decode_anchor(state, ids, maps, presence):
            maps[ids] = anchors[ids, None, None]
            presence[ids] = 1.
        def decode_aux(state, specs, shape):
            calls.extend(text for _, text in specs)
            return [(c, t, torch.tensor([[values[t]]]), 1.) for c, t in specs]
        def collect(name, score):
            rows[name] = score.clone()
            return np.zeros((1, 1), np.uint16)
        model = NS(device=device, prompts=["0","1","2"], class_of_prompt=torch.arange(3), tau=.1, bucket_size=2,
            preview=preview, admit=lambda x: x, processor=NS(set_image=image), decode_prompts=decode_anchor,
            max_over_aliases=lambda x: x, text_encoder=NS(cache={}))
        plans = {"safe_k3": {0: ("a","b","c"), 1: ("e",), 2: ()},
                 "safe_k4": {0: ("a","b","c","d"), 1: ("e",), 2: ()}}
        generator = NS(model=model, selected_prompts={0: ("a","b"), 1: ("e",), 2: ()}, _decode_external=decode_aux)
        selection = {"anchor","awm","safe_k1","safe_k3","safe_k4","k3_anchor_weight_025","k3_anchor_weight_075"}
        _run_shared(NS(model=model, torch=torch, generator=generator, background=None),
            Image.new("RGB",(1,1)), plans, True, None, selected_methods=selection, score_transform=collect)
        self.assertEqual(set(rows), selection)
        self.assertEqual(calls, ["preview","full_image","a","e","b","c","d"])
        self.assertAlmostEqual(rows["safe_k1"][0].item(), .475, places=6)
        self.assertAlmostEqual(rows["awm"][0].item(), .375, places=6)
        self.assertAlmostEqual(rows["safe_k3"][0].item(), .5*.6 + .5*(.1+.2+.4)/3, places=6)
        self.assertAlmostEqual(rows["safe_k4"][0].item(), .5*.6 + .5*(.1+.2+.4+.6)/4, places=6)
        self.assertAlmostEqual(rows["k3_anchor_weight_025"][0].item(), .25*.6 + .75*(.1+.2+.4)/3, places=6)
        self.assertAlmostEqual(rows["k3_anchor_weight_075"][0].item(), .75*.6 + .25*(.1+.2+.4)/3, places=6)
        for arm in selection-{"anchor"}:
            self.assertAlmostEqual(rows[arm][1].item(), .7, places=6)
            self.assertAlmostEqual(rows[arm][2].item(), .3, places=6)

    def test_pixel_ledger_partitions_pixels_and_keeps_integer_counts(self):
        ref = import_file("_sensitivity_test_metrics", common.TTA/"evaluate.py")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ds, task = "voc21", "voc21_000000"
            path = root/"registration.json"
            gt_path = root/"gt.png"
            gt = np.array([[0,1,2],[2,1,255]], np.uint8)
            Image.fromarray(gt).save(gt_path)
            row = dict(dataset=ds, task_id=task, image_hw=[2,3])
            reg = dict(datasets={ds: {"rows":[row]}}, class_names={ds:["a","b","c"]}, method={}, bundle_root="unused")
            common.publish(path, reg)
            base = np.array([[0,0,2],[1,0,2]], np.uint16)
            altered = np.array([[0,1,0],[0,0,1]], np.uint16)
            predroot = root/"predictions"
            pred = predroot/ds/(task+".npz")
            common.save_npz(pred, **{arm: altered if arm in ("k3","k4") else base for arm in common.ARMS})
            common.publish(pred.with_suffix(".json"), dict(prediction_file_sha256=common.sha(pred),trace={"total_seconds":1}))
            stage = root/"stage"; stage.mkdir()
            out = root/"evaluation"
            result = score(path,reg,predroot,out,stage,[ds],{ds:1},
                {task:dict(row,gt_path=str(gt_path),num_classes=3,ignore_index=255,gt_sha256=None)},ref,NS(load_gt=lambda *_:gt))
            with (out/"per_image_pixels.csv").open(newline="") as stream:
                fields = {x["method"]: x for x in csv.DictReader(stream)}
            self.assertEqual(len(fields), 7)
            self.assertEqual(REFERENCES["k3_alpha025"], "k3")
            self.assertEqual({key:int(fields["k4"][key]) for key in ("valid_pixels","ignored_pixels","fix","break_count",
                "neutral","unchanged_correct","unchanged_incorrect")},
                dict(valid_pixels=5,ignored_pixels=1,fix=1,break_count=1,neutral=1,unchanged_correct=1,unchanged_incorrect=1))
            self.assertEqual(result["macro"][4]["pooled_pixel_accuracy_pct"], 40.)
            self.assertEqual(fields["k3_alpha025"]["before"], "k3")


if __name__ == "__main__":
    main()
