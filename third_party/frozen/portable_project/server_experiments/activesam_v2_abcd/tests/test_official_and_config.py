from pathlib import Path
import importlib.util,json,sys
import numpy as np
import torch
import yaml

from abcd.constants import DATASETS,UPSTREAM_COMMIT
from abcd.prompt_manifest import load_selected_prompts

BUNDLE=Path(__file__).resolve().parents[1]


def load_file(name,relative):
    path=BUNDLE/"vendor/activesam_v2"/relative
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


def test_official_ecd_and_signature_fixture(tmp_path):
    ecd=load_file("bundle_official_ecd","activesam/ecd.py")
    sig=load_file("bundle_official_signatures","activesam/signatures.py")
    scores=torch.tensor([[.9,.1],[.1,.9]])
    signatures=torch.tensor([[.9,.1],[.1,.9]])
    pred=ecd.nearest_signature(scores,torch.zeros(2),signatures,.15)
    assert pred.tolist()==[0,1]
    estimator=sig.SignatureEstimator(2,device="cpu",min_pixels=1)
    estimator.add(torch.tensor([[[.9,.8],[.1,.2]],[[.1,.2],[.9,.8]]]),torch.tensor([0,1]))
    out=estimator.signatures(meta={"class_order":["a","b"]});path=tmp_path/"s.npz";out.save(path)
    restored=sig.Signatures.load(path)
    assert restored.R_a.shape==(2,2) and restored.meta["class_order"]==["a","b"]


def test_upstream_and_official_signature_provenance():
    payload=json.loads((BUNDLE/"manifests/upstream_provenance.json").read_text())
    assert payload["commit"]==UPSTREAM_COMMIT
    assert set(payload["official_signature_sha256"])==set(DATASETS)
    assert len(payload["critical_source_sha256"])>=7


def test_configs_and_no_windows_paths_in_formal_runner():
    config=yaml.safe_load((BUNDLE/"configs/abcd_experiment.yaml").read_text())
    assert config["awm"]=={"anchor_weight":.5,"q1_weight":.25,"q2_weight":.25,
                           "one_aux_anchor_weight":.75,"one_aux_weight":.25,"tunable":False}
    assert config["calibration"]["gt_allowed"] is False
    for root in (BUNDLE/"src",BUNDLE/"scripts"):
        for path in root.rglob("*"):
            if path.suffix in {".py",".sh",".yaml"}:
                text=path.read_text(encoding="utf-8")
                assert "E:\\" not in text and "C:\\Users" not in text and "E:/research" not in text
    science_source="\n".join(p.read_text(encoding="utf-8") for p in (BUNDLE/"src").rglob("*.py"))
    assert "background.mabc" not in science_source and "apply_mabc" not in science_source


def test_bundled_fasc_sources_match_recorded_hashes():
    import hashlib
    payload=json.loads((BUNDLE/"manifests/fasc_v1_compatibility.json").read_text())
    for relative,expected in payload["bundled_frozen_sources"].items():
        assert hashlib.sha256((BUNDLE/relative).read_bytes()).hexdigest()==expected


def test_selected_prompt_manifests_have_exact_class_order():
    vendor=BUNDLE/"vendor/activesam_v2/configs"
    names={"coco_stuff164k":"cls_coco_stuff.txt"}
    for dataset in DATASETS:
        vocab=vendor/names.get(dataset,f"cls_{dataset}.txt")
        classes=[line.split(",",1)[0].strip() for line in vocab.read_text().splitlines() if line.strip()]
        selected=load_selected_prompts(BUNDLE/"manifests/selected_prompts"/f"{dataset}.json",classes)
        assert list(selected)==list(range(len(classes))) and all(len(x)<=2 for x in selected.values())
