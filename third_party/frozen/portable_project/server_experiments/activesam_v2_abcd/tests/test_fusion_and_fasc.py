import json
from pathlib import Path
import torch

from abcd.fusion import anchor_weighted_mean
from abcd.fasc_adapter import fasc_v1_score_tensor
from adapters.frozen_stage37.fasc import compete

BUNDLE=Path(__file__).resolve().parents[1]


def test_awm_frozen_formula_and_fallbacks():
    a=torch.tensor([[.2,.8]]);q1=torch.tensor([[.6,.4]]);q2=torch.tensor([[1.,0.]])
    torch.testing.assert_close(anchor_weighted_mean(a,[q1,q2]),.5*a+.25*q1+.25*q2)
    torch.testing.assert_close(anchor_weighted_mean(a,[q1]),.75*a+.25*q1)
    torch.testing.assert_close(anchor_weighted_mean(a,[]),a)


def test_fasc_score_tensor_respects_boundary_and_candidate_winner():
    scores=torch.tensor([[[.9,.2],[.9,.2]],[[.1,.8],[.1,.8]]])
    features=torch.ones(1,2,2)
    out=fasc_v1_score_tensor(scores,features)
    assert out.scores.shape==scores.shape
    assert torch.isfinite(out.scores).all()
    assert torch.equal(out.prediction,out.scores.argmax(0))


def test_fasc_adapter_argmax_matches_frozen_operator_fixture():
    generator=torch.Generator().manual_seed(20260917)
    scores=torch.rand(5,9,11,generator=generator)
    features=torch.rand(7,4,5,generator=generator)
    frozen=compete(scores,features,"fasc_boundary",excluded_class=0)
    adapted=fasc_v1_score_tensor(scores,features,excluded_class=0)
    assert torch.equal(adapted.prediction,frozen.prediction)


def test_legacy_compatibility_manifest_is_pixel_exact():
    payload=json.loads((BUNDLE/"manifests/fasc_v1_compatibility.json").read_text())
    assert payload["compatible"] is True
    assert payload["images"]==192
    assert payload["argmax_mismatch"]==0
    assert payload["new_threshold"] is False
