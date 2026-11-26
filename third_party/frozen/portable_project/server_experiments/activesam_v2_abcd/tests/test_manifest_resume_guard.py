from pathlib import Path
import json
import pytest
import torch

from abcd.gt_guard import forbid_calibration_gt_access
from abcd.manifest import evenly_spaced
from abcd.resume import atomic_json,atomic_torch,load_progress,pending_ids


def test_evenly_spaced_is_deterministic_exact_2000():
    pool=[Path(f"{i:012d}.jpg") for i in range(9858)]
    a=evenly_spaced(pool,2000);b=evenly_spaced(pool,2000)
    assert a==b and len(a)==len(set(a))==2000 and a[0]==pool[0] and a[-1]==pool[-1]


def test_gt_access_prohibition(tmp_path):
    rgb=tmp_path/"train2017"/"x.jpg";rgb.parent.mkdir();rgb.write_bytes(b"rgb")
    annotation=tmp_path/"annotations"/"x.png";annotation.parent.mkdir();annotation.write_bytes(b"gt")
    with forbid_calibration_gt_access():
        assert open(rgb,"rb").read()==b"rgb"
        with pytest.raises(RuntimeError): open(annotation,"rb")


def test_resume_serialization_and_skip(tmp_path):
    j=tmp_path/"progress.json";atomic_json(j,{"processed":["a","c"]})
    assert load_progress(j)["processed"]==["a","c"]
    assert pending_ids(["a","b","c"],["a","c"])==["b"]
    p=tmp_path/"state.pt";atomic_torch(p,{"x":torch.tensor([1])})
    assert torch.load(p,weights_only=False)["x"].item()==1
