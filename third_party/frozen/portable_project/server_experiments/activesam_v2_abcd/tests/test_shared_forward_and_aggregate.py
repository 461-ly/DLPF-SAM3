from pathlib import Path
import json
import torch
from PIL import Image

from abcd.aggregate import aggregate
from abcd.constants import DATASETS
from abcd.v2_adapter import V2ABCDScoreGenerator


class Processor:
    def __init__(self): self.calls=0
    def set_image(self,image):
        self.calls+=1
        return {"backbone_out":{"vision_features":torch.ones(1,2,1,1)}}


class MockModel:
    def __init__(self):
        self.prompts=["class"];self.class_of_prompt=torch.tensor([0]);self.num_classes=1
        self.device=torch.device("cpu");self.tau=0.;self.bucket_size=8;self.processor=Processor()
    def decode_prompts(self,state,prompt_ids,maps,presence): maps[prompt_ids]=.8;presence[prompt_ids]=.5
    def max_over_aliases(self,value): return value


def test_ab_share_score_active_set_and_one_encoder_without_aux():
    model=MockModel();generator=V2ABCDScoreGenerator(model,{0:[]},fasc_enabled=False,background_label=None)
    rows=generator(Image.new("RGB",(2,2)),(2,2))
    assert model.processor.calls==1 and rows.runtime["image_encoder_calls"]==1
    torch.testing.assert_close(rows.baseline,rows.awm)
    assert rows.active.tolist()==[0]


def test_main_table_generation_with_blocked_d(tmp_path):
    for index,dataset in enumerate(DATASETS):
        path=tmp_path/"eval"/dataset;path.mkdir(parents=True)
        (path/"results.json").write_text(json.dumps({"rows":{"A":{"mIoU":50+index},
          "B":{"mIoU":49+index},"C":{"mIoU":50+index}},"D_status":"BLOCKED"}))
    result=aggregate(tmp_path)
    assert (tmp_path/"tables/main_abcd.csv").is_file()
    assert result["summaries"][0]["C-B"]==1.0
    assert result["summaries"][0]["D"] is None
