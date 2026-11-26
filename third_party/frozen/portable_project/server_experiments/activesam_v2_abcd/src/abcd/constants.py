from __future__ import annotations

DATASETS = (
    "voc21", "context60", "coco_object", "voc20",
    "context59", "coco_stuff164k", "city_scapes", "ade20k",
)

DISPLAY_NAMES = {
    "voc21": "VOC21", "context60": "Context60", "coco_object": "COCO-Object",
    "voc20": "VOC20", "context59": "Context59", "coco_stuff164k": "COCO-Stuff",
    "city_scapes": "Cityscapes", "ade20k": "ADE20K",
}

EXPECTED_COUNTS = {
    "voc21": 1449, "context60": 5105, "coco_object": 5000, "voc20": 1449,
    "context59": 5105, "coco_stuff164k": 5000, "city_scapes": 500, "ade20k": 2000,
}

OFFICIAL_SIGNATURES = {
    "voc21": "voc21.npz", "context60": "context60.npz", "coco_object": "coco_object.npz",
    "voc20": "voc20.npz", "context59": "context59.npz", "coco_stuff164k": "coco_stuff164k.npz",
    "city_scapes": "city_scapes.npz", "ade20k": "ade20k.npz",
}

BACKGROUND_LABEL = {"voc21": 0, "context60": 0, "coco_object": 0}

PAPER_V2 = {
    "voc21": 83.42, "context60": 56.59, "coco_object": 72.63, "voc20": 97.08,
    "context59": 60.44, "coco_stuff164k": 44.90, "city_scapes": 73.04, "ade20k": 40.03,
}

UPSTREAM_URL = "https://github.com/VILA-Lab/ActiveSAM.git"
UPSTREAM_COMMIT = "f6625510e8ed06cbe9750f42c57b11741b65bc7d"
STAGE10_COMMIT = "667f9a6b1f0aaa7f0aaff82ab02508b174174233"
STAGE37_FASC_SHA256 = "169463b5ca3565f0ebc0c07de15834470faffac3886c843232e4eab9ab32e668"
