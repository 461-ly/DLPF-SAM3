"""Configuration shared by the host and the isolated CUDA worker."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"
PROJECT = FROZEN / "portable_project"
BUNDLE = PROJECT / "server_experiments/activesam_v2_abcd"
ACTIVE_VENDOR = BUNDLE / "vendor/activesam_v2"
WRAPPER = PROJECT / "run_turing_fp16.py"
ROOT = HERE

COUNTS = dict(voc21=1449, context60=5105, coco_object=5000, voc20=1449, context59=5105,
              coco_stuff164k=5000, city_scapes=500, ade20k=2000)
METHODS = ("cass", "segearth", "sam3", "activesam")
SOURCES = {
    "cass": ("https://github.com/MICV-yonsei/CASS.git", "228ecdd8273e269d1b955f5ad7f9558346036e22"),
    "segearth": ("https://github.com/earth-insights/SegEarth-OV-3.git", "87e5cc18c8bc9c0b4713b975587281ac1c97c79a"),
}
CLIP_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/ViT-B-16.pt"
DINO_URL = "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth"
WORDNET_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip"
SAM3_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
TIMING = "batch1 RGB file decode, method preprocessing/inference/readout, CPU label output, CUDA synchronized"
