# Setup

## Environment

The reference Full8 run used Python 3.12, PyTorch 2.8.0+cu128 and CUDA 12.8 on RTX 2080 Ti. Use a dedicated environment. The recorded SAM3 support packages are listed in `third_party/frozen/portable_project/server_experiments/activesam_v2_abcd/vendor/activesam_v2/requirements.txt`. Install matching PyTorch and torchvision first. For GVRR provide **OpenCV contrib 4.13.0** with `cv2.ximgproc.createFastGlobalSmootherFilter`, and keep a single installed `cv2` distribution. Use `opencv_pythonpath` in the local JSON only when importing an existing contrib installation from a separate directory. The Linux TGV kernels need the NVIDIA driver and NVRTC available to the Python process.

The launcher uses one persistent model per dataset worker and binds each worker to the selected GPU. `gpus` accepts one or two physical GPU indices. `min_free_mib` is a configurable startup memory check. Use the GPU smoke to qualify the CUDA attention backend and GVRR before the long runs.

## Assets

Retrieve the SAM3 checkpoint using the upstream checkpoints instructions and access terms. The expected SHA256 for the frozen run is `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`. [SAM3](https://github.com/facebookresearch/sam3)

Set `data` paths to the same benchmark roots used by the frozen MMSeg configs under `third_party/frozen/portable_project/server_experiments/activesam_v2_abcd/vendor/activesam_v2/configs/`.

| Key | Dataset root | Images |
| --- | --- | ---: |
| `voc21`, `voc20` | Pascal VOC 2012 | 1,449 each |
| `context60`, `context59` | Pascal Context / VOC 2010 | 5,105 each |
| `coco_object` | COCO-Object | 5,000 |
| `coco_stuff164k` | COCO-Stuff | 5,000 |
| `city_scapes` | Cityscapes | 500 |
| `ade20k` | ADEChallengeData2016 | 2,000 |

Set `nltk_data` to an existing directory. DLPF uses its fixed SPE inventory without a WordNet lookup. The complete ActiveSAM efficiency baseline uses a separate WordNet asset.

Prepare records the task list, class order, RGB identity and checkpoint checksum. Evaluation verifies all complete predictions before reading GT and uses ignore label 255. VOC21, Context60 and COCO-Object apply the fixed 0.4 background threshold. The other five tasks use raw argmax.
