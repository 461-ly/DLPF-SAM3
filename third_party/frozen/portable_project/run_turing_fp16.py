import runpy
import sys
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

script = Path(sys.argv[1]).resolve()
if not script.is_file():
    raise SystemExit(f"Script missing: {script}")

sys.path.insert(0, str(script.parent))
sys.argv = [str(script)] + sys.argv[2:]

original_autocast = torch.autocast
counter = {"bf16_to_fp16": 0}

def turing_autocast(device_type, *args, **kwargs):
    args = list(args)
    if str(device_type).startswith("cuda"):
        if args and args[0] == torch.bfloat16:
            args[0] = torch.float16
            counter["bf16_to_fp16"] += 1
        elif kwargs.get("dtype") == torch.bfloat16:
            kwargs["dtype"] = torch.float16
            counter["bf16_to_fp16"] += 1

        if len(args) < 3 and "cache_enabled" not in kwargs:
            kwargs["cache_enabled"] = False

    return original_autocast(device_type, *args, **kwargs)

torch.autocast = turing_autocast

print("===== TURING FP16 RUNTIME =====", flush=True)
print("PyTorch:", torch.__version__, flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("CUDA autocast BF16 requests -> FP16", flush=True)
print("Autocast weight cache: disabled", flush=True)
print("SDPA: EFFICIENT_ATTENTION only", flush=True)

try:
    with original_autocast(
        "cuda", dtype=torch.float16, cache_enabled=False
    ):
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            runpy.run_path(str(script), run_name="__main__")
finally:
    print(
        "BF16 autocast remapped:",
        counter["bf16_to_fp16"],
        flush=True
    )
    if torch.cuda.is_initialized():
        print(
            "Peak allocated VRAM GiB:",
            round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            flush=True
        )
