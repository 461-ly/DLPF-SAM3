"""Temporary CPU mmap I/O adaptation for one hash-bound frozen checkpoint.

Only torch.load(filehandle, map_location='cpu', weights_only=True) targeting
the verified checkpoint is redirected to the same filename with mmap=True.
Tensor dtype, values, model construction, and the checkpoint are unchanged.
This is process-global while installed; use in a single model-loading stream.
Small CPU tests do not establish actual-checkpoint GPU equivalence or success.
"""
from contextlib import contextmanager
from functools import wraps
import hashlib
import os
from pathlib import Path

import torch


def _path_key(path):
    return os.path.normcase(str(Path(path).resolve(strict=True)))


@contextmanager
def checkpoint_mmap(checkpoint_path, expected_sha):
    """Verify the original SHA256 before patching; yield a JSON-ready receipt."""
    target = Path(checkpoint_path).resolve(strict=True)
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError("checkpoint expected_sha must be its original SHA256")
    with target.open("rb") as stream:
        actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_sha != expected_sha.lower():
        raise ValueError(f"checkpoint SHA256 mismatch: {target}")
    key = _path_key(target)
    original_load = torch.load
    receipt = {
        "protocol": "hash_bound_cpu_checkpoint_mmap_v1",
        "checkpoint_path": str(target),
        "expected_sha256": expected_sha.lower(),
        "actual_sha256": actual_sha,
        "sha256_verified_before_patch": True,
        "intercepted_calls": 0,
        "torch_load_restored": False,
        "policy": "only this checkpoint filehandle with map_location='cpu' and weights_only=True becomes same filename with mmap=True",
        "tensor_or_model_changes": False,
        "limitation": "CPU small-checkpoint equivalence alone does not validate actual-checkpoint GPU loading or inference",
    }

    @wraps(original_load)
    def load(*args, **kwargs):
        file = args[0] if args else kwargs.get("f")
        map_location = args[1] if len(args) > 1 else kwargs.get("map_location")
        is_handle = hasattr(file, "read") and hasattr(file, "seek")
        filename = getattr(file, "name", None) if is_handle else None
        eligible = (is_handle and isinstance(filename, (str, os.PathLike))
                    and isinstance(map_location, str) and map_location == "cpu"
                    and kwargs.get("weights_only") is True)
        if eligible:
            try:
                eligible = _path_key(filename) == key
            except (OSError, ValueError, TypeError):
                eligible = False
        if not eligible:
            return original_load(*args, **kwargs)
        new_args = (str(target), *args[1:]) if args else args
        new_kwargs = dict(kwargs)
        if not args:
            new_kwargs["f"] = str(target)
        new_kwargs["mmap"] = True
        receipt["intercepted_calls"] += 1
        return original_load(*new_args, **new_kwargs)

    try:
        torch.load = load
        yield receipt
    finally:
        torch.load = original_load
        receipt["torch_load_restored"] = torch.load is original_load
