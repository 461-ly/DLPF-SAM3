"""Source-pinned FGS.25 -> TGVraw and matchedFGS, one shared solve.

factory(global_parameters, device) -> callable(rgb_uint8, S_float32, enabled).
No inference import of any evaluator, GT reader or historical checkpoint.
Copied FGS evaluation source is read solely by the unchanged chain's AST
extraction of build/filtered_channel. Windows never hooks its frozen loader;
only the isolated Linux fused-module object receives a platform-loader hook.
"""
from contextlib import contextmanager
import ctypes as ct
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading

import numpy as np

ROOT = Path(__file__).absolute().parent.parent
ALGORITHM = ROOT / "algorithms" / "fgs_tgv_20261024"
MEMBERS = ("fgs_mapped025_then_tgv_raw", "matched_fgs_author_mapped025")
GLOBAL_PARAMETERS = dict(fgs_author_lambda=900.0,
    fgs_opencv_lambda=1.5*900.0*4.0**2/(4.0**3-1.0),
    fgs_sigma_color_uint8=25.5, fgs_iterations=3, fgs_lambda_attenuation=0.25,
    fgs_residual_strength=0.25, tgv_alpha1=0.1, tgv_alpha0=0.2,
    tgv_iterations=500, whole_group_cost_limit_seconds=60.0)
COPIED_SHA256 = {
    "fgs_mapped_then_tgv_20261024.py": "921883ead0cb71b952d791436431e59777c4e9476e2c85909f08e80082f54e7f",
    "evaluate_fgs_author_mapping.py": "163bc9969fa54cdae07c40740890790a1698fb1e7611fb58276ffe4942dcacc1",
    "tgv_nvrtc_compact_20261024.py": "2d8b095e5ee10921e5bb30c57d5e6e53634baacdd3293f9d087d37de17609942",
    "tgv_nvrtc_20261024.py": "bd11959b3f5c2974ae998cfcb44c4c7712235a2312780b9d955886f1eb37cce0",
    "tgv_second_order.py": "dbec1633cb12cd6f16fcf8a6a246d99bacb2d82159a2c73f47bd68890c0b0961",
    "tgv_platform_loader_20261024.py": "f428483af89c5ca04aa5a973a10f5ee9722f7041475397445146f137bfe782df",
    "LICENSE_TGV_UPSTREAM.txt": "79b4e2f56966cd4262c8ef4001b106cb425ede221826ee634db60f97e5eee49e",
}
_LOCK = threading.RLock()
_ABSENT = object()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_source_copies():
    actual = {name: sha(ALGORITHM / name) for name in COPIED_SHA256}
    if actual != COPIED_SHA256:
        raise ValueError("R2_FGS_TGV_COPIED_SOURCE_CHANGED")
    provenance = json.loads((ALGORITHM / "SOURCE_COPIES.json").read_text(encoding="utf-8"))
    if provenance["source_sha256"] != COPIED_SHA256:
        raise ValueError("R2_FGS_TGV_COPY_PROVENANCE_CHANGED")
    return actual


@contextmanager
def _module_scope(modules):
    """Confine unchanged bare imports to this group's copied module objects."""
    saved = {name: sys.modules.get(name, _ABSENT) for name in modules}
    try:
        sys.modules.update(modules)
        yield
    finally:
        for name, previous in saved.items():
            if previous is _ABSENT:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _load(name, modules):
    specification = importlib.util.spec_from_file_location("_round2_fgs_tgv_" + name, ALGORITHM / (name + ".py"))
    module = importlib.util.module_from_spec(specification)
    with _module_scope(modules):
        specification.loader.exec_module(module)
    modules[name] = module
    return module


@contextmanager
def _disabled_cuda_autocast(torch):
    """Factory-local numeric boundary; restore the caller's context on exit."""
    with torch.autocast("cuda", enabled=False):
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("R2_TGV_AUTOCAST_NOT_DISABLED")
        yield


def _components():
    verify_source_copies()
    dependency_root = None
    if sys.platform.startswith("linux"):
        paths = json.loads((ROOT / "server_paths.json").read_text(encoding="utf-8"))
        dependency_root = Path(paths["source_package"]) / "linux_deps"
        if not dependency_root.is_dir():
            raise FileNotFoundError("R2_REUSE_FIRST_LINUX_DEPS_MISSING:" + str(dependency_root))
        sys.path.insert(0, str(dependency_root))
    try:
        modules = {}
        for name in ("operators", "tgv_second_order", "tgv_nvrtc_20261024",
                     "tgv_nvrtc_compact_20261024", "tgv_platform_loader_20261024",
                     "fgs_mapped_then_tgv_20261024"):
            _load(name, modules)
    finally:
        if dependency_root is not None:
            sys.path.remove(str(dependency_root))
    cv2 = modules["operators"].cv2
    if dependency_root is not None and not Path(cv2.__file__).resolve().is_relative_to(dependency_root.resolve()):
        raise ValueError("R2_OPENCV_NOT_FROM_FIRST_LINUX_DEPS")
    fused, platform = modules["tgv_nvrtc_20261024"], modules["tgv_platform_loader_20261024"]
    # Never do this on Windows: that platform delegates to fused._kernels and
    # hooking it there would recursively call itself.
    if sys.platform.startswith("linux"):
        fused._kernels = platform._kernels
    elif os.name != "nt":
        raise RuntimeError("R2_FGS_TGV_PLATFORM_NOT_SUPPORTED")
    reference = modules["tgv_second_order"].RULE
    if not (reference["alpha1"] == 0.1 and reference["alpha0"] == 0.2 and reference["maxiter"] == 500):
        raise ValueError("R2_TGV_FROZEN_RULE_CHANGED")
    return modules


def build(global_parameters, device):
    """Build once per dataset. Worker isolates one physical GPU as cuda:0."""
    if not isinstance(global_parameters, dict) or global_parameters != GLOBAL_PARAMETERS:
        raise ValueError("R2_FGS_TGV_GLOBAL_PARAMETERS_CHANGED_NO_SEARCH")
    if str(device) != "cuda:0":
        raise ValueError("R2_FGS_TGV_REQUIRES_ONE_VISIBLE_WORKER_GPU_AS_CUDA0")
    with _LOCK:
        modules = _components()
    chain = modules["fgs_mapped_then_tgv_20261024"]
    sourcepins = dict(verify_source_copies(),
        group_factory=sha(__file__), operators_shim=sha(ALGORITHM / "operators.py"),
        source_copy_manifest=sha(ALGORITHM / "SOURCE_COPIES.json"))
    cv2 = modules["operators"].cv2

    def actual_runtime():
        # These are runtime library/version queries after the unchanged solve,
        # never a model forward or a different numerical execution path.
        torch = sys.modules["torch"]
        loaded = modules["tgv_nvrtc_20261024"]._kernels(torch.device("cuda:0"))
        driver, _, _, _, rtc, compiler = loaded
        version = rtc.nvrtcVersion
        version.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
        version.restype = ct.c_int
        major, minor = ct.c_int(), ct.c_int()
        if version(ct.byref(major), ct.byref(minor)):
            raise RuntimeError("R2_RUNTIME_NVRTC_VERSION_QUERY_FAILED")
        driver_version = driver.cuDriverGetVersion
        driver_version.argtypes = [ct.POINTER(ct.c_int)]
        driver_version.restype = ct.c_int
        number = ct.c_int()
        if driver_version(ct.byref(number)):
            raise RuntimeError("R2_RUNTIME_DRIVER_VERSION_QUERY_FAILED")
        return dict(device=str(device), device_name=torch.cuda.get_device_name(0),
            actual_capability=list(torch.cuda.get_device_capability(0)),
            torch=torch.__version__, torch_cuda=torch.version.cuda,
            postprocess_dtype="torch.float32", autocast_enabled_for_TGV=torch.is_autocast_enabled("cuda"),
            nvrtc_version=[major.value, minor.value], cuda_driver_version=number.value,
            nvrtc_library_argument=str(rtc._name), driver_library_argument=str(driver._name),
            compiler=dict(compiler), cv2_version=cv2.__version__, cv2_file=str(cv2.__file__),
            cv2_threads=cv2.getNumThreads(), cv2_OpenCL_enabled=cv2.ocl.useOpenCL())

    def refine(rgb, scores, enabled=True):
        if not isinstance(enabled, bool):
            raise ValueError("R2_FGS_TGV_ENABLED_MUST_BE_BOOL")
        if not (isinstance(scores, np.ndarray) and scores.dtype == np.float32 and scores.ndim == 3
                and isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
                and rgb.shape[-1] == 3 and scores.shape[1:] == rgb.shape[:2]
                and min(scores.shape) > 0):
            raise ValueError("R2_FGS_TGV_ALIGNED_RGB_AND_FP32_CHW_REQUIRED")
        if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
            raise ValueError("R2_FGS_TGV_FINITE_UNNORMALIZED_0_1_REQUIRED")
        if not enabled:
            refine.last_diagnostics = dict(disabled_exact=True, enabled_group_calls=0,
                FGS_calls=0, TGV_solves=0, GT_read=False, SAM3_forwards=0)
            return {member: scores for member in MEMBERS}
        # New views preserve the caller's writeability flags while the unchanged
        # pure chain makes its own aliases read-only and checks content hashes.
        with _LOCK, _module_scope(modules), _disabled_cuda_autocast(sys.modules["torch"]):
            result, first, info = chain.refine(scores.view(), rgb.view(), enabled=True,
                cost_limit_seconds=GLOBAL_PARAMETERS["whole_group_cost_limit_seconds"])
            runtime = actual_runtime()
        refine.last_diagnostics = dict(info, enabled_group_calls=1,
            output_members=list(MEMBERS), shared_FGS_stage=True, shared_TGV_solve=True,
            inference_uses_historical_checkpoint=False, platform=sys.platform,
            runtime=runtime, device=str(device), sourcepins=sourcepins,
            protocol="Original RGB -> mappedFGS continuous clip/range check -> residual.25 -> full-C TGV500 FP32 -> explicit score clip[0,1]; frozen BG decision belongs to caller",
            linux_actual_GPU_qualification="NOT_RUN" if not sys.platform.startswith("linux") else "CURRENT_EXECUTION_ONLY")
        return {MEMBERS[0]: result, MEMBERS[1]: first}

    refine.last_diagnostics = None
    refine._qualification_components = modules
    refine.members = MEMBERS
    return refine
