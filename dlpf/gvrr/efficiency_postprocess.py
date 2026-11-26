"""Use the unchanged Round 2 FGS鈫扵GV chain for standalone timings."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np


CHAIN_MEMBER = "fgs_mapped025_then_tgv_raw"
SOURCE_SPEC = "groups/FGS_TGV_GROUP_SPEC_20261024.json"
SOURCE_SPEC_SHA256 = "30c1aeeaa46bbd51036fb8b53d46fe1f91cd6c35785a46badf7f2e3189eeb179"
SOURCE_PATHS_SHA256 = "55610328de92e74272885f1cbb8fd20a67f8d8df80b08a93aa1475c0b0c41a31"
CHAIN_FILE = "algorithms/fgs_tgv_20261024/fgs_mapped_then_tgv_20261024.py"
CHAIN_SHA256 = "921883ead0cb71b952d791436431e59777c4e9476e2c85909f08e80082f54e7f"
DEPLOYED_COST_GUARD_SECONDS = 300.0
DEPLOYED_PROOF = {
    SOURCE_SPEC: "2a5608d657091aecddb162a38e57f264c085fcc4cca38f8f7acd78dfb995283e",
    "groups/fgs_tgv_group_20261024.py": "0df1569d1330625880c6b7bc7e4bd1a3f1bb341e04c539f88bdb8232cdf9b834",
    "executor.py": "00070c5a2273aa5875d5d978fe5b505d9b31034dd963731388d08d2e5abf6a4f",
    "server_paths.json": "3de82bf554f4975680de20980206502ec33cc66c4fb0b0d2d0afc764f08e834b",
}


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_source(root, relative, expected):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or _sha(path) != expected:
        raise ValueError(f"Frozen FGS/TGV source changed or escaped its package: {relative}")
    return path


def _audit_deployed_full8(root, parameters, old_spec):
    proof = (root.parent / "round2_full8_proof").resolve(strict=True)
    assets = {name: _load_source(proof, name, pin) for name, pin in DEPLOYED_PROOF.items()}
    deployed = json.loads(assets[SOURCE_SPEC].read_text(encoding="utf-8"))
    deployed_parameters = deployed["global_parameters"]
    if (CHAIN_MEMBER not in deployed["members"] or deployed["source_sha256"][CHAIN_FILE] != CHAIN_SHA256
            or {key: deployed_parameters[key] for key in parameters} != parameters
            or deployed_parameters["whole_group_cost_limit_seconds"] != DEPLOYED_COST_GUARD_SECONDS
            or old_spec["global_parameters"]["whole_group_cost_limit_seconds"] != 60.0):
        raise ValueError("FGS_TGV_DEPLOYED_FULL8_SOURCE_CONFLICT")
    deployed_paths = json.loads(assets["server_paths.json"].read_text(encoding="utf-8"))
    return dict(proof_files=dict(DEPLOYED_PROOF), full8_output_root=deployed_paths["forward_output_root"],
                mathematical_tgv_iterations=parameters["tgv_iterations"], original_default_seconds=60.0,
                full8_effective_chain_seconds=DEPLOYED_COST_GUARD_SECONDS,
                this_benchmark_effective_chain_seconds=DEPLOYED_COST_GUARD_SECONDS,
                function_guard="The pure chain checks FGS鈫扵GV wall time; fused TGV checks after synchronizing every 25 iterations, and compact TGV checks its wall time. All receive the same supplied limit.",
                controller="Full8 executor.py launches a dataset subprocess without a task runtime timeout. Its separate 5 s timeout is for GPU-idle resource polling. The efficiency controller likewise applies no dataset subprocess timeout.",
                failure="A guard violation raises TimeoutError. No prediction receipt is sealed and no Native or other method result substitutes for the chain.")


def audit_chain(source_root, *, require_runtime_dependencies=True):
    """Check byte identity without importing OpenCV, Torch, CUDA or evaluation code."""
    root = Path(source_root).resolve(strict=True)
    spec_path = _load_source(root, SOURCE_SPEC, SOURCE_SPEC_SHA256)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if (CHAIN_MEMBER not in spec["members"] or not spec["uses_cuda"]
            or spec["source_sha256"][CHAIN_FILE] != CHAIN_SHA256):
        raise ValueError("Expected the frozen FGS-to-TGV registered chain")
    paths_file = _load_source(root, "server_paths.json", SOURCE_PATHS_SHA256)
    paths = json.loads(paths_file.read_text(encoding="utf-8"))
    checksums = {**spec["source_sha256"], spec["development_evidence"]: spec["development_evidence_sha256"]}
    for filename, digest in checksums.items():
        _load_source(root, filename, digest)
    supplied = os.environ.get("DLPF_OPENCV_PATH")
    linux_deps = Path(supplied).resolve() if supplied else None
    if require_runtime_dependencies and linux_deps is not None and not linux_deps.is_dir():
        raise FileNotFoundError(f"Configured OpenCV dependency root is missing: {linux_deps}")
    parameters = {k: v for k, v in spec["global_parameters"].items() if k != "whole_group_cost_limit_seconds"}
    full8_timeout = _audit_deployed_full8(root, parameters, spec)
    return dict(status="FROZEN_CHAIN_SOURCE_VERIFIED", member=CHAIN_MEMBER, root=str(root),
                chain_source=CHAIN_FILE, chain_sha256=CHAIN_SHA256, group_source=spec["module_path"],
                checksums={**checksums, SOURCE_SPEC: SOURCE_SPEC_SHA256, "server_paths.json": SOURCE_PATHS_SHA256},
                mathematical_parameters=parameters, timeout_seconds=DEPLOYED_COST_GUARD_SECONDS,
                timeout_audit=full8_timeout,
                FGS_device="CPU OpenCV contrib 4.13.0, 4 threads, OpenCL disabled", TGV_device="CUDA FP32",
                TGV_autocast=False, linux_dependency_root=str(linux_deps) if linux_deps else None,
                transferred_inside_chain="FGS output H2D, final response D2H, solver and immutability-check copies",
                chain_returns="Final continuous CHW response only", GT_read=False, neural_forward_count=0)


def load_components(group, dependency_root):
    """Load the source-pinned Linux kernels with OpenCV from the chosen environment."""
    if not sys.platform.startswith("linux"):
        return group._components()
    group.verify_source_copies()
    modules = {}
    if dependency_root:
        sys.path.insert(0, dependency_root)
    try:
        for name in ("operators", "tgv_second_order", "tgv_nvrtc_20261024",
                     "tgv_nvrtc_compact_20261024", "tgv_platform_loader_20261024",
                     "fgs_mapped_then_tgv_20261024"):
            group._load(name, modules)
    finally:
        if dependency_root:
            sys.path.remove(dependency_root)
    cv2 = modules["operators"].cv2
    if dependency_root and not Path(cv2.__file__).resolve().is_relative_to(Path(dependency_root)):
        raise ValueError("OpenCV was imported from outside the configured dependency directory")
    fused = modules["tgv_nvrtc_20261024"]
    fused._kernels = modules["tgv_platform_loader_20261024"]._kernels
    rule = modules["tgv_second_order"].RULE
    if (rule["alpha1"], rule["alpha0"], rule["maxiter"]) != (0.1, 0.2, 500):
        raise ValueError("Frozen TGV rule changed")
    return modules


class FrozenFGSTGV:
    """One production FGS鈫扵GV call. Background and labels belong to the caller."""

    def __init__(self, source_root, *, device="cuda:0"):
        self.source_audit = audit_chain(source_root)
        import torch

        if str(device) != "cuda:0" or torch.cuda.device_count() != 1:
            raise ValueError("FGS鈫扵GV requires one visible CUDA device mapped to cuda:0")
        self.torch = torch
        path = Path(self.source_audit["root"]) / self.source_audit["group_source"]
        spec = importlib.util.spec_from_file_location("_awm_efficiency_round2_fgs_tgv", path)
        self.group = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.group)
        with self.group._LOCK:
            self.modules = load_components(self.group, self.source_audit['linux_dependency_root'])
        self.chain = self.modules["fgs_mapped_then_tgv_20261024"]
        self.last_diagnostics = None

    def __call__(self, rgb, scores):
        self.last_diagnostics = None
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3
                or not isinstance(scores, np.ndarray) or scores.dtype != np.float32 or scores.ndim != 3
                or scores.shape[1:] != rgb.shape[:2] or min(scores.shape) < 1):
            raise ValueError("FGS鈫扵GV requires aligned uint8 HWC RGB and continuous FP32 CHW scores")
        with self.group._LOCK, self.group._module_scope(self.modules), self.group._disabled_cuda_autocast(self.torch):
            result, _, diagnostics = self.chain.refine(scores.view(), rgb.view(), enabled=True,
                                                       cost_limit_seconds=DEPLOYED_COST_GUARD_SECONDS)
        if (result.dtype != scores.dtype or result.shape != scores.shape
                or diagnostics["solver"]["iterations"] != 500 or not diagnostics["solver"]["full_C_joint_projection"]
                or not diagnostics["source_unchanged"] or diagnostics["GT_read"] or diagnostics["SAM3_forwards"]):
            raise ValueError("Frozen FGS鈫扵GV operator returned an incompatible result")
        self.last_diagnostics = diagnostics
        return result

    def verify_replay(self, rgb, scores, result):
        """Check a real warmup image by exact replay outside measured latency."""
        before = self.last_diagnostics
        try:
            replay = self(rgb, scores)
            expected, actual = self.chain.digest(result), self.chain.digest(replay)
            if actual != expected:
                raise ValueError("Frozen FGS鈫扵GV replay differs on identical input")
        finally:
            self.last_diagnostics = before
        return dict(status="PASS", result_sha256=actual, score_sha256=self.chain.digest(scores),
                    rgb_sha256=self.chain.digest(rgb), exact_fp32=True)

    def verify_reference(self):
        """Compare to the original standalone registered factory outside timing."""
        rng = np.random.default_rng(20260917)
        rgb = rng.integers(0, 256, (9, 13, 3), dtype=np.uint8)
        scores = rng.random((4, 9, 13), dtype=np.float32)
        scores[2] = 0
        before = self.last_diagnostics
        autocast = self.torch.is_autocast_enabled("cuda")
        try:
            result = self(rgb, scores)
            factory = self.group.build(self.group.GLOBAL_PARAMETERS, "cuda:0")
            expected = factory(rgb, scores)[CHAIN_MEMBER]
            actual_hash, reference_hash = self.chain.digest(result), self.chain.digest(expected)
            if (actual_hash != reference_hash or self.torch.is_autocast_enabled("cuda") != autocast
                    or np.count_nonzero(result[2])):
                raise ValueError("Efficiency wrapper differs from the original registered FGS鈫扵GV result")
        finally:
            self.last_diagnostics = before
        return dict(status="PASS", input_scope="deterministic synthetic 4脳9脳13, one exact-zero class",
                    output_sha256=actual_hash, reference_sha256=reference_hash,
                    original_factory_bitwise_equal=True, autocast_restored=True)

    def runtime_info(self):
        cv2 = self.modules["operators"].cv2
        compiler = None if self.last_diagnostics is None else self.last_diagnostics["solver"]["compiler"]
        return dict(source=self.source_audit, OpenCV=cv2.__version__, OpenCV_source=str(cv2.__file__),
                    OpenCV_threads=cv2.getNumThreads(), OpenCV_OpenCL_enabled=cv2.ocl.useOpenCL(),
                    Torch=self.torch.__version__, Torch_CUDA=self.torch.version.cuda,
                    GPU=self.torch.cuda.get_device_name(0), compute_capability=list(self.torch.cuda.get_device_capability(0)),
                    solver_dtype="FP32", solver_autocast=False, compiler=compiler)
