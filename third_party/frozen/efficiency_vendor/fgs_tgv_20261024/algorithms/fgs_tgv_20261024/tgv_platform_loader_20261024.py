"""Platform-only loader for the source-pinned TGV CUDA string.

This module does not patch the frozen operator or attach to an evaluator.
Its callable has the same return interface as frozen._kernels(device). Windows
delegates to that loader. Linux compiles the identical source for the actual
device, then uses the current Torch context. Actual Linux execution is NOT
qualified by the accompanying CPU mock tests.
"""
from __future__ import annotations

import ast
import ctypes as ct
import ctypes.util
import hashlib
import importlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).parent
SOURCE_HASHES = {
    "tgv_nvrtc_20261024.py": "bd11959b3f5c2974ae998cfcb44c4c7712235a2312780b9d955886f1eb37cce0",
    "tgv_second_order.py": "dbec1633cb12cd6f16fcf8a6a246d99bacb2d82159a2c73f47bd68890c0b0961",
}
CUDA_SHA256 = "4bdbb4525cb4b89b45c3f95459b1480ce1aa4be0c8f4b35abf38545c11a66832"
EXPECTED_TORCH_CUDA = "12.8"


def verify_frozen_sources(root=HERE):
    """CPU-only validation; no frozen module import or CUDA initialization."""
    root = Path(root)
    actual = {}
    for name, expected in SOURCE_HASHES.items():
        actual[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual[name] != expected:
            raise ValueError("TGV_PLATFORM_FROZEN_SOURCE_CHANGED:" + name)
    tree = ast.parse((root / "tgv_nvrtc_20261024.py").read_text(encoding="utf-8"))
    strings = [ast.literal_eval(node.value) for node in tree.body
               if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "CUDA" for target in node.targets)]
    if len(strings) != 1 or hashlib.sha256(strings[0].encode()).hexdigest() != CUDA_SHA256:
        raise ValueError("TGV_PLATFORM_KERNEL_SOURCE_CHANGED")
    return dict(source_hashes=actual, cuda_source_sha256=CUDA_SHA256)


def _unique(values):
    return list(dict.fromkeys(str(value) for value in values if value))


def discover_linux_libraries(*, search_paths=None, torch_root=None, cuda_home=None,
                             nvrtc_library=None, driver_library=None, find_library=None):
    """CPU filesystem/loader-name inventory. Candidates are not loadability proof.

    Explicit paths fail closed if absent. No toolkit, compiler or package is
    installed. In particular CUDA toolkit driver stubs are never searched.
    """
    find_library = ctypes.util.find_library if find_library is None else find_library
    roots = []
    if torch_root is not None:
        roots.append(Path(torch_root) / "lib")
    for entry in sys.path if search_paths is None else search_paths:
        if entry:
            roots.extend((Path(entry) / "nvidia" / "cuda_nvrtc" / "lib",
                          Path(entry) / "cuda_nvrtc" / "lib"))
    cuda_home = os.environ.get("CUDA_HOME") if cuda_home is None else cuda_home
    if cuda_home:
        roots.extend((Path(cuda_home) / "lib64", Path(cuda_home) / "targets" / "x86_64-linux" / "lib"))
    roots = _unique(roots)
    nvrtc = []
    if nvrtc_library:
        path = Path(nvrtc_library)
        if not path.is_file():
            raise FileNotFoundError("TGV_EXPLICIT_NVRTC_LIBRARY_MISSING:" + str(path))
        nvrtc.append(str(path))
    else:
        for root in roots:
            nvrtc.extend(str(path) for path in sorted(Path(root).glob("libnvrtc.so*")) if path.is_file())
        soname = find_library("nvrtc")
        if soname:
            nvrtc.append(soname)
    if not nvrtc:
        raise FileNotFoundError("TGV_LINUX_NVRTC_NOT_DISCOVERED")
    if driver_library:
        path = Path(driver_library)
        if not path.is_file() or "stubs" in path.parts:
            raise FileNotFoundError("TGV_EXPLICIT_DRIVER_MISSING_OR_STUB:" + str(path))
        drivers = [str(path)]
    else:
        drivers = _unique([find_library("cuda"), "libcuda.so.1"])
    builtins = []
    for root in roots + [str(Path(path).parent) for path in nvrtc if Path(path).is_absolute()]:
        builtins.extend(str(path) for path in Path(root).glob("*nvrtc-builtins*.so*") if path.is_file())
    return dict(nvrtc_candidates=_unique(nvrtc), driver_candidates=drivers,
                builtin_file_candidates=_unique(builtins), searched_directories=roots,
                candidate_existence_is_not_loadability=True)


def _bind(library, name, arguments, result=ct.c_int):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


def declare_nvrtc_abi(rtc):
    pv, pi, psz = ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int), ct.POINTER(ct.c_size_t)
    text_array = ct.POINTER(ct.c_char_p)
    _bind(rtc, "nvrtcVersion", [pi, pi])
    _bind(rtc, "nvrtcGetNumSupportedArchs", [pi])
    _bind(rtc, "nvrtcGetSupportedArchs", [pi])
    _bind(rtc, "nvrtcCreateProgram", [pv, ct.c_char_p, ct.c_char_p, ct.c_int, text_array, text_array])
    _bind(rtc, "nvrtcCompileProgram", [ct.c_void_p, ct.c_int, text_array])
    _bind(rtc, "nvrtcGetProgramLogSize", [ct.c_void_p, psz])
    _bind(rtc, "nvrtcGetProgramLog", [ct.c_void_p, ct.c_void_p])
    _bind(rtc, "nvrtcGetPTXSize", [ct.c_void_p, psz])
    _bind(rtc, "nvrtcGetPTX", [ct.c_void_p, ct.c_void_p])
    _bind(rtc, "nvrtcDestroyProgram", [pv])


def declare_driver_abi(driver):
    pv, pi = ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int)
    _bind(driver, "cuDriverGetVersion", [pi])
    _bind(driver, "cuCtxGetCurrent", [pv])
    _bind(driver, "cuModuleLoadData", [pv, ct.c_void_p])
    _bind(driver, "cuModuleGetFunction", [pv, ct.c_void_p, ct.c_char_p])
    _bind(driver, "cuLaunchKernel", [ct.c_void_p, *([ct.c_uint] * 7), ct.c_void_p, pv, ct.c_void_p])


def _check(code, operation):
    if code:
        raise RuntimeError(f"TGV_PLATFORM_{operation}_ERROR_{code}")


def _nvrtc_version(rtc):
    major, minor = ct.c_int(), ct.c_int()
    _check(rtc.nvrtcVersion(ct.byref(major), ct.byref(minor)), "NVRTC_VERSION")
    return major.value, minor.value


def compile_same_source(rtc, source, capability):
    """NVRTC-only stage; it can be CPU-tested without loading CUDA driver."""
    if hashlib.sha256(source.encode()).hexdigest() != CUDA_SHA256:
        raise ValueError("TGV_PLATFORM_KERNEL_SOURCE_CHANGED")
    target = int(capability[0]) * 10 + int(capability[1])
    count = ct.c_int()
    _check(rtc.nvrtcGetNumSupportedArchs(ct.byref(count)), "SUPPORTED_ARCH_COUNT")
    arches = (ct.c_int * count.value)()
    _check(rtc.nvrtcGetSupportedArchs(arches), "SUPPORTED_ARCHS")
    if target not in list(arches):
        raise RuntimeError(f"TGV_ACTUAL_DEVICE_ARCH_NOT_SUPPORTED:{target}:{list(arches)}")
    options = [f"--gpu-architecture=compute_{target}".encode(), b"--std=c++11", b"--fmad=false"]
    args = (ct.c_char_p * len(options))(*options)
    program = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(program), source.encode(), b"tgv_fused.cu", 0, None, None), "CREATE")
    try:
        result = rtc.nvrtcCompileProgram(program, len(options), args)
        size = ct.c_size_t()
        _check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)), "LOGSIZE")
        log = ct.create_string_buffer(max(size.value, 1))
        _check(rtc.nvrtcGetProgramLog(program, log), "LOG")
        if result:
            raise RuntimeError(f"TGV_NVRTC_COMPILE_{result}: {log.value.decode(errors='replace')}")
        _check(rtc.nvrtcGetPTXSize(program, ct.byref(size)), "PTXSIZE")
        ptx = ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetPTX(program, ptx), "PTX")
        info = dict(compile_options=[option.decode() for option in options],
                    compile_log=log.value.decode(errors="replace"), gpu_arch=list(capability),
                    nvrtc_supported_archs=list(arches), cuda_source_sha256=CUDA_SHA256,
                    ptx_sha256=hashlib.sha256(ptx.raw).hexdigest())
        return ptx, info
    finally:
        _check(rtc.nvrtcDestroyProgram(ct.byref(program)), "DESTROY")


def _mapped_library_paths():
    """Best-effort identity only. An unavailable /proc must not invent paths."""
    try:
        lines = Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
    except OSError:
        return dict(available=False, paths=[])
    paths = _unique(line.split()[-1] for line in lines if "/" in line
                    and any(name in line for name in ("libnvrtc", "libcuda.so")))
    return dict(available=True, paths=paths)


class PlatformKernelLoader:
    """Opt-in callable; creating it does not load a library or initialize CUDA."""
    def __init__(self, *, nvrtc_library=None, driver_library=None, cuda_home=None):
        self.options = dict(nvrtc_library=nvrtc_library, driver_library=driver_library, cuda_home=cuda_home)
        self.cache = {}

    def __call__(self, device):
        pins = verify_frozen_sources()
        frozen = importlib.import_module("tgv_nvrtc_20261024")
        if Path(frozen.__file__).absolute() != (HERE / "tgv_nvrtc_20261024.py").absolute():
            raise ValueError("TGV_PLATFORM_WRONG_IMPORTED_SOURCE")
        if os.name == "nt":
            return frozen._kernels(device)
        if not sys.platform.startswith("linux"):
            raise RuntimeError("TGV_PLATFORM_UNSUPPORTED_OS")
        torch = importlib.import_module("torch")
        if torch.version.cuda != EXPECTED_TORCH_CUDA:
            raise RuntimeError("TGV_PLATFORM_TORCH_CUDA_PROTOCOL_CHANGED")
        if not torch.cuda.is_initialized():
            raise RuntimeError("TGV_PLATFORM_REQUIRES_EXISTING_TORCH_CUDA_CONTEXT")
        key = int(device.index if device.index is not None else torch.cuda.current_device())
        if key in self.cache:
            return self.cache[key]
        discovery = discover_linux_libraries(torch_root=Path(torch.__file__).parent, **self.options)
        rtc = None
        errors = []
        for candidate in discovery["nvrtc_candidates"]:
            try:
                trial = ct.CDLL(candidate)
                declare_nvrtc_abi(trial)
                version = _nvrtc_version(trial)
                if version != (12, 8):
                    raise RuntimeError(f"TGV_NVRTC_VERSION_MUST_MATCH_TORCH_12_8:{version}")
                rtc, rtc_path = trial, candidate
                break
            except (OSError, AttributeError, RuntimeError) as error:
                errors.append(dict(candidate=candidate, error=str(error)))
        if rtc is None:
            raise RuntimeError("TGV_LINUX_NO_COMPATIBLE_NVRTC:" + repr(errors))
        driver = None
        for candidate in discovery["driver_candidates"]:
            try:
                trial = ct.CDLL(candidate)
                declare_driver_abi(trial)
                driver, driver_path = trial, candidate
                break
            except (OSError, AttributeError) as error:
                errors.append(dict(candidate=candidate, error=str(error)))
        if driver is None:
            raise RuntimeError("TGV_LINUX_CUDA_DRIVER_UNLOADABLE:" + repr(errors))
        with torch.cuda.device(device):
            context = ct.c_void_p()
            _check(driver.cuCtxGetCurrent(ct.byref(context)), "CURRENT_CONTEXT")
            if not context.value:
                raise RuntimeError("TGV_LINUX_TORCH_CURRENT_CONTEXT_MISSING")
            capability = torch.cuda.get_device_capability(key)
            ptx, compiler = compile_same_source(rtc, frozen.CUDA, capability)
            module = ct.c_void_p()
            _check(driver.cuModuleLoadData(ct.byref(module), ptx), "MODULE")
            functions = []
            for name in (b"dual", b"primal"):
                function = ct.c_void_p()
                _check(driver.cuModuleGetFunction(ct.byref(function), module, name), "FUNCTION")
                functions.append(function)
        driver_version = ct.c_int()
        _check(driver.cuDriverGetVersion(ct.byref(driver_version)), "DRIVER_VERSION")
        compiler.update(pins, nvrtc_version=list(version), driver_version=driver_version.value,
                        loaded_nvrtc_argument=rtc_path, loaded_driver_argument=driver_path,
                        library_discovery=discovery, attempted_library_errors=errors,
                        mapped_libraries=_mapped_library_paths(),
                        runtime="Linux CDLL NVRTC + current Torch CUDA driver context",
                        no_algorithm_or_precision_fallback=True,
                        neural_protocol="Unchanged FP16 model; TGV postprocessing FP32 with original source")
        # Tuple layout matches frozen._kernels; Linux has no add_dll_directory handle.
        loaded = (driver, module, functions, None, rtc, compiler)
        self.cache[key] = loaded
        return loaded


_default_loader = PlatformKernelLoader()


def _kernels(device):
    """Drop-in loader interface, intentionally not installed into frozen code."""
    return _default_loader(device)
