"""One frozen FGS-mapped.25 -> TGV500 raw composition; no GT or model."""
import ast
import hashlib
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).absolute().parent
BOUND = {
    'evaluate_fgs_author_mapping.py': '163bc9969fa54cdae07c40740890790a1698fb1e7611fb58276ffe4942dcacc1',
    'tgv_nvrtc_compact_20261024.py': '2d8b095e5ee10921e5bb30c57d5e6e53634baacdd3293f9d087d37de17609942',
    'tgv_nvrtc_20261024.py': 'bd11959b3f5c2974ae998cfcb44c4c7712235a2312780b9d955886f1eb37cce0'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def fgs_functions():
    """Reuse exact two original functions without its CUDA=-1 module side effect."""
    import operators as op
    for name, expected in BOUND.items():
        if sha(HERE/name) != expected:
            raise ValueError('CHAIN_FROZEN_SOURCE_CHANGED:'+name)
    path = HERE/'evaluate_fgs_author_mapping.py'
    nodes = [n for n in ast.parse(path.read_text(encoding='utf-8')).body
             if isinstance(n, ast.FunctionDef) and n.name in ('build', 'filtered_channel')]
    assert {n.name for n in nodes} == {'build', 'filtered_channel'}
    context = dict(np=np, op=SimpleNamespace(cv2=op.cv2),
                   MAPPED_LAMBDA=1.5*900.*4.**2/(4.**3-1.), RANGE_TOLERANCE=1e-4)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), context)
    return context['build'], context['filtered_channel']


def fgs_continuous(scores, rgb):
    build, filtered_channel = fgs_functions(); operator = build(rgb)
    out = np.zeros_like(scores)
    for cid, source in enumerate(scores):
        if np.any(source):
            filtered, _ = filtered_channel(operator, source)
            out[cid] = .75*source+.25*filtered
    return out


def refine(scores, rgb, enabled=True, cost_limit_seconds=60.):
    assert scores.dtype == np.float32 and scores.ndim == 3 and scores.shape[1:] == rgb.shape[:2]
    assert rgb.dtype == np.uint8 and rgb.shape[-1] == 3
    assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
    before = digest(scores), digest(rgb)
    scores.setflags(write=False); rgb.setflags(write=False)
    if not enabled:
        return scores, scores, dict(disabled_exact=True, GT_read=False, SAM3_forwards=0)
    import torch
    import tgv_nvrtc_compact_20261024 as tgv
    torch.cuda.empty_cache(); started = time.perf_counter()
    first = fgs_continuous(scores, rgb); fgs_seconds = time.perf_counter()-started
    first.setflags(write=False)
    x = torch.tensor(first, dtype=torch.float32, device='cuda:0')
    raw, solver = tgv.denoise(x, cost_limit_seconds=cost_limit_seconds)
    assert solver['iterations'] == 500 and solver['full_C_joint_projection']
    assert not solver['GT_read'] and not solver['neural_forwards'] and not solver['convergence_certified']
    assert torch.isfinite(raw).all() and raw.shape == x.shape
    result = raw.clamp(0, 1).cpu().numpy()
    assert np.array_equal(x.cpu().numpy(), first)
    peak = int(torch.cuda.max_memory_allocated()); del x, raw
    torch.cuda.synchronize(); elapsed = time.perf_counter()-started
    assert before == (digest(scores), digest(rgb))
    if elapsed > cost_limit_seconds:
        raise TimeoutError('FGS_TGV_CHAIN_WHOLE_IMAGE_COST_GUARD')
    return result, first, dict(fgs_seconds=fgs_seconds, total_seconds=elapsed,
        solver=solver, gpu_peak_bytes=peak, source_unchanged=True,
        original_source_hashes=dict(BOUND), GT_read=False, SAM3_forwards=0,
        projection='FGS range-checked clip then residual.25; TGV explicit clip[0,1]')
