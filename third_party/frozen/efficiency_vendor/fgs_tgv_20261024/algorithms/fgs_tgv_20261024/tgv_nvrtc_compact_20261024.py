"""Exact-zero compaction for the explicitly serial-C fused TGV solver.

Unlike Torch's parallel C reduction, each zero class adds literal positivezero
to the serial nonnegative sums and has identicallyzero primal/dual states. Its
removal preserves the order of all nonzero additions. This equivalence is
qualified on actual full/compact outputs; no independent per-class solve.
"""
import hashlib
import math
from pathlib import Path
import time
import torch
import tgv_nvrtc_20261024 as fused

FUSED_SHA='bd11959b3f5c2974ae998cfcb44c4c7712235a2312780b9d955886f1eb37cce0'
RULE=dict(fused.RULE)

@torch.no_grad()
def denoise(source,enabled=True,cost_limit_seconds=60.):
    if hashlib.sha256(Path(fused.__file__).read_bytes()).hexdigest()!=FUSED_SHA:
        raise ValueError('TGV_COMPACT_FUSED_SOURCE_CHANGED')
    if not isinstance(source,torch.Tensor) or source.ndim!=3 or source.dtype!=torch.float32 or min(source.shape)<1:
        raise ValueError('TGV_COMPACT_REQUIRES_FLOAT32_CHW')
    if not isinstance(enabled,bool):raise ValueError('TGV_ENABLED_MUST_BE_BOOL')
    if not enabled:return fused.denoise(source,enabled=False)
    if source.device.type!='cuda' or not source.is_contiguous():raise ValueError('TGV_COMPACT_REQUIRES_CONTIGUOUS_CUDA')
    started=time.perf_counter()
    active=torch.nonzero(source.ne(0).any(dim=(1,2)),as_tuple=False).flatten()
    n=int(active.numel());C=len(source)
    # An allzero image still executes the exact frozen500 steps on one zero
    # representative. Actual iterations are not shortened.
    slim=source.index_select(0,active) if n else torch.zeros_like(source[:1])
    raw,info=fused.denoise(slim,enabled=True,cost_limit_seconds=cost_limit_seconds)
    out=torch.zeros_like(source)
    if n:out.index_copy_(0,active,raw)
    if n<C:
        info['range']=[min(0.,info['range'][0]),max(0.,info['range'][1])]
    effective=max(n,1)
    for key in ('stationarity_u_rms','stationarity_w_rms'):
        info[key]*=math.sqrt(effective/C)
    torch.cuda.synchronize()
    seconds=time.perf_counter()-started
    if seconds>cost_limit_seconds:raise TimeoutError('TGV_COMPACT_TOTAL_WHOLE_IMAGE_COST_GUARD')
    info.update(source_shape=list(source.shape),full_channel_count=C,
        active_class_ids=active.cpu().tolist(),omitted_exact_zero_channels=C-n,
        compact_class_count=n,full_C_joint_projection=True,
        serial_full_C_zero_removal='Algebraic exactzero elimination, retaining all nonzero channels jointly and their order',
        range_includes_restored_zero_classes=True,actual_seconds=seconds,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        compact_runtime='same fixed500 CUDA equations; exactzero class state restoration',
        fused_source_sha256=FUSED_SHA)
    return out,info
