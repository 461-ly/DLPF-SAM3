"""Separate real CUDA/optional native-MMCV probe; no model or GT."""
from a10_bootstrap import ensure_cache,progress,publish
ensure_cache()
from pathlib import Path
import argparse,importlib.util,json
def main():
    p=argparse.ArgumentParser();p.add_argument('--paths',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.paths).read_text());progress('CUDA_DEPENDENCY_IMPORT_BEGIN')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('REAL_CUDA_NOT_AVAILABLE')
    if torch.__version__!='2.8.0+cu128' or torch.version.cuda!='12.8':raise RuntimeError('TORCH_VERSION_OR_CUDA_BUILD_CHANGED')
    torch.manual_seed(71821);torch.cuda.reset_peak_memory_stats()
    from torch.nn.attention import sdpa_kernel,SDPBackend
    import torch.nn.functional as F
    q=torch.randn(1,2,16,32,device='cuda',dtype=torch.float16)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):y=F.scaled_dot_product_attention(q,q,q)
    torch.cuda.synchronize()
    if y.dtype!=torch.float16 or not torch.isfinite(y).all():raise RuntimeError('NATIVE_FP16_EFFICIENT_ATTENTION_FAILED')
    report=dict(status='REAL_CUDA_CORE_PROBE_PASS',GPU_name=torch.cuda.get_device_name(0),
        GPU_total_bytes=torch.cuda.get_device_properties(0).total_memory,capability=list(torch.cuda.get_device_capability(0)),
        torch=torch.__version__,cuda_build=torch.version.cuda,efficient_FP16_attention='PASS',GT_read=False,
        native_mmcv_ops=dict(status='NOT_AVAILABLE_NOT_TESTED',required_by_frozen_image_path=False))
    import mmcv
    if importlib.util.find_spec('mmcv._ext') is not None:
        from mmcv.ops import nms
        boxes=torch.tensor([[0,0,10,10],[1,1,9,9],[20,20,30,30]],device='cuda',dtype=torch.float32)
        scores=torch.tensor([.9,.8,.7],device='cuda');dets,ids=nms(boxes,scores,.5);torch.cuda.synchronize()
        if ids.cpu().tolist()!=[0,2]:raise RuntimeError('NATIVE_MMCV_CUDA_NMS_WRONG_RESULT')
        report['native_mmcv_ops']=dict(status='PASS_ONE_NATIVE_CUDA_NMS',input_dtype='float32 required by this isolated operator probe',all_mmcv_ops_certified=False)
    elif cfg.get('require_native_mmcv_ops',False):raise RuntimeError('NATIVE_MMCV_OPS_REQUIRED_BUT_UNAVAILABLE')
    report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    publish(Path(a.output)/'cuda_probe.json',report);progress('CUDA_PROBE_COMPLETE',report=report)
if __name__=='__main__':main()
