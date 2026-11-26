from pathlib import Path
import importlib.util,os,sys
from a10_bootstrap import progress

def configure_frozen_imports(reg):
    """Restore the immutable False TF32 contract BEFORE model construction.

    Ampere SAM3 import enables TF32. No model forward is executed until this
    import side effect is restored and the original numeric gate passes.
    """
    import torch
    from full8_common import PROJECT,load,sha
    from runtime_support import import_file,sealed_worker
    p=reg['runtime_paths'];cfg=reg['execution_settings'];bundle=Path(p['bundle_root'])
    sys.path[:0]=[str(bundle/'src'),str(bundle),str(bundle/'vendor/activesam_v2')]
    import mmcv
    native=importlib.util.find_spec('mmcv._ext') is not None
    if not native and not cfg.get('allow_frozen_mmcv_import_shim',False):raise RuntimeError('MMCV_NATIVE_EXTENSION_ABSENT_SHIM_NOT_AUTHORIZED')
    if native:
        import mmcv.ops # binary import failures are NOT hidden by a shim
    import_file('_a10_exact_frozen_mmcv_import_adapter',p['mmcv_compat']).install()
    import nltk
    nltk.data.path[:]=[cfg['nltk_data']]
    progress('SAM3_IMPORT_BEGIN',native_mmcv_extension=native)
    from abcd import model_factory,v2_adapter,fusion
    from activesam import segmentor,sam3_utils
    from sam3 import model_builder
    from sam3.model import model_misc,sam3_image,maskformer_segmentation,decoder,sam3_image_processor
    contract=load(p['contract_path']);expected=contract['numeric_policy']
    if expected['matmul_allow_tf32'] is not False:raise RuntimeError('UNEXPECTED_FROZEN_NUMERIC_CONTRACT')
    before=bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32=False
    policy=sealed_worker(p).numeric_policy(torch,p['wrapper'],expected)
    detail=dict(before_import_restoration=before,matmul_allow_tf32_after=False,model_forward_before_restoration=False,
        frozen_policy_unchanged=True,original_wrapper_unchanged=True,policy=policy,
        native_mmcv_extension=native,frozen_import_only_shim_used=not native)
    progress('SAM3_IMPORT_AND_FROZEN_NUMERIC_GATE_PASS',detail=detail)
    return detail
