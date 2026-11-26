"""Lossless static NEW context banks for dataset-level resume consistency."""
from dataclasses import replace
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from role_context import ContextBank,_json_hash,_tensor_hash

def freeze_bank(bank,root,spec,publish_json,save_npz):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    data=root/'bank.npz';receipt=root/'receipt.json';spec_hash=_json_hash(spec)
    if data.exists()!=receipt.exists():raise ValueError('ORPHAN_CONTEXT_CACHE_PRESERVED')
    if not data.exists():
        save_npz(data,anchor_tokens=bank.anchor_bank.tokens.cpu().numpy(),anchor_mask=bank.anchor_bank.mask.cpu().numpy(),
            auxiliary_tokens=bank.auxiliary_bank.tokens.cpu().numpy(),auxiliary_mask=bank.auxiliary_bank.mask.cpu().numpy())
        publish_json(receipt,dict(schema='STATIC_NEW_CONTEXT_BANK_FP32_V1',source_spec_sha256=spec_hash,
            bank_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),metadata=bank.metadata,
            source_spec=spec,GT_used=False,original_context_cached=False))
    meta=json.loads(receipt.read_text(encoding='utf-8'))
    actual_sha=hashlib.sha256(data.read_bytes()).hexdigest()
    if meta['source_spec_sha256']!=spec_hash or meta['bank_sha256']!=actual_sha:raise ValueError('CONTEXT_CACHE_IDENTITY_OR_SHA_CHANGED')
    with np.load(data,allow_pickle=False) as z:
        keys={'anchor_tokens','anchor_mask','auxiliary_tokens','auxiliary_mask'}
        if set(z.files)!=keys:raise ValueError('CONTEXT_CACHE_KEYS_CHANGED')
        cached={k:z[k].copy() for k in keys}
    for prefix,current in (('anchor',bank.anchor_bank),('auxiliary',bank.auxiliary_bank)):
        x=cached[prefix+'_tokens'];m=cached[prefix+'_mask']
        if x.dtype!=np.float32 or m.dtype!=np.bool_ or tuple(x.shape)!=tuple(current.tokens.shape) or tuple(m.shape)!=tuple(current.mask.shape) or not np.isfinite(x).all():raise ValueError('CONTEXT_CACHE_DTYPE_SHAPE_OR_RANGE')
    device=bank.anchor_bank.tokens.device
    a=ContextBank(torch.from_numpy(cached['anchor_tokens']).to(device),torch.from_numpy(cached['anchor_mask']).to(device))
    q=ContextBank(torch.from_numpy(cached['auxiliary_tokens']).to(device),torch.from_numpy(cached['auxiliary_mask']).to(device))
    metadata=dict(meta['metadata'])
    if _tensor_hash(torch.cat([a.tokens,q.tokens]))!=metadata['candidate_tokens_sha256'] or _tensor_hash(torch.cat([a.mask,q.mask]))!=metadata['candidate_mask_sha256']:raise ValueError('CONTEXT_CACHE_TENSOR_HASH_CHANGED')
    metadata.update(source_text_sha256=_json_hash(dict(spec=spec_hash,bank_sha256=actual_sha)),
        static_context_cache_sha256=actual_sha,
        fresh_rebuild_tokens_sha256=bank.metadata['candidate_tokens_sha256'],
        static_cache_lossless_FP32=True)
    return replace(bank,anchor_bank=a,auxiliary_bank=q,metadata=metadata)
