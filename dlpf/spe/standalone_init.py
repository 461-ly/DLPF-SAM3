"""Opt-in initialization adapter for the replacement-only deployment path.

Paired research keeps the original initialization to retain its control arm.
Replacement-only initialization need not construct the original lexical bank.
No vendor source is edited. Real GPU deployment of this adapter is NOT_RUN.
"""
from contextlib import contextmanager,nullcontext
import torch

class EmptyInitializationBank:
    @torch.inference_mode()
    def __init__(self,text_encoder,names,projection,num_neighbors,num_hypernyms):
        # Preserve vocabulary text-cache priming without any lexical query.
        if text_encoder is not None:
            cm=torch.autocast('cuda',dtype=torch.bfloat16) if projection.weight.device.type=='cuda' else nullcontext()
            with cm:text_encoder(names)
        self.tokens=torch.empty((len(names),0,projection.out_features),
            dtype=torch.float32,device=projection.weight.device)
        self.mask=torch.empty((len(names),0),dtype=torch.bool,device=projection.weight.device)
    def __call__(self,prompt_ids):
        return self.tokens[prompt_ids].transpose(0,1),self.mask[prompt_ids]

@contextmanager
def replacement_only_initialization(segmentor_module=None):
    if segmentor_module is None:
        from activesam import segmentor as segmentor_module
    original=segmentor_module.ContextTokens
    segmentor_module.ContextTokens=EmptyInitializationBank
    try:yield
    finally:segmentor_module.ContextTokens=original
