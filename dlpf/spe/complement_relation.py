"""Controlled own-cue replacement, retaining the NEW prototype references."""
from dataclasses import replace
from contextlib import nullcontext
import re,torch
from relation_context import build_contexts as build_reference_banks
from role_context import ContextBank,_tensor_hash

@torch.inference_mode()
def build_contexts(model,selected,num_neighbors=None,*,pool_fn=None):
    base=build_reference_banks(model,selected,pool_fn=pool_fn)['related_prototypes']
    if pool_fn is None:
        from activesam.prompts import mean_token_embedding
        pool_fn=mean_token_embedding
    inventory={int(c):v for c,v in base.metadata['prototype_sources'].items()}
    def key(t):return re.sub(r'\s+',' ',t.strip()).casefold()
    specs=list(zip(map(int,model.class_of_prompt.detach().cpu().tolist()),model.prompts))
    q=[None]*len(base.auxiliary_rows)
    for (c,t),i in base.auxiliary_rows.items():q[i]=(c,t)
    specs+=q
    sources=[[t for t in inventory[c] if key(t)!=key(current)] for c,current in specs]
    tokens=torch.cat([base.anchor_bank.tokens,base.auxiliary_bank.tokens]).clone()
    mask=torch.cat([base.anchor_bank.mask,base.auxiliary_bank.mask]).clone()
    encoder=model.text_encoder;cache=encoder.cache;encoder.cache={k:dict(v) for k,v in cache.items()};pooled={}
    projection=model.sam3.backbone.language_backbone.resizer
    try:
        for t in dict.fromkeys(t for texts in sources for t in texts):
            scope=torch.autocast('cuda',dtype=torch.bfloat16) if torch.device(model.device).type=='cuda' else nullcontext()
            with scope:x=pool_fn(encoder([t])).float()
            if x.ndim!=2 or x.shape[0]!=1 or not torch.isfinite(x).all():raise ValueError('INVALID_COMPLEMENT_EMBEDDING')
            pooled[t]=x[0]
        for i,texts in enumerate(sources):
            if texts:
                peer=torch.stack([pooled[t] for t in texts]).mean(0)
                tokens[i,0]=projection(peer[None].to(projection.weight.dtype)).float()[0]
                mask[i,0]=False
            else:
                tokens[i,0]=0;mask[i,0]=True
    finally:encoder.cache=cache
    n=len(model.prompts);meta=dict(base.metadata)
    meta.update(protocol='COMPLEMENT_MEAN_WITH_DESCRIPTION_REFERENCES_V1',
        arm='complement_relation',identical_context_for_A_Q1_Q2_of_same_class=False,
        same_set_difference_mean_rule_for_A_Q=True,
        own_cue='P(mean pooled embeddings of class descriptions other than current text); absent -> zero and mask; no fallback',
        reference_tokens_unchanged_from_new_related_prototypes=True,
        own_sources_per_prompt=[dict(class_id=c,current_text=t,sources=s) for (c,t),s in zip(specs,sources)],
        valid_counts_per_prompt=(~mask).sum(1).cpu().tolist(),
        candidate_tokens_sha256=_tensor_hash(tokens),candidate_mask_sha256=_tensor_hash(mask))
    return {'complement_relation':replace(base,anchor_bank=ContextBank(tokens[:n],mask[:n]),auxiliary_bank=ContextBank(tokens[n:],mask[n:]),metadata=meta)}
