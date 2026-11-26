"""Uniform class-description prototype conditioning, with a random control.

The complete bank is new: no inherited context tensors, masks, lexical queries,
or role-specific neighbor branch. Text encoding and projection remain frozen.
Related-class context is an inherited research idea, not claimed as novel.
"""
from pathlib import Path
from contextlib import nullcontext
import sys,re
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cpe_simplification_20261110'))
from role_context import ContextBank,RoleContextBundle,_snapshot_selected,_json_hash,_tensor_hash

@torch.inference_mode()
def build_contexts(model,selected,num_neighbors=None,*,pool_fn=None):
    if pool_fn is None:
        from activesam.prompts import mean_token_embedding
        pool_fn=mean_token_embedding
    names=tuple(model.prompts);class_ids=tuple(map(int,model.class_of_prompt.detach().cpu().tolist()))
    if not names or len(names)!=len(class_ids):raise ValueError('VOCABULARY_ALIGNMENT')
    frozen=_snapshot_selected(selected,set(class_ids));representative={}
    for i,c in enumerate(class_ids):representative.setdefault(c,i)
    def key(t):return re.sub(r'\s+',' ',t.strip()).casefold()
    inventory={}
    for c in sorted(representative):
        seen=set();inventory[c]=[]
        for t in [t for t,ci in zip(names,class_ids) if ci==c]+list(frozen[c]):
            if key(t) not in seen:seen.add(key(t));inventory[c].append(t)
    encoder=model.text_encoder;cache=encoder.cache;encoder.cache={k:dict(v) for k,v in cache.items()}
    projection=model.sam3.backbone.language_backbone.resizer;pooled={}
    try:
        for t in dict.fromkeys(t for values in inventory.values() for t in values):
            cm=torch.autocast('cuda',dtype=torch.bfloat16) if torch.device(model.device).type=='cuda' else nullcontext()
            with cm:x=pool_fn(encoder([t])).float()
            if x.ndim!=2 or x.shape[0]!=1 or not torch.isfinite(x).all():raise ValueError('INVALID_TEXT_POOL')
            pooled[t]=x[0]
    finally:encoder.cache=cache
    categories=sorted(inventory);index={c:i for i,c in enumerate(categories)}
    prototypes=torch.stack([torch.stack([pooled[t] for t in inventory[c]]).mean(0) for c in categories])
    unit=prototypes/prototypes.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    similarity=unit@unit.T
    similarity.fill_diagonal_(-float('inf'))
    k=min(2,len(categories)-1)
    if k:
        # Stable class-order tie breaking, no label or image information.
        related=torch.argsort(similarity,dim=1,descending=True,stable=True)[:,:k]
        generator=torch.Generator(device='cpu').manual_seed(71821)
        random=[]
        for i in range(len(categories)):
            available=torch.tensor([j for j in range(len(categories)) if j!=i])
            random.append(available[torch.randperm(len(available),generator=generator)[:k]])
        random=torch.stack(random).to(prototypes.device)
    else:
        related=random=torch.empty((len(categories),0),dtype=torch.long,device=prototypes.device)
    qspec=[];qrows={}
    for c in categories:
        for t in frozen[c]:
            if (c,t) not in qrows:qrows[c,t]=len(qspec);qspec.append((c,t))
    all_classes=list(class_ids)+[c for c,t in qspec]
    routing=torch.tensor([index[c] for c in all_classes],device=prototypes.device)
    outputs={}
    for arm,refs in [('related_prototypes',related),('random_prototypes',random)]:
        source=torch.cat([prototypes[:,None],prototypes[refs]/k],dim=1) if k else prototypes[:,None]
        tokens=projection(source.to(projection.weight.dtype)).float().index_select(0,routing)
        mask=torch.zeros(tokens.shape[:2],dtype=torch.bool,device=tokens.device)
        if not torch.isfinite(tokens).all():raise ValueError('NONFINITE_CONTEXT')
        n=len(names)
        metadata=dict(protocol='CLASS_DESCRIPTION_PROTOTYPE_RELATIONS_V1',arm=arm,
            formula='p_c=mean pooled embeddings of unique frozen class A aliases and Q; context=[P(p_c),P(p_j/k) for k reference classes]',
            selection='cosine nearest class prototypes, exclude own class' if arm=='related_prototypes' else 'fixed seed71821 uniform class sampling without replacement, exclude own class',
            reference_count=k,seed=71821 if arm=='random_prototypes' else None,
            prototype_sources={str(c):v for c,v in inventory.items()},
            reference_classes={str(c):[categories[j] for j in refs[i].cpu().tolist()] for i,c in enumerate(categories)},
            identical_context_for_A_Q1_Q2_of_same_class=True,
            wordnet_used=False,original_context_values_read=False,original_context_masks_read=False,
            old_num_neighbors_argument_ignored=True,slots=1+k,
            GT_read=False,training=False,new_model=False,selected_prompts_unchanged=True,
            source_sha256=_json_hash(inventory),candidate_tokens_sha256=_tensor_hash(tokens),candidate_mask_sha256=_tensor_hash(mask))
        outputs[arm]=RoleContextBundle(ContextBank(tokens[:n],mask[:n]),ContextBank(tokens[n:],mask[n:]),qrows,
            representative,frozen,metadata,model,model.context)
    return outputs
