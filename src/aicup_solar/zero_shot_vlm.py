"""WP21 no-training yes/no token-margin scorer and fixed score fusions."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.metrics import average_precision_score


def token_pair(tokenizer):
    yes=tokenizer.encode('yes',add_special_tokens=False);no=tokenizer.encode('no',add_special_tokens=False)
    if len(yes)!=1 or len(no)!=1 or yes==no:raise ValueError('Expected distinct single-token lowercase yes/no')
    return yes[0],no[0]


def last_valid_hidden(hidden,attention_mask):
    if hidden.shape[:2]!=attention_mask.shape:raise ValueError('Hidden/mask shape mismatch')
    if not bool(attention_mask.any(-1).all()):raise ValueError('Empty input sequence')
    positions=torch.arange(hidden.shape[1],device=hidden.device)[None].expand(attention_mask.shape)
    indices=positions.masked_fill(~attention_mask.bool(),-1).max(-1).values
    return hidden[torch.arange(len(hidden),device=hidden.device),indices]


def yes_no_margin(hidden,lm_head,token_ids):
    """logp(yes)-logp(no) = logit(yes)-logit(no); no vocabulary normalization.

    Only two output rows are materialized. Float32 accumulation avoids BF16
    quantization of a small difference; LM head itself remains unquantized.
    """
    weight=lm_head.weight[list(token_ids)].float()
    bias=lm_head.bias[list(token_ids)].float() if getattr(lm_head,'bias',None) is not None else None
    logits=F.linear(hidden.float(),weight,bias)
    return logits[:,0]-logits[:,1]


@torch.inference_mode()
def score_batch(model,processor,images,prompts,*,verify_dense=False):
    conversations=[[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}] for image,prompt in zip(images,prompts,strict=True)]
    processor.tokenizer.padding_side='left'
    batch=processor.apply_chat_template(conversations,tokenize=True,processor_kwargs={'padding':True},add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda')
    output=model.model(**batch,use_cache=False,return_dict=True)
    hidden=last_valid_hidden(output.last_hidden_state,batch['attention_mask']);ids=token_pair(processor.tokenizer)
    margin=yes_no_margin(hidden,model.lm_head,ids);verification=None
    if verify_dense:
        # Last position only; never full sequence x full vocabulary.
        chunks=[];bias=getattr(model.lm_head,'bias',None)
        for start in range(0,len(model.lm_head.weight),4096):
            chunks.append(F.linear(hidden.float(),model.lm_head.weight[start:start+4096].float(),None if bias is None else bias[start:start+4096].float()))
        dense=torch.log_softmax(torch.cat(chunks,dim=-1),dim=-1)
        reference=dense[:,ids[0]]-dense[:,ids[1]]
        error=float((reference-margin).abs().max())
        if error>.005:raise AssertionError(f'Two-row/dense token margin differs: {error}')
        verification=dict(max_abs_error=error,yes_token=ids[0],no_token=ids[1])
    return margin.cpu().numpy(),dict(input_width=batch['input_ids'].shape[1],image_grids=batch['image_grid_thw'].cpu().tolist(),verification=verification)


def empirical_rank(values,reference):
    ref=np.sort(np.asarray(reference,float));values=np.asarray(values,float)
    if not len(ref) or not np.isfinite(ref).all() or not np.isfinite(values).all():raise ValueError('Finite nonempty CDF inputs required')
    return (np.searchsorted(ref,values,side='left')+np.searchsorted(ref,values,side='right'))/(2*len(ref))


def fusion_scores(vlm,base,*,vlm_reference=None,base_reference=None,gate=False):
    vlm=np.asarray(vlm,float);base=np.asarray(base,float)
    if vlm.shape!=base.shape:raise ValueError('Fusion score shape mismatch')
    rank=(empirical_rank(vlm,vlm if vlm_reference is None else vlm_reference)+empirical_rank(base,base if base_reference is None else base_reference))/2
    result=dict(vlm=vlm,rank_average=rank)
    if gate:
        band=(base>=4)&(base<8);score=base.copy();score[band]=4+4*expit(vlm[band]);result['band_gate']=score
    return result


def group_ap(labels,scores,groups):
    labels=np.asarray(labels,bool);scores=np.asarray(scores,float);groups=np.asarray(groups)
    if labels.shape!=scores.shape or groups.shape!=scores.shape or not np.isfinite(scores).all():raise ValueError('Invalid AP arrays')
    result={}
    for group in sorted(set(groups)):
        own=groups==group;y=labels[own];p=scores[own]
        result[str(group)]=dict(modules=int(own.sum()),positives=int(y.sum()),ap=float(average_precision_score(y,p)) if y.any() else None)
    valid=[r['ap'] for r in result.values() if r['ap'] is not None]
    return dict(groups=result,macro_ap=float(np.mean(valid)) if valid else None,positive_groups=len(valid))


def threshold_grid(values,method):
    values=np.asarray(values,float)
    if method=='band_gate':values=values[(values>=4)&(values<=8)]
    grid=np.unique(np.quantile(values,np.linspace(0,1,101))).tolist() if len(values) else []
    if method=='band_gate':return sorted(set(grid+[4.,8.]))
    if not len(values):raise ValueError('No score values')
    return [float(np.nextafter(values.min(),-np.inf)),*grid,float(np.nextafter(values.max(),np.inf))]


def choose_threshold(scorer,scores,method,ids=None):
    rows=[dict(threshold=t,**scorer.score(np.asarray(scores)>=t,ids)) for t in threshold_grid(scores,method)]
    best=max(rows,key=lambda row:(row['f1'],row['precision'],row['threshold']))
    return best,rows
