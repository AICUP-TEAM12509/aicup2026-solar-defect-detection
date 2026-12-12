"""Independent implementation of the published rules; no author source bundled.

Localization is exact to that contract. Text is exact only GIVEN the same hidden
cause categories/references; our training-derived proxies cannot equal the board.
"""
from collections import defaultdict
import math
import numpy as np
import shapely
from shapely.ops import unary_union
from .official_data import LABELS,polygon


def geometry(obj):return obj.polygon if hasattr(obj,'polygon') else polygon(obj['points'])
def field(obj,name):return getattr(obj,{'label':'label','reason':'text'}.get(name,name),None) if hasattr(obj,'polygon') else obj.get(name)
def records(samples):return samples if isinstance(samples,dict) else {s.sample_id:s.instances for s in samples}


def class_image(gt,pred):
    g=[geometry(o) for o in gt];p=[geometry(o) for o in pred]
    ga=np.array([v.area for v in g]);pa=np.array([v.area for v in p])
    intersection=np.zeros((len(g),len(p)))
    if g and p:intersection=shapely.area(shapely.intersection(np.array(g,dtype=object)[:,None],np.array(p,dtype=object)[None,:]))
    union=ga[:,None]+pa[None,:]-intersection
    iou=np.divide(intersection,union,out=np.zeros_like(intersection),where=union>0)
    recall=np.zeros(len(g));precision=np.zeros(len(p));assignment={}
    if p:
        for i in range(len(g)):
            j=int(np.argmax(intersection[i]))
            if ga[i]>0 and intersection[i,j]>0:recall[i]=iou[i,j]*intersection[i,j]/ga[i]
    covered=unary_union(g) if g else None
    if g:
        for j in range(len(p)):
            i=int(np.argmax(intersection[:,j]))
            if pa[j]>0 and intersection[i,j]>0:
                penalty=p[j].intersection(covered).difference(g[i]).area/pa[j]
                precision[j]=iou[i,j]*(1-penalty)
                if i not in assignment or precision[j]>precision[assignment[i]]:assignment[i]=j
        keep=set(assignment.values())
        for j in range(len(p)):
            if j not in keep:precision[j]=0
    used_g=set();used_p=set();matches=[]
    candidates=[(-float(iou[i,j]),i,j) for i in range(len(g)) for j in range(len(p)) if iou[i,j]>=.5 and ga[i]>0 and pa[j]>0]
    for _,i,j in sorted(candidates):
        if i not in used_g and j not in used_p:matches.append((i,j));used_g.add(i);used_p.add(j)
    return dict(recall=recall,precision=precision,matches=matches,iou=iou)


def sentence_score(reason,references,scorer):
    if not isinstance(reason,str) or not reason.strip():return 0.
    value=float(scorer(reason.strip(),references))
    return value if math.isfinite(value) else 0.


def aggregate_text(categories,matched):
    categories=set(categories);means={k:float(np.mean(matched[k])) if matched.get(k) else None for k in sorted(categories,key=str)}
    raw=0.
    if means and all(v is not None and v>0 for v in means.values()):raw=len(means)/sum(1/v for v in means.values())
    return dict(raw=raw,F1_TEXT=float(np.clip((raw-.30)/.40,0,1)),means=means,matched_counts={k:len(matched.get(k,[])) for k in means})


def evaluate(truth,predictions,*,subset=None,cause=None,references=None,scorer=None):
    truth,predictions=records(truth),records(predictions)
    keys=list(truth) if subset is None else list(subset)
    totals={label:dict(gt=0,pred=0,r=0.,s=0.) for label in LABELS}
    categories=[];matched=defaultdict(list);sample_rows=[]
    for key in keys:
        objects=truth.get(key,[]);guesses=predictions.get(key,[])
        row=dict(sample_id=key,classes={})
        for label in LABELS:
            gs=[(i,o) for i,o in enumerate(objects) if field(o,'label')==label]
            ps=[(i,o) for i,o in enumerate(guesses) if field(o,'label')==label]
            values=class_image([o for _,o in gs],[o for _,o in ps]);t=totals[label]
            t['gt']+=len(gs);t['pred']+=len(ps);t['r']+=float(values['recall'].sum());t['s']+=float(values['precision'].sum())
            row['classes'][label]=dict(gt=len(gs),pred=len(ps),sum_recall=float(values['recall'].sum()),sum_precision=float(values['precision'].sum()),matched=len(values['matches']))
            if label!='solar_panel' and cause is not None:
                causes=[cause(key,i,o) for i,o in gs];categories.extend(causes)
                if scorer is None or references is None:raise ValueError('Text evaluation needs references and scorer')
                for i,j in values['matches']:
                    k=causes[i];matched[k].append(sentence_score(field(ps[j][1],'reason'),references[k],scorer))
        sample_rows.append(row)
    per_class={};present=[]
    for label,t in totals.items():
        recall=t['r']/t['gt'] if t['gt'] else 0.;precision=t['s']/t['pred'] if t['pred'] else 0.
        f=2*recall*precision/(recall+precision) if recall+precision else 0.
        per_class[label]=dict(**t,recall=recall,precision=precision,f1=f)
        if t['gt'] or t['pred']:present.append(f)
    location=float(np.mean(present)) if present else 0.
    text=aggregate_text(categories,matched)
    raw=dict(F1_TIoU=location,F1_TEXT=text['F1_TEXT'],**{'TIoU_'+label:per_class[label]['f1'] for label in LABELS})
    return dict(score=.7*location+.3*text['F1_TEXT'],details={k:round(v,6) for k,v in raw.items()},unrounded=raw,
        per_class=per_class,text=text,per_sample=sample_rows,text_reference_status='provided proxy or external categories' if cause else 'not available; text unscored (zero)')


class ChineseBERTScore:
    def __init__(self,location,device='cuda',batch_size=64):
        import bert_score
        from pathlib import Path
        baseline=Path(bert_score.__file__).parent/'rescale_baseline/zh/bert-base-chinese.tsv'
        self.scorer=bert_score.BERTScorer(model_type=str(location),num_layers=8,lang='zh',idf=False,
            rescale_with_baseline=True,baseline_path=str(baseline),device=device,batch_size=batch_size,use_fast_tokenizer=False)
        self.batch_size=batch_size;self.cache={}
    def pairs(self,candidates,references):
        keys=list(zip(candidates,references,strict=True));missing=list(dict.fromkeys(k for k in keys if k not in self.cache))
        if missing:
            _,_,f=self.scorer.score([a for a,b in missing],[b for a,b in missing],batch_size=self.batch_size)
            self.cache.update(zip(missing,f.detach().cpu().tolist()))
        return np.array([self.cache[k] for k in keys])
    def __call__(self,reason,references):
        values=self.pairs([reason]*len(references),references)
        return float(values.max()) if len(values) else 0.
