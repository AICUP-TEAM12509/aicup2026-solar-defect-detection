"""Official 2B synthetic candidate/hybrid wiring and warm per-instance timing."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import yaml,torch
from aicup_solar.synthetic import generate_samples,FAKE_DESCRIPTIONS
from aicup_solar.vlm import load_official,messages,generate_text
from aicup_solar.consensus import decode_consensus

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('D:/aicup-solar'))
    a=p.parse_args()
    output=a.root/'runs'/f'wp4-consensus-{time.time_ns()}';output.mkdir(parents=True)
    config=yaml.safe_load(Path(__file__).resolve().parents[1].joinpath('configs/text_vlm.yaml').read_text())['vlm']
    config.update(size='2B',weights_root=str(a.root/'weights'))
    model,processor,load=load_official(config);model.eval()
    sample=generate_samples(1,seed=7)[0]
    pool=sample.instances[:2]
    conversations=[messages(sample,i,config) for i in pool]
    generation=dict(max_new_tokens=16,do_sample=False)
    reps=output/'representatives.json'
    reps.write_text(json.dumps([dict(key=k,text=v) for k,v in FAKE_DESCRIPTIONS.items()]))
    selection=dict(count=3,mode='sample',generation=dict(temperature=.7,top_p=.9),
        scorer=dict(kind='placeholder_exact'),include_representative=True,representatives_path=str(reps))
    generate_text(model,processor,conversations,generation,2)
    decode_consensus(model,processor,conversations,[i.label for i in pool],generation,selection,2)
    baseline_times,consensus_times=[],[]
    torch.manual_seed(42)
    for _ in range(3):
        start=time.perf_counter();generate_text(model,processor,conversations,generation,2)
        baseline_times.append((time.perf_counter()-start)/len(pool))
        start=time.perf_counter();texts,details=decode_consensus(model,processor,conversations,[i.label for i in pool],generation,selection,2)
        consensus_times.append((time.perf_counter()-start)/len(pool))
        assert all(texts) and all(len(s['candidates'])==4 for s in details['selections'])
    result=dict(synthetic_only=True,instances=len(pool),load=load,generation=generation,selection=selection,
        baseline_seconds_per_instance=baseline_times,consensus_seconds_per_instance=consensus_times,
        additional_mean_seconds_per_instance=sum(consensus_times)/3-sum(baseline_times)/3,details=details)
    beam_texts,beam_details=decode_consensus(model,processor,conversations,[i.label for i in pool],generation,
        selection|dict(mode='beam',count=2,generation={},include_representative=False),2)
    assert len(beam_texts)==len(pool) and all(len(s['candidates'])==2 for s in beam_details['selections'])
    result['beam_smoke']=beam_details
    (output/'smoke.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(output=str(output),baseline=sum(baseline_times)/3,consensus=sum(consensus_times)/3,
                         extra=result['additional_mean_seconds_per_instance'])))

if __name__=='__main__':main()
