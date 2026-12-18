"""Exploratory interventions. Never use test performance to choose a prompt."""
from inputs import root,cfg,labels,example
import random,json
from collections import Counter
spec=json.loads((root/'configs/explore.json').read_text())


def balance(rows,base):
    rng=random.Random(cfg['seed'])
    groups=[[i for i,r in enumerate(rows) if r['label']==y] for y in labels]
    n=spec['per_class']
    def draw():
        idx=[]
        for g in groups:
            q,r=divmod(n,len(g))
            idx+=g*q+rng.sample(g,r)
        rng.shuffle(idx)
        return idx
    budget=sum(len(x) for x,y in base)
    def diff(idx):
        return abs(sum(len(base[i][0]) for i in idx)-budget)
    chosen=min((draw() for _ in range(spec['candidate_draws'])),key=diff)
    assert len(chosen)==len(rows)
    return chosen


def probe(model,tok,val,device,dtype,save):
    import torch
    model.eval()
    variants=spec['variants']
    ids={k:[tok.encode(s,add_special_tokens=False) for s in v] for k,v in variants.items()}
    assert all(len(i)==1 for group in ids.values() for i in group)
    records={}
    for prompt in ['original',*spec['prompts']]:
        ds=[example(r,tok,'B',spec['prompts'].get(prompt)) for r in val]
        results=[]
        for i in range(0,len(ds),spec['eval_batch']):
            x=tok.pad({'input_ids':[s for s,y in ds[i:i+spec['eval_batch']]]},return_tensors='pt').to(device)
            with torch.no_grad(),torch.autocast(device,dtype=dtype):
                logits=model(**x,use_cache=False,logits_to_keep=1).logits[:,0].float()
            assert torch.isfinite(logits).all()
            lp=logits.log_softmax(-1)
            keys=['letters'] if prompt=='mapped' else ['lower','title','space']
            batch={k:lp[:,[j[0] for j in ids[k]]].tolist() for k in keys}
            for j,top in enumerate(lp.argmax(-1).tolist()):
                results.append(dict(pmid=val[i+j]['pmid'],top1=tok.decode([top]),scores={k:v[j] for k,v in batch.items()}))
        records[prompt]=results
    save('probe.json',dict(ids=ids,validation=records))
