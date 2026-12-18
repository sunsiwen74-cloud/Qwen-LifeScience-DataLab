"""Post hoc diagnostics. Standard library only. Supply an extracted run via --run."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from analyze import labels,root,read,score,interval


def classify(y,p):
    assert len(y)==len(p) and set(p)<=set(labels)
    c=Counter(zip(y,p))
    matrix=[[c[a,b] for b in labels] for a in labels]
    prf={}
    for a in labels:
        tp=c[a,a]
        prf[a]=dict(precision=tp/max(1,p.count(a)),recall=tp/max(1,y.count(a)),
                    f1=2*tp/max(1,p.count(a)+y.count(a)),support=y.count(a))
    acc,macro=score(y,p)
    assert abs(macro-sum(d['f1'] for d in prf.values())/3)<1e-10
    return dict(accuracy=acc,macro_f1=macro,confusion=matrix,classes=prf)


def run(path,out):
    test,val=read('test'),read('val')
    y=[r['label'] for r in test]
    pred={'always_yes':['yes']*len(y)}
    for folder,arms,prefix in [(root/'results/full',list('ABC'),'original_'),
                               (path,list('ABCD')+[a+'_Q' for a in 'ABCD'],'')]:
        for a in arms:
            d=json.loads((folder/(a+'.json')).read_text())['predictions']
            assert set(d)=={r['pmid'] for r in test}
            pred[prefix+a]=[d[r['pmid']] for r in test]
    stats={k:classify(y,v) for k,v in pred.items()}
    pairs={}
    for a,b in [('D','B')]+[(a,a+'_Q') for a in 'ABCD']:
        delta=[i-j for i,j in zip(score(y,pred[a]),score(y,pred[b]))]
        pairs[a+' minus '+b]=dict(delta=delta,ci95=interval(y,pred[b],pred[a]),
             changed=sum(i!=j for i,j in zip(pred[a],pred[b])))
    same={a:sum(i==j for i,j in zip(pred[a],pred['original_'+a])) for a in 'ABC'}
    probes={}
    raw=json.loads((path/'probe.json').read_text())
    for key,rows in raw['validation'].items():
        assert [r['pmid'] for r in rows]==[r['pmid'] for r in val]
        for mode in rows[0]['scores']:
            lp=[r['scores'][mode] for r in rows]
            p=[labels[v.index(max(v))] for v in lp]
            probes[key+'/'+mode]=dict(**classify([r['label'] for r in val],p),
                 counts=[p.count(a) for a in labels],top1=Counter(r['top1'] for r in rows),
                 mean_mass=sum(math.exp(t) for v in lp for t in v)/len(p),
                 ties=sum(v.count(max(v))>1 for v in lp))
    info=dict(labels=labels,order=['accuracy','macro_f1'],test=stats,
              paired=pairs,agreement_with_original=same,validation=probes)
    out.mkdir(exist_ok=True,parents=True)
    (out/'diagnostics.json').write_text(json.dumps(info,indent=2)+'\n')
    lines=['# Post hoc classification diagnostics','','Rows are reference classes and columns are predictions. Order is yes / no / maybe. PRF cells show precision / recall / F1. Undefined ratios use zero. Q means the same prompt with the abstract body removed. Original rows are archived runs. Other letters refer to the exploratory run.','','|Test model|Accuracy|Macro-F1|Yes PRF|No PRF|Maybe PRF|Matrix rows|','|---|---:|---:|---|---|---|---|']
    def row(a,d):
        prf=[' / '.join(f"{r[k]:.4f}" for k in ('precision','recall','f1')) for r in d['classes'].values()]
        return '|'.join(['',a,f"{d['accuracy']:.3f}",f"{d['macro_f1']:.4f}",*prf,str(d['confusion']),''])
    lines.extend(row(a,d) for a,d in stats.items())
    lines+=['','## Paired contrasts','','Percentile bootstrap, 2,000 paired test resamples. Intervals omit training variation and multiplicity adjustment.','','|Contrast|Changed decisions|Accuracy difference [95% CI]|Macro-F1 difference [95% CI]|','|---|---:|---|---|']
    for a,d in pairs.items():
        lines.append('|'+a+'|'+str(d['changed'])+'|'+'|'.join(f'{v:+.4f} [{lo:+.4f}, {hi:+.4f}]' for v,(lo,hi) in zip(d['delta'],d['ci95']))+'|')
    lines+=['','## Validation only · base checkpoint','','Mass is the mean full-vocabulary probability assigned to the three candidates combined. Top token is unrestricted at the first answer position.','','|Instruction / candidates|Counts Y/N/M|Accuracy|Macro-F1|Mass|Most common top token (count)|','|---|---|---:|---:|---:|---|']
    for k,d in probes.items():
        lines.append(f"|{k}|{d['counts']}|{d['accuracy']:.3f}|{d['macro_f1']:.4f}|{d['mean_mass']:.5f}|{d['top1'].most_common(1)}|")
    lines+=['','|Validation model|Accuracy|Macro-F1|Yes PRF|No PRF|Maybe PRF|Matrix rows|','|---|---:|---:|---|---|---|---|']
    lines.extend(row(a,d) for a,d in probes.items())
    (out/'diagnostics.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=root/'results/explore')
    parser.add_argument('--out',type=Path,default=root/'results')
    args=parser.parse_args()
    run(args.run,args.out)
