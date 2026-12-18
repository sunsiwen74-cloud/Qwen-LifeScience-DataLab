import csv, json, random, re
from inputs import root, labels, read, cfg
from collections import Counter


def score(y,p):
    counts = Counter(zip(y,p))
    f = [2*counts[k,k]/max(1,y.count(k)+p.count(k)) for k in labels]
    return [sum(counts[k,k] for k in labels)/len(y),sum(f)/3]


def interval(y,b,c):
    rng = random.Random(cfg['seed'])
    diffs = []
    for _ in range(cfg['bootstrap']):
        idx = rng.choices(range(len(y)),k=len(y))
        a,u,v = [[s[i] for i in idx] for s in (y,b,c)]
        diffs.append([j-i for i,j in zip(score(a,u),score(a,v))])
    return [[sorted(col)[int(q*(len(col)-1))] for q in (.025,.975)] for col in zip(*diffs)]


def category(question):
    for k,pattern in [('diagnosis',r'diagnos|screening|sensitivity|specificity'),
                      ('prognosis',r'predict|prognos|survival|risk'),
                      ('intervention',r'treat|therap|efficac|effective|prevent|intervention')]:
        if re.search(pattern,question,re.I):
            return k
    return 'other'


def main():
    import matplotlib.pyplot as plt
    path = root/'runs/full'
    assert (path/'PASS').exists()
    rows = read('test')
    y = [r['label'] for r in rows]
    predictions = {}
    groups = [category(r['question']) for r in rows]
    result = dict(order=['accuracy','macro_f1'])
    fig,axes = plt.subplots(1,2,figsize=(9,3.6))
    for arm in 'ABC':
        pred = json.loads((path/(arm+'.json')).read_text())['predictions']
        assert set(pred)=={r['pmid'] for r in rows} and set(pred.values())<=set(labels)
        p = predictions[arm] = [pred[r['pmid']] for r in rows]
        result[arm] = dict(overall=score(y,p),types={})
        for g in sorted(set(groups)):
            sub = [a==b for a,b,k in zip(y,p,groups) if k==g]
            result[arm]['types'][g]=dict(n=len(sub),accuracy=sum(sub)/len(sub))
        axes[0].bar(arm,result[arm]['overall'][1])
        if arm!='A':
            history = json.loads((path/(arm+'_loss.json')).read_text())
            for field,style in [('train','-'),('val','o--')]:
                points = [(r['step'],r[field]) for r in history if field in r]
                axes[1].plot(*zip(*points),style,label=arm+' '+field)
    axes[0].set(ylim=(0,1),ylabel='Test macro-F1')
    axes[1].set(xlabel='Optimizer step',ylabel='Answer cross-entropy')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path/'comparison.png',dpi=150)
    result['C_minus_B'] = [c-b for b,c in zip(result['B']['overall'],result['C']['overall'])]
    result['paired_95_CI'] = interval(y,predictions['B'],predictions['C'])
    (path/'metrics.json').write_text(json.dumps(result,indent=2))
    with (path/'review.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['pmid','type','gold','A','B','C','error_reason','evidence_section'])
        for i,r in enumerate(rows):
            answers = [predictions[a][i] for a in 'ABC']
            if any(a!=y[i] for a in answers):
                writer.writerow([r['pmid'],groups[i],y[i],*answers,'',''])
    print({a:result[a]['overall'] for a in 'ABC'},result['paired_95_CI'])


if __name__=='__main__':
    main()
