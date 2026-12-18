"""Rebuild PQA-L from hash-checked files. No model dependencies."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, re, subprocess, unicodedata

ROOT = Path(__file__).resolve().parents[1]
cfg = json.loads((ROOT/'configs/data.json').read_text())
local = ROOT/'data/local'
classes = ('yes', 'no', 'maybe')


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return d


def read(name):
    p = ROOT/'data/raw'/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        subprocess.run(['curl','-fsSL','--max-time','60','--max-filesize','5000000',
                        cfg['source']+name,'-o',str(p)+'.part'], check=True)
        p.with_name(name+'.part').replace(p)
    b = p.read_bytes()
    if hashlib.sha256(b).hexdigest() != cfg['sha256'][name]:
        raise ValueError('Source changed: '+name)
    return json.loads(b, object_pairs_hook=unique)


def clean(s):
    return ' '.join(unicodedata.normalize('NFC', s).split()) if isinstance(s,str) else ''


def words(s):
    return re.findall(r'\w+', s.casefold())


def features(s, n):
    w = words(s)
    return set(zip(*(w[i:] for i in range(n)))) or {tuple(w)}


def duplicates(rows):
    for key,n in [('question',1),('context',5)]:
        index = defaultdict(list)
        seen = {}
        for pid,row in rows.items():
            s = row[key]
            f = features(s,n)
            counts = Counter(j for g in f for j in index[g])
            for j,intersection in counts.items():
                score = intersection/(len(f)+len(seen[j])-intersection)
                if score >= cfg['near_jaccard']:
                    yield (j,pid,key,'exact' if rows[j][key].casefold()==s.casefold() else 'near',round(score,4))
            seen[pid] = f
            for g in f:
                index[g].append(pid)


def normalize(pid,x):
    q,a,y = map(clean,(x['QUESTION'],x['LONG_ANSWER'],x['final_decision']))
    c,h = [list(map(clean,x[k])) for k in ('CONTEXTS','LABELS')]
    if not (pid.isdigit() and words(q) and words(a) and y in classes and c and
            len(c)==len(h) and all(c+h)):
        raise ValueError('Incomplete QA or evidence: '+pid)
    evidence = ' '.join(c)
    if a.casefold() in evidence.casefold():
        raise ValueError('Conclusion copied in evidence: '+pid)
    mask = [v.upper() in cfg['results_headers'] for v in h]
    order = sorted(range(len(c)),key=lambda i: not mask[i])
    # Screening only. Shared MeSH terms cannot establish entailment.
    terms = [clean(t).casefold() for t in x['MESHES'] if clean(t)]
    common = [t for t in terms if t not in ('humans','animals','male','female','adult')
              and t in evidence.casefold() and t in a.casefold()]
    flags = []
    percentages = lambda t: set(re.findall(r'\b\d+(?:\.\d+)?(?=\s*%)', t))
    if percentages(a) - percentages(evidence):
        flags.append('unmatched_conclusion_percentage')
    if not common:
        flags.append('no_shared_mesh')
    if x['reasoning_required_pred'] != y:
        flags.append('decision_disagreement')
    if not any(mask):
        flags.append('no_result_header')
    return dict(pmid=pid,question=q,context=evidence,label=y,sections=c,headers=h,
                result_mask=mask,priority=order,mesh=x['MESHES'],year=x.get('YEAR'),
                grade='R' if any(mask) else 'U',review=flags)


def split(rows,test):
    # Largest remainder allocation within the development pool.
    pool = [i for i in rows if i not in test]
    quotas = {y:cfg['validation']*sum(rows[i]['label']==y for i in pool)/len(pool) for y in classes}
    sizes = {y:int(v) for y,v in quotas.items()}
    for y in sorted(classes,key=lambda y:sizes[y]-quotas[y])[:cfg['validation']-sum(sizes.values())]:
        sizes[y]+=1
    val = set()
    for y in classes:
        ids = [i for i in pool if rows[i]['label']==y]
        val.update(sorted(ids,key=lambda i:hashlib.sha256(f"{cfg['seed']}:{i}".encode()).digest())[:sizes[y]])
    return {i:'test' if i in test else 'val' if i in val else 'train' for i in rows}


def coverage(row, order, budget=128):
    retained = 0
    for i in order:
        used = min(budget,len(row['sections'][i].split()))
        retained += used * row['result_mask'][i]
        budget -= used
    return retained


def main():
    raw,test = map(read,('ori_pqal.json','test_ground_truth.json'))
    if len(raw)!=1000 or len(test)!=500 or any(raw[i]['final_decision']!=y for i,y in test.items()):
        raise ValueError('Unexpected release or test labels')
    rows = {i:normalize(i,x) for i,x in raw.items()}
    pairs = list(duplicates(rows))
    # Keep test intact. Quarantine development members of duplicate pairs.
    removed = {i for p in pairs for i in p[:2] if i not in test}
    rows = {i:r for i,r in rows.items() if i not in removed}
    assignment = split(rows,test)
    if any(assignment[a]!=assignment[b] for a,b,*_ in duplicates(rows)):
        raise ValueError('Cross-split leakage')
    local.mkdir(exist_ok=True)
    stats = dict(input=len(raw),missing={k:sum(not r.get(k) for r in raw.values()) for k in next(iter(raw.values()))},
                 duplicate_pairs=len(pairs),quarantined=len(removed),cross_split_pairs=0)
    (local/'pairs.json').write_text(json.dumps(pairs))
    for group in ('train','val','test'):
        records = [rows[i] for i in sorted(rows) if assignment[i]==group]
        b = ''.join(json.dumps(r,sort_keys=True)+'\n' for r in records).encode()
        (local/(group+'.jsonl')).write_bytes(b)
        stats[group] = dict(n=len(records),sha256=hashlib.sha256(b).hexdigest(),
            labels=Counter(r['label'] for r in records),grade=Counter(r['grade'] for r in records),
            reordered=sum(r['priority']!=sorted(r['priority']) for r in records),
            flags=Counter(f for r in records for f in r['review']))
        if group=='train':
            baseline = [coverage(r,range(len(r['sections']))) for r in records]
            priority = [coverage(r,r['priority']) for r in records]
            stats['preview_128_words'] = dict(original=sum(baseline),priority=sum(priority),
                more=sum(a<b for a,b in zip(baseline,priority)),less=sum(a>b for a,b in zip(baseline,priority)))
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/qc.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats))


if __name__=='__main__':
    main()
