"""Encode sections once so both arms use the same token inventory."""
import json, hashlib
from pathlib import Path
root = Path(__file__).resolve().parents[1]
cfg = json.loads((root/'configs/train.json').read_text())
labels = ['yes','no','maybe']


def read(split):
    b = (root/f'data/local/{split}.jsonl').read_bytes()
    digest = json.loads((root/'results/qc.json').read_text())[split]['sha256']
    if hashlib.sha256(b).hexdigest()!=digest:
        raise ValueError('Split changed')
    return [json.loads(line) for line in b.splitlines()]


def evidence(row, encode):
    parts = [encode(s+'\n') for s in row['sections']]
    def take(order):
        ids, count = [], 0
        for i in order:
            piece = parts[i][:cfg['evidence_tokens']-len(ids)]
            ids.extend(piece)
            count += len(piece)*row['result_mask'][i]
        return ids,count
    b,c = take(range(len(parts))),take(row['priority'])
    assert len(b[0])==len(c[0]) and b[1]<=c[1]
    return b,c


def audit(encode):
    ids = [encode(y) for y in labels]
    assert all(len(x)==1 for x in ids) and len(set(x[0] for x in ids))==3
    pairs = [evidence(r,encode) for r in read('train')]
    return dict(label_ids=ids,n=len(pairs),changed=sum(b[0]!=c[0] for b,c in pairs),
                more_result_tokens=sum(b[1]<c[1] for b,c in pairs),
                evidence_tokens_each=sum(len(b[0]) for b,c in pairs),
                result_tokens_B=sum(b[1] for b,c in pairs),result_tokens_C=sum(c[1] for b,c in pairs))


def example(row,tok,arm,system=None):
    encode = lambda s: tok.encode(s,add_special_tokens=False)
    marker = '<<<ABSTRACT>>>'
    prompt = tok.apply_chat_template([
        {'role':'system','content':system or 'Use only the abstract. Answer the question with exactly yes, no or maybe.'},
        {'role':'user','content':'Question: '+row['question']+'\nAbstract:\n'+marker}],
        tokenize=False,add_generation_prompt=True)
    left,right = prompt.split(marker)
    context = [] if arm=="Q" else evidence(row,encode)[arm=='C'][0]
    return encode(left)+context+encode(right), labels.index(row['label'])
