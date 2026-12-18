"""Recompute published metrics and class counts from archived predictions."""
from analyze import root, read, score, interval
from collections import Counter
import json

path = root/'results/full'
metrics = json.loads((path/'metrics.json').read_text())
rows = read('test')
y = [r['label'] for r in rows]
p = {}
for a in 'ABC':
    d = json.loads((path/(a+'.json')).read_text())['predictions']
    assert set(d)=={r['pmid'] for r in rows}
    p[a] = [d[r['pmid']] for r in rows]
    assert score(y,p[a])==metrics[a]['overall']
    print(a,Counter(zip(y,p[a])))
assert interval(y,p['B'],p['C'])==metrics['paired_95_CI']
print('B/C correctness',Counter((b==g,c==g) for g,b,c in zip(y,p['B'],p['C'])))
