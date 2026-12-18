"""Statically compare embedded files without executing notebook code."""
import ast,hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
expected={'scripts/'+name+'.py' for name in ['train','prepare','inputs','explore','analyze','test_prepare','verify']}
expected.update({'configs/train.json','configs/data.json','configs/explore.json','requirements.txt','results/token_audit.json'})
for name in ['Qwen_LifeScience_Experiment.ipynb','Qwen_Exploratory.ipynb']:
    nb=json.loads((base/name).read_text())
    files={}
    for cell in nb['cells']:
        if cell['cell_type']!='code':
            continue
        assert not cell['outputs'] and cell['execution_count'] is None
        for n in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(n,ast.Call) and getattr(n.func,'attr','')=='write_text' and isinstance(n.args[0],ast.Constant):
                path=ast.literal_eval(n.func.value.args[0])
                assert path not in files
                files[path]=ast.literal_eval(n.args[0]).encode()
    assert files.keys()==expected,files.keys()^expected
    for path,b in files.items():
        assert (base/path).read_bytes()==b,path
    print(name,len(files),'embedded files verified')
source=base/'results/explore/source.json'
if source.exists():
    for path,digest in json.loads(source.read_text()).items():
        assert path in expected and hashlib.sha256((base/path).read_bytes()).hexdigest()==digest,path
    print('Exploratory source hashes verified')
