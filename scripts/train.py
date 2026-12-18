"""Run in a fresh process for each mode. Never evaluate test during smoke."""
import argparse, json, math, random, time, platform
from importlib.metadata import version
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, get_peft_model
from inputs import cfg, labels, read, example, audit, root

parser = argparse.ArgumentParser()
parser.add_argument('mode',choices=['smoke','full','explore'])
mode=parser.parse_args().mode
smoke=mode=='smoke'
extra=mode=='explore'
if extra:
    from explore import balance,probe,spec

out = root/'runs'/mode
out.mkdir(parents=True,exist_ok=True)
def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2))

if not torch.cuda.is_available():
    raise RuntimeError('Select a free CUDA GPU runtime in Colab')
if not smoke and not (root/'runs/smoke/PASS').exists():
    raise RuntimeError('Run smoke first')
(out/'PASS').unlink(missing_ok=True)
set_seed(cfg['seed'])
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
save('runtime.json',dict(config=cfg,mode=out.name,gpu=torch.cuda.get_device_name(),
     cuda=torch.version.cuda,python=platform.python_version(),precision=str(dtype),
     versions={p:version(p) for p in ['torch','transformers','peft','accelerate','tokenizers','numpy','huggingface-hub']}))
kw = dict(revision=cfg['revision'])
tok = AutoTokenizer.from_pretrained(cfg['model'],**kw)
tok.padding_side = 'left'
report = audit(lambda s:tok.encode(s,add_special_tokens=False))
if report!=json.loads((root/'results/token_audit.json').read_text()):
    raise ValueError('Tokenizer audit differs')
save('token_audit.json',report)
choices = torch.tensor(report['label_ids'],device='cuda').flatten()
train = read('train')
val = read('val')
if smoke:
    train,val = train[:4],val[:4]
evaluation = val if smoke else read('test')
def encode(rows,arm='B'):
    return [example(r,tok,arm) for r in rows]
valid = encode(val)
held = valid if smoke else encode(evaluation)
sets = {a:encode(train,a) for a in 'BC'}
assert [(len(x),y) for x,y in sets['B']]==[(len(x),y) for x,y in sets['C']]
if extra:
    idx=balance(train,sets['B'])
    sets['D']=[sets['B'][i] for i in idx]
    save('sampling.json',dict(pmids=[train[i]['pmid'] for i in idx],
         tokens={k:sum(len(x) for x,y in ds) for k,ds in sets.items()}))
    question_only=encode(evaluation,'Q')
bs = cfg['batch']
eval_bs = spec['eval_batch'] if extra else bs
acc = 2 if smoke else cfg['accumulate']
epochs = 1 if smoke else cfg['epochs']
assert len(train)%(bs*acc)==0
save('actual.json',dict(n_train=len(train),n_val=len(val),n_eval=len(held),accumulate=acc,
     epochs=epochs,prompt_tokens_per_epoch=sum(len(x) for x,_ in sets['B'])))

def forward(batch):
    ids,y = zip(*batch)
    inputs = tok.pad({'input_ids':list(ids)},return_tensors='pt').to('cuda')
    target = choices[list(y)]
    with torch.autocast('cuda',dtype=dtype):
        logits = model(**inputs,use_cache=False,logits_to_keep=1).logits[:,0].float()
    return cross_entropy(logits,target),logits.index_select(1,choices)


@torch.no_grad()
def evaluate(dataset):
    model.eval()
    total,preds = 0.,[]
    for i in range(0,len(dataset),eval_bs):
        batch = dataset[i:i+eval_bs]
        loss,z = forward(batch)
        if not torch.isfinite(loss) or not torch.isfinite(z).all():
            raise ArithmeticError('Nonfinite evaluation')
        total += loss.item()*len(batch)
        preds.extend(labels[j] for j in z.argmax(1).tolist())
    return total/len(dataset),preds


def fit(arm):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lr'],weight_decay=0.)
    scaler = torch.amp.GradScaler('cuda',enabled=dtype==torch.float16,init_scale=256)
    history = [dict(step=0,val=evaluate(valid)[0])]
    step = 0
    for epoch in range(epochs):
        data = sets[arm][:]
        random.Random(cfg['seed']+epoch).shuffle(data)
        for start in range(0,len(data),bs*acc):
            model.train()
            opt.zero_grad(set_to_none=True)
            avg = 0.
            for j in range(start,start+bs*acc,bs):
                loss,_ = forward(data[j:j+bs])
                scaler.scale(loss/acc).backward()
                avg += loss.item()/acc
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if not math.isfinite(avg) or norm.item()==0:
                raise ArithmeticError('Invalid update')
            scaler.step(opt)
            scaler.update()
            step += 1
            row = dict(step=step,train=avg)
            if step%15==0 or start+bs*acc==len(data):
                row['val'] = evaluate(valid)[0]
            history.append(row)
            save(arm+'_loss.json',history)
    if not any('lora_B' in n and p.detach().abs().max().item()>0 for n,p in model.named_parameters()):
        raise RuntimeError('No adapter update')


for arm in ('ADBC' if extra else 'ABC'):
    set_seed(cfg['seed'])
    model = AutoModelForCausalLM.from_pretrained(cfg['model'],**kw,torch_dtype=torch.float32,
                                               attn_implementation='sdpa').cuda()
    torch.cuda.reset_peak_memory_stats()
    if arm!='A':
        model = get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=cfg['rank'],
             lora_alpha=cfg['alpha'],lora_dropout=cfg['dropout'],target_modules=cfg['modules']))
    torch.cuda.synchronize()
    t = time.perf_counter()
    if arm!='A':
        fit(arm)
    torch.cuda.synchronize()
    u = time.perf_counter()
    if extra and arm=='A':
        probe(model,tok,val,'cuda',dtype,save)
    if extra and arm!='A':
        model.save_pretrained(root/'adapters'/arm)
    loss,pred = evaluate(held)
    save(arm+'.json',dict(seconds_fit_with_validation=u-t,seconds_eval=time.perf_counter()-u,
         peak_MiB=torch.cuda.max_memory_allocated()/2**20,eval_loss=loss,
         trainable=sum(p.numel() for p in model.parameters() if p.requires_grad) if arm!='A' else 0,
         predictions={r['pmid']:p for r,p in zip(evaluation,pred)}))
    if extra:
        qloss,qpred=evaluate(question_only)
        save(arm+'_Q.json',dict(eval_loss=qloss,predictions={r['pmid']:p for r,p in zip(evaluation,qpred)}))
    print(arm,'completed',len(pred),'predictions',flush=True)
    del model
    torch.cuda.empty_cache()
(out/'PASS').write_text('ok')
