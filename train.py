import os,random,json,torch
from pathlib import Path
from tokenizers import Tokenizer
from model import POFOBot
from prepare import prepare
if not Path('dialogs.json').exists(): prepare()
torch.manual_seed(42); random.seed(42); torch.set_num_threads(min(4,os.cpu_count() or 1))
tok=Tokenizer.from_file('tokenizer.json'); data=json.loads(Path('dialogs.json').read_text()); model=POFOBot(); opt=torch.optim.AdamW(model.parameters(),lr=0.0003)
def encode(row):
    ids=[]; labels=[]
    for q,a in row:
        p=[2]+tok.encode(q).ids+[3]; r=tok.encode(a).ids+[4]; ids+=p+r; labels += [-100]*len(p)+r
    return ids[-257:-1],labels[-256:] if len(ids)>256 else labels[1:]
# Shift labels by one, preserving the response-only mask.
def encode(row):
    ids=[]; labels=[]
    for q,a in row:
        p=[2]+tok.encode(q).ids+[3]; r=tok.encode(a).ids+[4]; ids+=p+r; labels += [-100]*len(p)+r
    ids=ids[-257:]; labels=labels[-257:]; return ids[:-1],labels[1:]
rows=[encode(r) for r in data['train']]; valid=[encode(r) for r in data['valid']]
def loss_for(batch):
    n=max(len(x) for x,y in batch); x=torch.tensor([x+[0]*(n-len(x)) for x,y in batch]); y=torch.tensor([y+[-100]*(n-len(y)) for x,y in batch]); return torch.nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100)
start=0
if Path('checkpoint.pt').exists():
    ck=torch.load('checkpoint.pt',map_location='cpu',weights_only=True); model.load_state_dict(ck['weights']); opt.load_state_dict(ck['optimizer']); start=ck['step']
print('parameters',sum(p.numel() for p in model.parameters()),flush=True)
for step in range(start,start+int(os.getenv('POFO_STEPS','1000'))):
    model.train(); loss=loss_for(random.choices(rows,k=8)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
    if (step+1)%50==0 or step==start: print(step+1,float(loss.detach()),flush=True)
    if (step+1)%250==0: torch.save({'weights':model.state_dict(),'optimizer':opt.state_dict(),'step':step+1},'checkpoint.pt')
model.eval()
with torch.no_grad(): print('validation loss',float(loss_for(valid[:8])),flush=True)
torch.save({'weights':model.state_dict(),'optimizer':opt.state_dict(),'step':step+1},'checkpoint.pt'); torch.save({'weights':model.state_dict()},'pofo.pt')
