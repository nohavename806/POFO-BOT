import os, torch
from pathlib import Path
from model import POFOBot
root=Path(__file__).resolve().parent
torch.manual_seed(42)
torch.set_num_threads(min(4,os.cpu_count() or 1))
text=(root/'dataset.txt').read_text(encoding='utf-8')
chars=sorted(set(text)); lookup={c:i for i,c in enumerate(chars)}
rows=[]
lines=text.splitlines()
for i in range(0,len(lines),2):
    prefix=lines[i]+'\nPOFO BOT: '
    full=lines[i]+'\n'+lines[i+1]+'\n'
    ids=[lookup[c] for c in full]
    x=ids[:-1]; y=ids[1:]; y[:len(prefix)-1]=[-100]*(len(prefix)-1)
    assert len(x)<=128
    rows.append((x,y))
model=POFOBot(len(chars)); opt=torch.optim.AdamW(model.parameters(),lr=0.001)
for step in range(int(os.getenv('POFO_STEPS','1800'))):
    batch=[rows[i] for i in torch.randint(len(rows),(16,)).tolist()]
    n=max(len(x) for x,y in batch)
    x=torch.tensor([x+[lookup[' ']]*(n-len(x)) for x,y in batch]); y=torch.tensor([y+[-100]*(n-len(y)) for x,y in batch])
    loss=torch.nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
    if step%100==0: print(step,float(loss.detach()),flush=True)
torch.save({'weights':model.state_dict(),'chars':chars},root/'pofo.pt')
