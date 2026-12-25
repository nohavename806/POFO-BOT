import argparse, json, random, os
from pathlib import Path
import torch
from model import POFOBot

def main():
 p=argparse.ArgumentParser(); p.add_argument('--phase',choices=['pretrain','dialogue'],required=True); p.add_argument('--steps',type=int,default=100); p.add_argument('--length',type=int,default=64); p.add_argument('--resume'); p.add_argument('--init'); p.add_argument('--out',default='checkpoint.pt'); p.add_argument('--tiny',action='store_true'); a=p.parse_args()
 from tokenizers import Tokenizer
 t=Tokenizer.from_file('tokenizer.json'); cfg=dict(vocab=t.get_vocab_size(),dim=32,layers=2,heads=4,context=128) if a.tiny else dict(vocab=100000,dim=768,layers=12,heads=12,context=1024)
 torch.set_num_threads(min(4,os.cpu_count() or 1)); torch.manual_seed(42); rng=random.Random(42)
 device='cuda' if torch.cuda.is_available() else 'cpu'; m=POFOBot(**cfg).to(device); opt=torch.optim.AdamW(m.parameters(),lr=1e-4 if a.phase=='pretrain' else 2e-5,foreach=False); start=0
 if a.resume or a.init:
  ck=torch.load(a.resume or a.init,map_location='cpu',weights_only=True); assert ck['config']==cfg; m.load_state_dict(ck['model']);
  if a.resume:
   assert ck['phase']==a.phase; opt.load_state_dict(ck['optimizer']); start=ck['step']; rng.setstate(ck['rng']); torch.set_rng_state(ck['torch_rng'])
 def examples(split):
  if a.phase=='dialogue':
   rows=[]
   for line in Path(f'data/dialogue_{split}.jsonl').open():
    r=json.loads(line); q=[2]+t.encode(r['user']).ids+[3]; ans=t.encode(r['assistant']).ids+[4]; q=q[-max(1,a.length//2):]; seq=q+ans[:a.length+1-len(q)]; labels=[-100]*len(q)+seq[len(q):]; rows.append((seq,labels))
   return rows
  path=Path('data/corpus/train.txt' if split=='train' else 'data/valid.txt'); return [line for line in path.read_text().splitlines() if len(line)>30]
 tr,va=examples('train'),examples('valid'); assert tr and va
 def batch(rows):
  item=rng.choice(rows)
  if a.phase=='pretrain':
   seq=t.encode(item).ids+[4]; off=rng.randrange(max(1,len(seq)-a.length)); seq=seq[off:off+a.length+1]; labels=seq.copy()
  else: seq,labels=item
  return torch.tensor([seq[:-1]],device=device),torch.tensor([labels[1:]],device=device)
 def loss(rows):
  x,y=batch(rows); return torch.nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=-100)
 def save(step):
  tmp=a.out+'.tmp'; torch.save(dict(config=cfg,model=m.state_dict(),optimizer=opt.state_dict(),phase=a.phase,step=step,rng=rng.getstate(),torch_rng=torch.get_rng_state()),tmp); os.replace(tmp,a.out)
 for step in range(start+1,start+a.steps+1):
  m.train(); opt.zero_grad(set_to_none=True); l=loss(tr); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1); opt.step(); print(step,float(l.detach()),flush=True)
  if step%25==0 or step==start+a.steps:
   m.eval()
   with torch.no_grad(): print('validation',sum(float(loss(va)) for _ in range(4))/4,flush=True)
   save(step)
 torch.save(dict(config=cfg,model=m.state_dict()),'model.pt')
if __name__=='__main__': main()
