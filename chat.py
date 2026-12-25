import torch
from tokenizers import Tokenizer
from model import POFOBot
class Chat:
 def __init__(self):
  torch.set_num_threads(4); self.t=Tokenizer.from_file('tokenizer.json'); ck=torch.load('model.pt',map_location='cpu',weights_only=True); self.m=POFOBot(**ck['config']); self.m.load_state_dict(ck['model']); self.m.eval()
 @torch.inference_mode()
 def answer(self,prompt):
  ids=[2]+self.t.encode(prompt).ids+[3]; out=[]
  for _ in range(80):
   logits=self.m(torch.tensor([ids[-self.m.context:]]))[0,-1]; logits[:4]=-float('inf'); logits[5]=-float('inf'); k=min(30,len(logits)); v,i=logits.topk(k); token=int(i[torch.multinomial((v/0.8).softmax(0),1)]); 
   if token==4: break
   ids.append(token); out.append(token)
  return self.t.decode(out)
if __name__=='__main__':
 c=Chat()
 while True:
  try: print('POFO BOT:',c.answer(input('Вы: ')))
  except (EOFError,KeyboardInterrupt): break
