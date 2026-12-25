import torch
from tokenizers import Tokenizer
from model import POFOBot
tok=Tokenizer.from_file('tokenizer.json'); model=POFOBot(); model.load_state_dict(torch.load('pofo.pt',map_location='cpu',weights_only=True)['weights']); model.eval(); history=[]
while True:
    q=input('You: ')
    if q=='/exit': break
    if q=='/reset': history=[]; continue
    prefix=(history+[2]+tok.encode(q).ids+[3])[-192:]; out=[]
    with torch.no_grad():
        for _ in range(64):
            logits=model(torch.tensor([(prefix+out)[-256:]]))[0,-1]; logits[:4]=-float('inf'); logits[tok.get_vocab_size():]=-float('inf'); t=int(logits.argmax());
            if t==4: break
            out.append(t)
    print('POFO BOT:',tok.decode(out)); history=(prefix+out+[4])[-192:]
