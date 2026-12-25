import torch
from pathlib import Path
from model import POFOBot
root = Path(__file__).resolve().parent
if not (root/'pofo.pt').exists():
    raise SystemExit('Run python train.py first')
ck = torch.load(root/'pofo.pt',map_location='cpu',weights_only=True)
chars = ck['chars']; lookup = {c:i for i,c in enumerate(chars)}
model = POFOBot(len(chars)); model.load_state_dict(ck['weights']); model.eval()
print('POFO BOT v0.0.1 | Experimental')
while True:
    prompt = input('You: ')
    if prompt == '/exit': break
    prefix = 'Пользователь: '+prompt+'\nPOFO BOT: '
    x = torch.tensor([[lookup.get(c,lookup[' ']) for c in prefix]])
    out = ''
    with torch.no_grad():
        for _ in range(100):
            p = torch.softmax(model(x[:,-128:])[0,-1]/0.7,dim=-1)
            nxt = torch.multinomial(p,1).view(1,1)
            c = chars[nxt.item()]
            if c=='\n': break
            out += c; x = torch.cat((x,nxt),dim=1)
    print('POFO BOT:',out)
