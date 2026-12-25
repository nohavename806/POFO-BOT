import torch
from pathlib import Path
from model import POFOBot

torch.manual_seed(42)
root = Path(__file__).resolve().parent
text = (root/'dataset.txt').read_text(encoding='utf-8')
chars = sorted(set(text))
ids = torch.tensor([chars.index(c) for c in text], dtype=torch.long)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = POFOBot(len(chars)).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
n = min(128, len(ids)-1)
for step in range(500):
    starts = torch.randint(len(ids)-n,(16,))
    x = torch.stack([ids[i:i+n] for i in starts]).to(device)
    y = torch.stack([ids[i+1:i+n+1] for i in starts]).to(device)
    loss = torch.nn.functional.cross_entropy(model(x).flatten(0,1),y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step%50==0: print(step, float(loss.detach()))
torch.save({'weights':model.state_dict(),'chars':chars},root/'pofo.pt')
print('Saved pofo.pt')
