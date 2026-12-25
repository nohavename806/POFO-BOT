import torch
from torch import nn
class POFOBot(nn.Module):
    def __init__(self,vocab=4096,dim=384,layers=9,context=256):
        super().__init__(); self.context=context
        self.emb=nn.Embedding(vocab,dim); self.pos=nn.Embedding(context,dim)
        self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,6,dim*4,dropout=0.1,batch_first=True,norm_first=True,activation='gelu'),layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(dim); self.head=nn.Linear(dim,vocab,bias=False); self.head.weight=self.emb.weight
    def forward(self,x):
        n=x.size(1); h=self.emb(x)+self.pos(torch.arange(n,device=x.device)); mask=torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
        return self.head(self.norm(self.blocks(h,mask=mask,is_causal=True)))
