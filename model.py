import torch
from torch import nn

class POFOBot(nn.Module):
    def __init__(self, vocab, context=128, width=96):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 192, dropout=0.1, batch_first=True, norm_first=True), 2)
        self.head = nn.Linear(width, vocab)

    def forward(self, x):
        n = x.size(1)
        mask = torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1)
        return self.head(self.blocks(self.token(x)+self.position(torch.arange(n,device=x.device)), mask=mask))
