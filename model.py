import torch
from torch import nn


class POFOBot(nn.Module):
    def __init__(self, vocab=100000, dim=768, layers=12, heads=12, context=1024):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(context, dim)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, dim*4, dropout=0.1, batch_first=True, norm_first=True, activation='gelu'), layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            # TransformerEncoder clones its layers; initialize each QKV independently.
            nn.init.normal_(m.in_proj_weight, std=0.02)
            if m.in_proj_bias is not None:
                nn.init.zeros_(m.in_proj_bias)

    def forward(self, x):
        n = x.size(1)
        if n > self.context:
            raise ValueError('Context exceeded')
        h = self.emb(x) + self.pos(torch.arange(n, device=x.device))
        mask = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
        return self.head(self.norm(self.blocks(h, mask=mask, is_causal=True)))


if __name__ == '__main__':
    with torch.device('meta'):
        m = POFOBot()
    count = sum(p.numel() for p in m.parameters())
    assert count == 162642432, count
    assert m.context == 1024 and m.head.weight is m.emb.weight
    print('Parameters:', count, flush=True)
    m = POFOBot(vocab=128, dim=32, layers=2, heads=4, context=16).eval()
    x = torch.randint(0, 128, (2, 8))
    y = m(x)
    assert y.shape == (2, 8, 128)
    y.mean().backward()
    with torch.no_grad():
        changed = x.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 128
        torch.testing.assert_close(m(x)[:, :4], m(changed)[:, :4], atol=1e-5, rtol=1e-5)
    print('Small forward/backward and causal-mask tests passed', flush=True)
