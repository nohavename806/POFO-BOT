"""CPU-friendly training and resumable checkpoints for POFO BOT v0.0.4."""
import argparse
from array import array
import hashlib
import json
import math
import os
import random
from pathlib import Path

import torch
from model import POFOBot
from tokenizers import Tokenizer


FULL_CONFIG = dict(vocab=100000, dim=768, layers=12, heads=12, context=1024)
FULL_PARAMS = 162642432


class TextRows:
    """Store only 64-bit byte offsets, never the entire text corpus in RAM."""
    def __init__(self, path):
        self.file = Path(path).open('rb')
        self.offsets = array('Q')
        while True:
            pos = self.file.tell()
            line = self.file.readline()
            if not line:
                break
            if len(line.decode('utf-8').strip()) > 30:
                self.offsets.append(pos)
        if not self.offsets:
            self.file.close()
            raise ValueError(f'No usable rows in {path}')
        print(f'{path}: {len(self.offsets)} indexed lines', flush=True)

    def sample(self, rng):
        self.file.seek(self.offsets[rng.randrange(len(self.offsets))])
        return self.file.readline().decode('utf-8').strip()

    def close(self):
        self.file.close()


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['pretrain', 'dialogue'], required=True)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--length', type=int, default=64)
    p.add_argument('--out', default='checkpoint.pt')
    p.add_argument('--tiny', action='store_true')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--resume')
    g.add_argument('--init')
    a = p.parse_args()
    tokenizer_path = Path('tokenizer.json')
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    t = Tokenizer.from_file(str(tokenizer_path))
    cfg = dict(vocab=t.get_vocab_size(), dim=32, layers=2, heads=4, context=128) if a.tiny else FULL_CONFIG.copy()
    if t.get_vocab_size() != cfg['vocab']:
        raise ValueError('Tokenizer vocabulary does not match model')
    if [t.token_to_id(s) for s in ('<pad>', '<unk>', '<user>', '<assistant>', '<eos>', '<bos>')] != list(range(6)):
        raise ValueError('Invalid special token IDs')
    if not 2 <= a.length <= cfg['context'] or a.steps < 1:
        p.error('Positive steps and sequence length 2..context required')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    rng = random.Random(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = POFOBot(**cfg).to(device)
    params = sum(p.numel() for p in m.parameters())
    if not a.tiny and params != FULL_PARAMS:
        raise RuntimeError(f'Architecture mismatch: {params}')
    print(f'Parameters: {params}; config: {cfg}; device: {device}; train sequence length: {a.length}', flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4 if a.phase == 'pretrain' else 2e-5, foreach=False)
    start = 0
    if a.resume or a.init:
        ck = torch.load(a.resume or a.init, map_location='cpu', weights_only=True, mmap=True)
        if ck['config'] != cfg or ck.get('tokenizer_sha256', tokenizer_hash) != tokenizer_hash:
            raise ValueError('Incompatible checkpoint or tokenizer')
        m.load_state_dict(ck['model'], strict=True)
        if a.resume:
            if ck['phase'] != a.phase or ck.get('length', a.length) != a.length:
                raise ValueError('Resume phase or sequence length differs')
            opt.load_state_dict(ck['optimizer'])
            start = ck['step']
            rng.setstate(ck['rng'])
            torch.set_rng_state(ck['torch_rng'])
            if device == 'cuda' and ck.get('cuda_rng') is not None:
                torch.cuda.set_rng_state_all(ck['cuda_rng'])
        del ck
    elif a.phase == 'dialogue':
        p.error('Dialogue phase requires --init or --resume')

    def examples(split):
        if a.phase == 'pretrain':
            return TextRows('data/corpus/train.txt' if split == 'train' else 'data/valid.txt')
        rows = []
        with Path(f'data/dialogue_{split}.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                q = [2] + t.encode(r['user']).ids[:max(0, a.length//2-2)] + [3]
                ans = (t.encode(r['assistant']).ids + [4])[:a.length+1-len(q)]
                seq = q + ans
                rows.append((seq, [-100]*len(q) + ans))
        if not rows:
            raise ValueError(f'Empty dialogue {split}')
        return rows

    def loss(rows, source_rng):
        if a.phase == 'pretrain':
            seq = t.encode(rows.sample(source_rng)).ids + [4]
            off = source_rng.randrange(max(1, len(seq)-a.length))
            seq = seq[off:off+a.length+1]
            labels = seq
        else:
            seq, labels = source_rng.choice(rows)
        x = torch.tensor([seq[:-1]], device=device)
        y = torch.tensor([labels[1:]], device=device)
        return torch.nn.functional.cross_entropy(m(x).flatten(0,1), y.flatten(), ignore_index=-100)

    def save(step):
        atomic_save(dict(config=cfg, model=m.state_dict(), optimizer=opt.state_dict(),
                         phase=a.phase, step=step, length=a.length,
                         tokenizer_sha256=tokenizer_hash, rng=rng.getstate(),
                         torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None), a.out)
        print(f'Checkpoint saved: step {step}', flush=True)

    tr, va = examples('train'), examples('valid')
    try:
        for step in range(start+1, start+a.steps+1):
            m.train()
            opt.zero_grad(set_to_none=True)
            l = loss(tr, rng)
            if not torch.isfinite(l):
                raise RuntimeError(f'Non-finite training loss at {step}')
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True, foreach=False)
            opt.step()
            print(f'step {step}/{start+a.steps} loss={float(l.detach()):.6f}', flush=True)
            if step % 25 == 0 or step == start+a.steps:
                m.eval()
                vrng = random.Random(43)
                with torch.no_grad():
                    val = sum(float(loss(va, vrng)) for _ in range(4))/4
                if not math.isfinite(val):
                    raise RuntimeError('Non-finite validation loss')
                print(f'validation step {step}: {val:.6f}', flush=True)
                save(step)
        atomic_save(dict(config=cfg, model=m.state_dict(), tokenizer_sha256=tokenizer_hash), 'model.pt')
        print(f'Training complete: {start+a.steps} total steps; model.pt exported', flush=True)
    finally:
        for rows in (tr, va):
            if isinstance(rows, TextRows):
                rows.close()


if __name__ == '__main__':
    main()
