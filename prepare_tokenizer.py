"""Train and verify an exact-size byte-level BPE vocabulary."""
import argparse
import os
from pathlib import Path


SPECIALS = ['<pad>', '<unk>', '<user>', '<assistant>', '<eos>', '<bos>']


def verify(t, vocab):
    size = t.get_vocab_size()
    if size != vocab:
        raise ValueError(f'Corpus insufficient: {size}/{vocab} tokens. Add diverse training text.')
    ids = t.get_vocab().values()
    if set(ids) != set(range(vocab)):
        raise ValueError('Vocabulary IDs are not contiguous')
    for i, s in enumerate(SPECIALS):
        if t.token_to_id(s) != i:
            raise ValueError(f'Special token ID mismatch: {s}')
    for s in ['Привет, мир!', 'Hello, world!', '2 + 2 = 4', '🚂', 'Русский и English\nText']:
        if t.decode(t.encode(s).ids) != s:
            raise ValueError(f'Round-trip test failed: {s!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus', type=Path)
    p.add_argument('--output', default='tokenizer.json', type=Path)
    p.add_argument('--vocab', type=int, default=100000)
    a = p.parse_args()
    files = sorted(a.corpus.rglob('*.txt')) if a.corpus.is_dir() else [a.corpus]
    if not files or any(not f.is_file() for f in files):
        p.error('Provide a UTF-8 text file or directory of .txt files')
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    t = Tokenizer(models.BPE(unk_token='<unk>'))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train([str(f) for f in files], trainers.BpeTrainer(vocab_size=a.vocab, min_frequency=2, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    verify(t, a.vocab)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_name(a.output.name + '.tmp')
    t.save(str(tmp))
    verify(Tokenizer.from_file(str(tmp)), a.vocab)
    os.replace(tmp, a.output)
    print(f'Saved {a.output}: {a.vocab} tokens; bilingual round-trip tests passed', flush=True)


if __name__ == '__main__':
    main()
