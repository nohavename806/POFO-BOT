"""Train a byte-level BPE tokenizer from UTF-8 training text files."""
import argparse
from pathlib import Path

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
    specials = ['<pad>', '<unk>', '<user>', '<assistant>', '<eos>', '<bos>']
    t = Tokenizer(models.BPE(unk_token='<unk>'))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train([str(f) for f in files], trainers.BpeTrainer(vocab_size=a.vocab, min_frequency=2, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    size = t.get_vocab_size()
    if size != a.vocab:
        raise SystemExit(f'Corpus insufficient: {size}/{a.vocab} tokens. Add diverse training text.')
    for i, s in enumerate(specials):
        assert t.token_to_id(s) == i
    for s in ['Привет, мир!','Hello, world!','2 + 2 = 4','🚂']:
        assert t.decode(t.encode(s).ids) == s
    a.output.parent.mkdir(parents=True, exist_ok=True)
    t.save(str(a.output))
    print(f'Saved {a.output}: {size} tokens')

if __name__ == '__main__':
    main()
