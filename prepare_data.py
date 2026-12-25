"""Prepare bilingual Wiki text using local, single-threaded Parquet readers."""
import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path


REPO = 'wikimedia/wikipedia'
SNAPSHOT = '20231101'


def wiki_articles(limit):
    # Avoid datasets.streaming and its background Arrow/Python callbacks.
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    api = HfApi()
    revision = api.dataset_info(REPO).sha
    files = api.list_repo_files(REPO, repo_type='dataset', revision=revision)
    print('Wikipedia revision:', revision, flush=True)
    for lang in ('ru', 'en'):
        shards = sorted(f for f in files if f.startswith(f'{SNAPSHOT}.{lang}/') and f.endswith('.parquet'))
        if not shards:
            raise RuntimeError(f'No Parquet shards for {lang}')
        count = 0
        for shard in shards:
            # Keep only one shard on disk; all native reads finish before cleanup.
            with tempfile.TemporaryDirectory(prefix='pofo-wiki-') as tmp:
                path = hf_hub_download(REPO, shard, repo_type='dataset', revision=revision, cache_dir=tmp)
                pf = pq.ParquetFile(path, pre_buffer=False, memory_map=False)
                try:
                    for batch in pf.iter_batches(batch_size=128, columns=['text'], use_threads=False):
                        for text in batch.column(0).to_pylist():
                            yield lang, text
                            count += 1
                            if count >= limit:
                                break
                        if count >= limit:
                            break
                finally:
                    pf.close()
            if count >= limit:
                break
        if count < limit:
            raise RuntimeError(f'Only {count} articles available for {lang}')
        print(f'{lang}: {count} articles read', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--articles', type=int, default=50000)
    p.add_argument('--local', type=Path)
    a = p.parse_args()
    if a.articles < 1:
        p.error('--articles must be positive')
    corpus = a.out / 'corpus'
    corpus.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = {'train': 0, 'valid': 0}
    per_lang = {}
    def texts():
        if a.local:
            for f in sorted(a.local.rglob('*.txt')):
                yield 'local', f.read_text(encoding='utf-8')
        else:
            yield from wiki_articles(a.articles)
    with (corpus / 'train.txt').open('w', encoding='utf-8') as tr, (a.out / 'valid.txt').open('w', encoding='utf-8') as va:
        stream = texts()
        try:
            for lang, raw in stream:
                s = raw.strip()
                h = hashlib.sha256(s.encode()).digest()
                if len(s) < 100 or h in seen:
                    continue
                seen.add(h)
                split = 'valid' if int.from_bytes(h[:4], 'big') % 100 == 0 else 'train'
                (va if split == 'valid' else tr).write(s + '\n\n')
                counts[split] += 1
                bucket = per_lang.setdefault(lang, {'train': 0, 'valid': 0})
                bucket[split] += 1
        finally:
            stream.close()
    if not all(counts.values()):
        raise RuntimeError(f'Empty train/validation split: {counts}')
    if not a.local and any(not per_lang.get(lang, {}).get(split) for lang in ('ru', 'en') for split in counts):
        raise RuntimeError(f'Missing bilingual split: {per_lang}')
    rng = random.Random(42)
    rows = []
    for lang in ('ru', 'en'):
        for op in ('+', '-', '*'):
            for x in range(31):
                for y in range(31):
                    ans = {'+': x+y, '-': x-y, '*': x*y}[op]
                    q = f'Сколько будет {x} {op} {y}?' if lang == 'ru' else f'What is {x} {op} {y}?'
                    rows.append({'user': q, 'assistant': str(ans), 'group': f'{x}:{op}:{y}'})
    rng.shuffle(rows)
    for split in ('train', 'valid'):
        with (a.out / f'dialogue_{split}.jsonl').open('w', encoding='utf-8') as f:
            for r in rows:
                valid = int(hashlib.sha256(r['group'].encode()).hexdigest()[:8], 16) % 20 == 0
                if valid == (split == 'valid'):
                    f.write(json.dumps({k: v for k, v in r.items() if k != 'group'}, ensure_ascii=False) + '\n')
    print('Articles:', counts, 'By language:', per_lang, 'Arithmetic dialogues:', len(rows), flush=True)


if __name__ == '__main__':
    main()
