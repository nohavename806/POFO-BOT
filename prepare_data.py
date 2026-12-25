"""Stream bilingual Wikipedia text and prepare separate dialogue datasets."""
import argparse, json, hashlib, random
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('data'))
    p.add_argument('--articles',type=int,default=50000,help='Maximum articles per language')
    p.add_argument('--local',type=Path,help='Use local UTF-8 text files instead of downloading Wikipedia')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    corpus=a.out/'corpus'; corpus.mkdir(exist_ok=True)
    seen=set(); counts={'train':0,'valid':0}
    def texts():
        if a.local:
            for f in sorted(a.local.rglob('*.txt')): yield f.read_text(encoding='utf-8')
        else:
            from datasets import load_dataset
            for lang in ('ru','en'):
                ds=load_dataset('wikimedia/wikipedia',f'20231101.{lang}',split='train',streaming=True)
                for row in ds.take(a.articles): yield row['text']
    with (corpus/'train.txt').open('w',encoding='utf-8') as tr, (a.out/'valid.txt').open('w',encoding='utf-8') as va:
        for raw in texts():
            s=raw.strip(); h=hashlib.sha256(s.encode()).hexdigest()
            if len(s)<100 or h in seen: continue
            seen.add(h); split='valid' if int(h[:8],16)%100==0 else 'train'
            (va if split=='valid' else tr).write(s+'\n\n'); counts[split]+=1
    rng=random.Random(42); rows=[]
    for lang in ('ru','en'):
        for op in ('+','-','*'):
            for x in range(31):
                for y in range(31):
                    ans={'+':x+y,'-':x-y,'*':x*y}[op]
                    q=f'Сколько будет {x} {op} {y}?' if lang=='ru' else f'What is {x} {op} {y}?'
                    rows.append({'user':q,'assistant':str(ans),'group':f'{x}:{op}:{y}'})
    rng.shuffle(rows)
    for split in ('train','valid'):
        with (a.out/f'dialogue_{split}.jsonl').open('w',encoding='utf-8') as f:
            for r in rows:
                valid=int(hashlib.sha256(r['group'].encode()).hexdigest()[:8],16)%20==0
                if valid==(split=='valid'): f.write(json.dumps({k:v for k,v in r.items() if k!='group'},ensure_ascii=False)+'\n')
    print('Articles:',counts,'Arithmetic dialogues:',len(rows))
if __name__=='__main__': main()
