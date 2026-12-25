import json,random
from pathlib import Path
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
SPECIAL=['<pad>','<unk>','<user>','<bot>','<end>']
def prepare():
    lines=Path('dataset.txt').read_text().splitlines(); rows=[]
    for a,b in zip(lines[::2],lines[1::2]):
        rows.append([(a.split(': ',1)[-1],b.split(': ',1)[-1])])
    rng=random.Random(42); rng.shuffle(rows); valid=rows[:30]; train=rows[30:]
    # Synthetic arithmetic and multi-turn examples, not independent human dialogues.
    for a in range(15):
        for b in range(15):
            train.append([(f'Сколько будет {a} плюс {b}?',str(a+b))])
    for name in ['Данил','Анна','Максим','Оля','Иван','Алексей','Мария','Саша']:
        train.append([(f'Меня зовут {name}.',f'Приятно познакомиться, {name}!'),('Как меня зовут?',f'Тебя зовут {name}.')])
    for q in ['Расскажи неизвестный факт','Что такое квазибрум','Какая погода сейчас','Что я думаю','Пиши без ошибок','Напиши с ошибками']:
        train.append([(q,'Я пока не умею уверенно отвечать на этот вопрос.')])
    if Path('tokenizer.json').exists():
        tok=Tokenizer.from_file('tokenizer.json')
    else:
        tok=Tokenizer(models.BPE(unk_token='<unk>')); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel(); tok.train_from_iterator((s for row in train for pair in row for s in pair),trainers.BpeTrainer(vocab_size=4096,special_tokens=SPECIAL,initial_alphabet=pre_tokenizers.ByteLevel.alphabet())); tok.save('tokenizer.json')
    Path('dialogs.json').write_text(json.dumps({'train':train,'valid':valid},ensure_ascii=False)); print('train',len(train),'valid',len(valid),'vocab',tok.get_vocab_size())
if __name__=='__main__': prepare()
