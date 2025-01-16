"""Exercise optional ML stacks with small local training fixtures and no downloaded weights."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs'/'backends'


def evaluate(*args):
    subprocess.run([sys.executable,str(ROOT/'main.py'),'--out',str(OUT/'evaluation'),*map(str,args)],cwd=ROOT,check=True)
    return json.loads((OUT/'evaluation'/'report.json').read_text(encoding='utf8'))


def fit_adapters():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(5)
    torch.set_num_threads(2)
    path=ROOT/'prompts.json'
    data=json.loads(path.read_text(encoding='utf8'))
    triples=data['train']
    words=sorted(set(' '.join(' '.join(t) for t in triples).split()))
    vocab={w:i for i,w in enumerate(['[PAD]','[UNK]','[EOS]']+words)}
    backend=Tokenizer(WordLevel(vocab,unk_token='[UNK]'))
    backend.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]')
    model=GPT2LMHeadModel(GPT2Config(vocab_size=len(tok),n_positions=320,n_embd=48,n_layer=3,n_head=4,
          bos_token_id=None,eos_token_id=2,pad_token_id=0,attn_pdrop=0.,resid_pdrop=0.,embd_pdrop=0.))
    def train(net,col,steps,lr):
        rows=[tok.encode(t[0]+' '+t[col],add_special_tokens=False)+[tok.eos_token_id] for t in triples]
        ids=torch.full((len(rows),max(map(len,rows))),tok.pad_token_id,dtype=torch.long)
        targets=torch.full_like(ids,-100)
        for j,row in enumerate(rows):
            ids[j,:len(row)]=torch.tensor(row)
            start=len(tok.encode(triples[j][0],add_special_tokens=False))
            targets[j,start:len(row)]=ids[j,start:len(row)]
        opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=lr)
        net.train()
        losses=[]
        for step in range(steps):
            opt.zero_grad()
            loss=net(input_ids=ids,attention_mask=(ids!=0).long(),labels=targets,use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        return losses

    base, adapter=OUT/'tiny-gpt',OUT/'lora'
    loss={'base':train(model,1,80,.005)}
    model.save_pretrained(base)
    tok.save_pretrained(base)
    tuning=LoraConfig(task_type='CAUSAL_LM',r=4,lora_alpha=8,lora_dropout=0.,
                      target_modules=['c_attn','c_proj'],fan_in_fan_out=True,bias='none')
    tuned=get_peft_model(model,tuning)
    loss['adapter']=train(tuned,2,100,.01)
    tuned.save_pretrained(adapter)
    (OUT/'training.json').write_text(json.dumps(loss,indent=2))
    evaluate('--base',base,'--adapter',adapter,'--prompts',path)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    fit_adapters()
