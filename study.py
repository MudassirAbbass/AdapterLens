"""Reproducible reference experiment. The model files are pinned by SHA-256."""
import base64
import csv
import functools
import io
import json
import os
import re
import secrets
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import app
from fetch_assets import ASSETS, FILES

INFO = {'action': 'Compare labels',
 'dataset': 'UCI Sentiment',
 'desc': 'Measure how a rank-one adapter shifts review predictions.',
 'ink': '#4f42c1',
 'label': 'Review prompts · one per line',
 'max': 2,
 'min': 0,
 'model': 'MiniLM L6 · int8',
 'parameter': 'Adapter strength',
 'query': 'The battery lasts all day.\n'
          'The food was cold and bland.\n'
          'A beautifully filmed story.',
 'step': 0.05,
 'symbol': 'lens',
 'task': 'adapters',
 'tint': '#ecebfe',
 'title': 'Response lab',
 'value': 1}
N = app.PROJECT


def ready():
    return all((ASSETS/k).is_file() for k in FILES)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def create_session(data):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])


def execute(root, body):
    query = body.get("query", INFO["query"])
    if not isinstance(query, str) or len(query)>1200:
        raise ValueError("Invalid prompt")
    slider = float(body.get("value", INFO["value"]))
    if not INFO["min"] <= slider <= INFO["max"]:
        raise ValueError("Parameter outside bounds")
    key = time.strftime("%Y%m%d%H%M%S")+"-"+secrets.token_hex(6)
    folder = root/key
    target = folder/"result"
    target.mkdir(parents=True)
    start = time.perf_counter()
    report = experiment(query.strip(), slider, target)
    report.update(source=INFO["dataset"], model=INFO["model"], parameter=slider, query=query,
                  elapsed_ms=round(1000*(time.perf_counter()-start)), assets={k:v[1] for k,v in FILES.items()})
    app.write(target/"report.json",report)
    with (target/"results.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        for row in [report["columns"], *report["rows"]]:
            writer.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v for v in row])
    meta=dict(project=N,id=key,created=time.strftime("%Y-%m-%d %H:%M:%S"),kind="study")
    result=dict(**meta,report=report,files=sorted(x.name for x in target.iterdir()))
    app.write(folder/"record.json",meta)
    app.write(folder/"study.json",result)
    return result


from tokenizers import Tokenizer


@functools.lru_cache(maxsize=1)
def encoder():
    tokenizer = Tokenizer.from_file(str(ASSETS/"tokenizer.json"))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=128)
    path = str(ASSETS/"model.onnx")
    if N in (2,9):
        import onnx
        model = onnx.load(path)
        for layer in range(5):
            node = f"/encoder/layer.{layer}/output/LayerNorm/Add_1_output_0"
            model.graph.output.append(onnx.helper.make_tensor_value_info(node,onnx.TensorProto.FLOAT,[None,None,384]))
        path = model.SerializeToString()
    return tokenizer, create_session(path)


def encode(texts):
    tokenizer, session = encoder()
    vectors = []
    for start in range(0,len(texts),8):
        batch = tokenizer.encode_batch(texts[start:start+8])
        ids = np.asarray([item.ids for item in batch],np.int64)
        mask = np.asarray([item.attention_mask for item in batch],np.int64)
        outputs = session.run(None,{"input_ids":ids,"attention_mask":mask,"token_type_ids":np.zeros_like(ids)})
        layers = outputs[1:]+outputs[:1] if N in (2,9) else outputs[:1]
        pooled = [(x*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True) for x in layers]
        vectors.append(unit(np.stack(pooled,axis=1)))
    return np.concatenate(vectors,axis=0)


import zipfile


@functools.lru_cache(maxsize=1)
def corpus():
    sentences, labels, domains = [], [], []
    with zipfile.ZipFile(ASSETS/"reviews.zip") as archive:
        for source in ("amazon_cells","yelp","imdb"):
            lines = archive.read(f"sentiment labelled sentences/{source}_labelled.txt").decode("utf8").splitlines()
            for row in lines[:40]:
                sentence, label = row.rsplit("\t",1)
                sentences.append(sentence.strip())
                labels.append(int(label))
                domains.append(source)
    x = encode(sentences)
    y = np.array(labels)
    return sentences,x,y,domains


def sentiment():
    samples,x,y,domains = corpus()
    split = np.arange(len(y))%40 < 28
    direction = x[split & (y==1)].mean(0)-x[split & (y==0)].mean(0)
    return samples,x,y,domains,split,unit(direction)


def experiment(query, strength, target):
    samples,x,y,domains,_,_ = sentiment()
    prompts = [s.strip()[:300] for s in query.splitlines() if s.strip()][:8] or samples[-3:]
    # Fit each probe independently. The first domain supplies a frozen readout.
    # Least squares on the target domain gives a rank-one residual for each layer.
    base = unit(x[:40][y[:40]==1].mean(0)-x[:40][y[:40]==0].mean(0))
    offset = x[:40].mean(0)
    test = np.concatenate([x[80:],encode(prompts)])
    before = np.einsum("bld,ld->bl",test-offset,base)
    updates,weights = [],[]
    for layer in range(x.shape[1]):
        z = x[40:80,layer]-offset[layer]
        residual = (2*y[40:80]-1)*0.25 - z@base[layer]
        w = z.T @ np.linalg.solve(z@z.T + 0.25*np.eye(len(z)),residual)
        weights.append(w)
        updates.append(strength*np.outer((test[:,layer]-offset[layer])@w,base[layer]))
    delta = np.stack(updates,axis=1)
    after = before+np.einsum("bld,ld->bl",delta,base)
    change = np.linalg.norm(delta,axis=2)
    np.savez(target/"adapter.npz",down=np.stack(weights),up=base,offset=offset,strength=strength)
    def accuracy(a):
        return f"{np.mean((a[:40,-1]>0)==y[80:]):.1%}"
    if N == 2:
        columns=["Prompt","Frozen","Adapted","Δ margin"]
        names=["negative","positive"]
        rows=[[p,names[int(a>0)],names[int(b>0)],round(float(b-a),4)] for p,a,b in zip(prompts,before[40:,-1],after[40:,-1])]
    else:
        columns=["Layer","Mean L2","Peak L2","Cosine distance"]
        rows=[[i+1,round(float(col.mean()),5),round(float(col.max()),5),
               round(float(1-(unit(test[:,i]+delta[:,i])*test[:,i]).sum(1).mean()),6)]
              for i,col in enumerate(change[40:].T)]
    return dict(metrics={"Base accuracy":accuracy(before),"Adapted":accuracy(after),"Holdout":40},
                columns=columns,rows=rows,chart=change[40:].mean(0).tolist(),
                heat=change[40:].tolist(), labels=prompts,
                caption="Mean L2 change across prompts by encoder layer",
                note="Amazon readout · Yelp residual fit · IMDb holdout. Each rank-one probe acts on a frozen layer’s pooled output independently. Changes do not propagate into subsequent layers.")
