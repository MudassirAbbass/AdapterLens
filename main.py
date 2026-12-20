import argparse
import csv
import json
from pathlib import Path
import numpy as np
from engine import Mini, HuggingFace
from report import save


def compare(model, prompt):
    a, p, old = model.predict(prompt, False)
    b, q, new = model.predict(prompt, True)
    midpoint = (p + q) / 2
    divergence = sum(float((r * np.log((r + 1e-12) / (midpoint + 1e-12))).sum()) for r in (p, q)) / 2
    return dict(prompt=prompt, base=old, adapted=new, changed=old != new,
                base_top_probability=float(p.max()), adapted_top_probability=float(q.max()),
                js_nats=divergence, layer_rms=np.sqrt(((a - b)**2).mean(axis=(1, 2))).tolist())


def experiment(model, prompts, out):
    rows = [compare(model, p) for p in prompts]
    with (out / 'responses.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(changed=sum(r['changed'] for r in rows), count=len(rows), comparisons=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompts', type=Path, default=Path('prompts.json'))
    parser.add_argument('--base')
    parser.add_argument('--adapter')
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    parser.add_argument('--rank',type=int,default=3)
    parser.add_argument('--steps',type=int,default=120)
    parser.add_argument('--checkpoint',type=Path)
    args = parser.parse_args()
    if args.base and args.checkpoint or not (1<=args.rank<=24 and 1<=args.steps<=500):
        parser.error('Use either a local checkpoint or a base with adapter. Rank 1–24 and steps 1–500.')
    if bool(args.base) != bool(args.adapter):
        parser.error('Provide both --base and --adapter')
    data = json.loads(args.prompts.read_text(encoding='utf8'))
    model = HuggingFace(args.base, args.adapter) if args.base else (Mini.load(args.checkpoint) if args.checkpoint else Mini(data,rank=args.rank,steps=args.steps))
    args.out.mkdir(parents=True, exist_ok=True)
    info = experiment(model, data['test'], args.out)
    if not args.base:
        model.save(args.out/'adapter.npz')
        with (args.out/'learning.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.writer(f)
            writer.writerow(['step','loss_before_update'])
            writer.writerows(enumerate(model.loss,1))
        info.update(initial_loss=model.loss[0], final_loss=model.loss[-1])
    save(args.out, dict(backend=args.base or 'tiny causal attention demo', adapter=args.adapter or f'rank {model.layers[0][1].shape[1]} residual', **info))
