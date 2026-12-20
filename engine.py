"""Small causal attention network. Train only low-rank residuals after fitting a base readout."""
import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Mini:
    def __init__(self, dataset, seed=7, width=24, rank=3, steps=120):
        rng = np.random.default_rng(seed)
        prompts, before, after = zip(*dataset['train'])
        self.labels = sorted(set(before + after))
        vocab = sorted(set(' '.join(prompts).lower().split()))
        self.emb = {w: rng.normal(size=width) for w in vocab}
        self.unknown = np.zeros(width)
        self.pos = rng.normal(size=(128, width)) * .15
        self.layers = [(rng.normal(size=(3, width, width)) / width**.5,
                        rng.normal(size=(width, rank)) * .08, np.zeros((rank, width))) for _ in range(3)]
        y, target = [np.eye(len(self.labels))[[self.labels.index(t) for t in items]] for items in (before, after)]
        features = np.array([self.run(p)[0][-1][-1] for p in prompts])
        self.head = np.linalg.pinv(features) @ (y * 3)
        self.loss = []
        for _ in range(steps):
            grads = [[np.zeros_like(a), np.zeros_like(b)] for _, a, b in self.layers]
            loss = 0.
            for prompt, goal in zip(prompts, target):
                states, cache = self.run(prompt)
                prob = softmax(states[-1][-1] @ self.head)
                loss -= goal @ np.log(prob + 1e-12)
                grad = np.zeros_like(states[-1])
                grad[-1] = (prob - goal) @ self.head.T
                for j in reversed(range(len(cache))):
                    w, a, b = self.layers[j]
                    x, q, k, v, att, hidden = cache[j]
                    grads[j][1] += hidden.T @ grad
                    da = (grad @ b.T) * (1 - hidden**2)
                    grads[j][0] += x.T @ da
                    dv = att.T @ grad * .5
                    ds = grad @ v.T * .5
                    ds = att * (ds - (att * ds).sum(axis=1, keepdims=True)) / width**.5
                    grad = grad + da @ a.T + dv @ w[2].T + ds @ k @ w[0].T + ds.T @ q @ w[1].T
            self.loss.append(float(loss / len(prompts)))
            for (_, a, b), (ga, gb) in zip(self.layers, grads):
                a -= .16 * ga / len(prompts)
                b -= .16 * gb / len(prompts)

    def save(self, path):
        np.savez_compressed(path, labels=self.labels, pos=self.pos, head=self.head,
                            words=list(self.emb), vectors=np.stack(list(self.emb.values())),
                            loss=self.loss, attention=np.stack([w for w,_,_ in self.layers]),
                            left=np.stack([a for _,a,_ in self.layers]), right=np.stack([b for _,_,b in self.layers]))

    @classmethod
    def load(cls, path):
        obj=cls.__new__(cls)
        with np.load(path,allow_pickle=False) as z:
            obj.labels=z['labels'].tolist()
            obj.loss=z['loss'].tolist()
            obj.pos,obj.head=z['pos'],z['head']
            obj.unknown=np.zeros(obj.pos.shape[-1])
            obj.emb=dict(zip(z['words'].tolist(),z['vectors']))
            obj.layers=list(zip(z['attention'],z['left'],z['right']))
        return obj

    def run(self, prompt, adapted=True):
        tokens = prompt.lower().split()
        if not 1 <= len(tokens) <= 128:
            raise ValueError('Use 1 to 128 words')
        x = np.stack([self.emb.get(t, self.unknown) for t in tokens]) + self.pos[:len(tokens)]
        states, cache = [], []
        for w, a, b in self.layers:
            q, k, v = x @ w
            scores = q @ k.T / x.shape[1]**.5
            scores[np.triu_indices(len(x), k=1)] = -np.inf
            att = softmax(scores)
            hidden = np.tanh(x @ a)
            cache.append((x, q, k, v, att, hidden))
            x = x + .5 * att @ v + (hidden @ b if adapted else 0)
            states.append(x)
        return np.stack(states), cache

    def predict(self, prompt, adapted):
        states = self.run(prompt, adapted)[0]
        p = softmax(states[-1, -1] @ self.head)
        return states, p, self.labels[int(p.argmax())]


class HuggingFace:
    """Load a compatible causal LM and a local PEFT adapter. Toggle on the same weights."""
    def __init__(self, base, adapter):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
        self.model = PeftModel.from_pretrained(model, adapter).eval()

    def predict(self, prompt, adapted):
        from contextlib import nullcontext
        x = self.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=256)
        with self.torch.inference_mode(), (nullcontext() if adapted else self.model.disable_adapter()):
            out = self.model(**x, output_hidden_states=True, use_cache=False)
            states = np.stack([t[0].float().cpu().numpy() for t in out.hidden_states[1:]])
            p = out.logits[0, -1].float().softmax(-1).cpu().numpy()
            response = self.model.generate(**x, do_sample=False, num_beams=1, max_new_tokens=32,
                                           pad_token_id=self.tokenizer.eos_token_id)
            return states, p, self.tokenizer.decode(response[0, x.input_ids.shape[1]:], skip_special_tokens=True)
