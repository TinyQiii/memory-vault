"""对照实验：只改层数 n_layer，其余完全一样，看 1 层能训成什么样。

跑法：py -3.11 compare_layers.py
"""
import time
from pathlib import Path

import torch

from model import ToyGPT

DATA = Path(__file__).with_name('data')
text = '\n'.join(p.read_text(encoding='utf-8')
                 for p in sorted(DATA.iterdir()) if p.suffix.lower() in ('.txt', '.md'))
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
BLOCK = 64


def run(n_layer, steps):
    torch.manual_seed(42)  # 同一个初始化种子，排除运气因素
    cfg = dict(vocab_size=len(chars), block_size=BLOCK, n_embd=96, n_head=3, n_layer=n_layer)
    model = ToyGPT(**cfg)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    g = torch.Generator().manual_seed(1234)  # 同一批抽样顺序
    t0 = time.time()
    for _ in range(steps):
        ix = torch.randint(len(data) - BLOCK - 1, (32,), generator=g)
        x = torch.stack([data[i:i + BLOCK] for i in ix])
        y = torch.stack([data[i + 1:i + BLOCK + 1] for i in ix])
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt = time.time() - t0
    model.eval()
    print(f'\n=== n_layer={n_layer}  steps={steps}  参数量={nparams:,}  用时={dt:.0f}s  loss={loss.item():.4f} ===')
    for prompt in ['大模型', '我是一名', '一句话']:
        ids = [stoi[c] for c in prompt if c in stoi]
        torch.manual_seed(7)
        out = model.generate(torch.tensor([ids]), max_new=70)[0].tolist()
        print(f'[{prompt}] ' + ''.join(itos[i] for i in out).replace('\n', ' / '))


run(1, 1500)
run(3, 1500)
run(1, 4000)
