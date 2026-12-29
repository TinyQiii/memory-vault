"""用训练好的模型接龙：

    py -3.11 generate.py 大模型          # 给开头，接 120 字
    py -3.11 generate.py                # 不给开头则进入交互模式，输入空行退出
"""
import sys
from pathlib import Path

import torch

from model import ToyGPT

CKPT = Path(__file__).with_name('model.pt')

ckpt = torch.load(CKPT, map_location='cpu', weights_only=True)
model = ToyGPT(**ckpt['config'])
model.load_state_dict(ckpt['model'])
model.eval()
chars, stoi, itos = ckpt['chars'], {c: i for i, c in enumerate(ckpt['chars'])}, {i: c for i, c in enumerate(ckpt['chars'])}

def complete(prompt):
    ids = [stoi[c] for c in prompt if c in stoi]
    if not ids:
        print('（开头里的字模型一个都没见过，换些它学过的字）')
        return
    out = model.generate(torch.tensor([ids]), max_new=120)[0].tolist()
    print(''.join(itos[i] for i in out))

if len(sys.argv) > 1:
    complete(sys.argv[1])
else:
    while True:
        p = input('\n开头（空行退出）: ').strip()
        if not p:
            break
        complete(p)
