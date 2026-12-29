"""喂数据训练：把 .txt / .md 丢进 data/ 文件夹，然后运行：

    py -3.11 train.py            # 默认 800 步
    py -3.11 train.py 1500       # 想更熟就加步数

训练完会保存 model.pt（权重 + 字符表），旧模型被覆盖。
"""
import sys
import time
from pathlib import Path

import torch

from model import ToyGPT

DATA_DIR = Path(__file__).with_name('data')
OUT = Path(__file__).with_name('model.pt')
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 800
BATCH, LR = 32, 3e-4

torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. 把 data/ 里所有 txt、md 拼成一份语料
files = sorted(p for p in DATA_DIR.iterdir() if p.suffix.lower() in ('.txt', '.md'))
if not files:
    sys.exit('data/ 文件夹是空的，先放几个 .txt 或 .md 文件进去')
text = '\n'.join(p.read_text(encoding='utf-8') for p in files)
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f'读到 {len(files)} 个文件，共 {len(text)} 字，{len(chars)} 个不同字符，设备 {device}')

# 2. 建模型（配置一并存进 model.pt，generate.py 才能复原）
config = dict(vocab_size=len(chars), block_size=64, n_embd=96, n_head=3, n_layer=3)
model = ToyGPT(**config).to(device)
print(f'参数量 {sum(p.numel() for p in model.parameters()):,}')

def get_batch():
    """输入 64 字，目标是后移一格的 64 字（猜下一个词）。"""
    ix = torch.randint(len(data) - config['block_size'] - 1, (BATCH,))
    x = torch.stack([data[i:i + config['block_size']] for i in ix])
    y = torch.stack([data[i + 1:i + config['block_size'] + 1] for i in ix])
    return x.to(device), y.to(device)

# 3. 训练循环：前向算 loss → 反向传播 → 改权重
opt = torch.optim.AdamW(model.parameters(), lr=LR)
t0 = time.time()
for step in range(STEPS):
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0 or step == STEPS - 1:
        print(f'step {step:4d}  loss {loss.item():.4f}')

# 4. 保存权重和字符表
torch.save({'model': model.state_dict(), 'chars': chars, 'config': config}, OUT)
print(f'训练完成，用时 {time.time() - t0:.0f} 秒，已保存 {OUT.name}（想试效果：py -3.11 generate.py）')
