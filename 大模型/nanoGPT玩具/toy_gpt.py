"""最小的 GPT：用你自己的笔记，从随机猜字练到学会笔记里的说法。

跑法：python toy_gpt.py
对照你的笔记《大模型对话记忆.md》第 3 节：这里的 Block 就是那边的 OneLayer。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path

torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. 数据：字符表 = 语料里出现过的所有字；模型只认编号，不认汉字
text = Path(__file__).with_name('corpus.txt').read_text(encoding='utf-8')
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# 2. 超参数（很小，几分钟内跑完）
vocab_size = len(chars)
block_size = 64        # 每次最多回看 64 个字
n_embd = 96            # 每个字用 96 个数字表示
n_head = 3             # 3 个头，各看 32 维
n_layer = 3            # Block 叠 3 层（笔记里「变压器 I 重复 N 次」）
batch_size = 32
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1500

def get_batch():
    """随机取 32 段，每段 64 个字；输入是前 64 字，目标是后移一格的 64 字（猜下一个词）。"""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

# 3. 一个注意力头：每个字只跟「自己及之前」的字打招呼（因果掩码）
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        score = q @ k.transpose(-2, -1) * (C // n_head) ** -0.5
        score = score.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # 不许偷看后面
        return F.softmax(score, dim=-1) @ v

class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head() for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

# 4. 一层 Transformer = 注意力 + MLP，各带一条残差短路
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHead()
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

# 5. 整个 GPT：字编号 → 向量 → 叠 N 层 → 预测下一个字的概率
class ToyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1)) if targets is not None else None
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, max_new=120):
        for _ in range(max_new):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :] / 0.8, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

model = ToyGPT().to(device)
print(f'设备={device}  参数量={sum(p.numel() for p in model.parameters()):,}')
prompt = '大模型'
p_idx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=device)
print('\n[训练前]', ''.join(itos[i] for i in model.generate(p_idx, 80)[0].tolist()))

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for step in range(steps):
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0 or step == steps - 1:
        print(f'step {step:4d}  loss {loss.item():.4f}')
    if step == steps // 2:
        with torch.no_grad():
            mid = ''.join(itos[i] for i in model.generate(p_idx, 60)[0].tolist())
        print(f'[训练中段] {mid}')

print('\n[训练后]', ''.join(itos[i] for i in model.generate(p_idx, 80)[0].tolist()))
