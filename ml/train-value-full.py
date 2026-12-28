#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通山打拱 · 全信息价值网（替代 MC 内层 rollout）
读 ml/gen-value-full.js 落盘的「全信息中盘状态 → god 推演到终局的各家 perSeat」，
训练价值网：输入四家完整手牌 + 公共信息，输出各家最终番数。
若测试 MSE 足够低（<1 番²），就能用一个前向替换掉昂贵的 god rollout，让 MC 快 ~100 倍。
用法：py ml/train-value-full.py [--data ml/value-full.jsonl --hidden 512,512,512 --epochs 30]
"""
import json, argparse, math
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

RANKS, SUITS = 13, 4
TYPES = ['single','pair','triple','seqPair','airplane','fiftyK','bomb','rollcage','kingBomb','fiftyCage']
TI = {t:i for i,t in enumerate(TYPES)}

def count_grid(cards):
    g = np.zeros((RANKS, SUITS), dtype=np.float32)
    for c in cards:
        r, s, j = int(c[0]), int(c[1]), int(c[2])
        if not j: g[r][s] += 1.0
    return g

def joker_count(cards):
    return float(sum(1 for c in cards if int(c[2])))

def type_onehot(t):
    oh = np.zeros(len(TYPES), dtype=np.float32)
    if t in TI: oh[TI[t]] = 1.0
    return oh

def hand_vec(cards):
    v = list((count_grid(cards)/2.0).flatten())  # 52
    v.append(joker_count(cards)/8.0)             # 1
    return v

def state_vec(rec):
    v = []
    for h in rec['hands']:                       # 4 × 53 = 212
        v.extend(hand_vec(h))
    pc = count_grid(rec['played']); v.extend((pc/2.0).flatten())  # 52
    v.append(joker_count(rec['played'])/8.0)     # 1
    turn = rec['turn']
    v.extend([1.0 if i == turn else 0.0 for i in range(4)])  # 4
    lp = rec['lp']; ls = rec.get('ls', -1)
    if lp is None:
        v.append(1.0); v.extend([0.0]*len(TYPES)); v.extend([0.0,0.0,0.0]); v.extend([0.0,0.0,0.0,0.0])
    else:
        v.append(0.0); v.extend(type_onehot(lp['ty']))
        v.append((lp.get('val') or 0)/12.0); v.append((lp.get('size') or 0)/12.0); v.append((lp.get('fan') or 0)/20.0)
        v.extend([1.0 if i == ls else 0.0 for i in range(4)])
    v.append(float(rec['tp'])/200.0)             # 1
    for k in ('ld','pt','hs'):                   # 3 × 4 = 12
        x = rec[k]; v.extend([1.0 if i == x else 0.0 for i in range(4)])
    v.append(1.0 if rec['mode'] == '2v2' else 0.0)
    v.append(1.0 if rec['mode'] == 'hard' else 0.0)
    v.extend(rec['out'])                         # 4
    v.extend([c/28.0 for c in rec['cnt']])       # 4
    return np.array(v, dtype=np.float32)

def clamp_v(v):
    v = float(v)
    if math.isnan(v): v = 0.0
    return max(-8.0, min(8.0, v))

class MLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        L = []
        for i in range(len(sizes)-1):
            L.append(nn.Linear(sizes[i], sizes[i+1]))
            if i < len(sizes)-2: L.append(nn.ReLU())
        self.net = nn.Sequential(*L)
    def forward(self, x): return self.net(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='ml/value-full.jsonl')
    ap.add_argument('--hidden', default='512,512,512')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--split', type=float, default=0.9)
    ap.add_argument('--wd', type=float, default=1e-4)
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device}', flush=True)

    records = []
    with open(a.data, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line: records.append(json.loads(line))
    print(f'共 {len(records)} 状态', flush=True)

    idx = np.random.permutation(len(records))
    n = int(len(records) * a.split)
    tr = [records[i] for i in idx[:n]]; te = [records[i] for i in idx[n:]]

    def build(recs):
        X = [state_vec(r) for r in recs]
        Y = [[clamp_v(x) for x in r['v']] for r in recs]
        return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

    Xtr, Ytr = build(tr); Xte, Yte = build(te)
    F = Xtr.shape[1]
    print(f'输入维度 {F}，训练 {Xtr.shape[0]} / 测试 {Xte.shape[0]}', flush=True)

    hidden = [int(x) for x in a.hidden.split(',')]
    model = MLP([F] + hidden + [4]).to(device)
    print(f'模型 {[F]+hidden+[4]}，参数量 {sum(p.numel() for p in model.parameters())}', flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossfn = nn.MSELoss()
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True)

    for ep in range(a.epochs):
        model.train(); tot = 0.0; n = 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss = lossfn(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item()*xb.shape[0]; n += xb.shape[0]
        if (ep+1) % 5 == 0 or ep == 0:
            print(f'  epoch {ep+1}/{a.epochs} 训练 MSE={tot/n:.4f}', flush=True)

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xte).to(device)).cpu().numpy()
    mse = float(np.mean((pred - Yte)**2))
    mae = float(np.mean(np.abs(pred - Yte)))
    print(f'>>> 测试 MSE={mse:.4f} (RMSE={math.sqrt(mse):.2f} 番)，MAE={mae:.3f} 番', flush=True)
    base = float(np.mean(Yte**2))
    print(f'    （基线：恒预测 0 的 MSE={base:.4f}；方差解释率 R2={1-mse/base:.3f}）', flush=True)
    torch.save({'state': model.state_dict(), 'sizes': [F]+hidden+[4], 'mse': mse, 'mae': mae}, a.data + '.pt')
    print('已保存模型', flush=True)

if __name__ == '__main__':
    main()
