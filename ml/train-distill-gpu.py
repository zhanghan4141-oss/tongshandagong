#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通山打拱 · 搜索蒸馏（GPU 版）
读 ml/gen-distill-raw.js 落盘的 JSONL，构建「原始牌面」（花色×点数网格）丰富表示，
在 GPU 上训练深度 MLP 拟合 MC 的价值函数，测「学生 argmax 与老师 MC 的一致率」。
用法：py ml/train-distill-gpu.py [--data ml/distill-raw.jsonl --hidden 512,512,512 --epochs 30 --lr 1e-3 --batch 512 --split 0.9]
"""
import json, argparse, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

TYPES = ['single','pair','triple','seqPair','airplane','fiftyK','bomb','rollcage','kingBomb','fiftyCage']
TI = {t:i for i,t in enumerate(TYPES)}
BOMB_TYPES = {'bomb','rollcage','kingBomb','fiftyCage'}
RANKS, SUITS = 13, 4

def count_grid(cards):
    g = np.zeros((RANKS, SUITS), dtype=np.float32)
    for c in cards:
        r, s, j = int(c[0]), int(c[1]), int(c[2])
        if not j:
            g[r][s] += 1.0
    return g

def joker_count(cards):
    return float(sum(1 for c in cards if int(c[2])))

def type_onehot(t):
    oh = np.zeros(len(TYPES), dtype=np.float32)
    if t in TI: oh[TI[t]] = 1.0
    return oh

def team_of(rec, seat):
    if rec['mode'] == 'hard':
        return []
    ld, pt = rec['ld'], rec['pt']
    if seat in (ld, pt):
        return [ld, pt]
    return [i for i in range(4) if i not in (ld, pt)]

def state_vec(rec, seat):
    v = []
    own_c = count_grid(rec['hand'])
    played_c = count_grid(rec['played'])
    unseen_c = np.clip(2.0 - own_c - played_c, 0.0, 2.0)
    v.extend((own_c/2.0).flatten())        # 52
    v.extend((played_c/2.0).flatten())     # 52
    v.extend((unseen_c/2.0).flatten())     # 52
    v.append(joker_count(rec['hand'])/8.0)
    v.append(joker_count(rec['played'])/8.0)
    cnt = np.array(rec['cnt'], dtype=np.float32)/28.0
    v.extend(cnt)                          # 4
    v.extend(np.array(rec['out'], dtype=np.float32))  # 4
    v.append(float(rec['tp'])/200.0)       # 1
    lp = rec['lp']; ls = rec.get('ls', -1)
    if lp is None:
        v.append(1.0)
        v.extend([0.0]*len(TYPES))
        v.extend([0.0, 0.0, 0.0])
        v.extend([0.0, 0.0, 0.0])
        v.append(0.0)
    else:
        v.append(0.0)
        v.extend(type_onehot(lp['ty']))
        v.append((lp.get('val') or 0)/12.0)
        v.append((lp.get('size') or 0)/12.0)
        v.append((lp.get('fan') or 0)/20.0)
        rel = (ls - seat + 4) % 4 if ls >= 0 else 0
        for i in range(1,4): v.append(1.0 if rel == i else 0.0)
        team = team_of(rec, seat)
        v.append(1.0 if (ls >= 0 and ls in team) else 0.0)
    v.append(1.0 if rec['ld'] == seat else 0.0)
    v.append(1.0 if rec['pt'] == seat else 0.0)
    v.append(1.0 if rec['hs'] == seat else 0.0)
    v.append(1.0 if rec['mode'] == '2v2' else 0.0)
    v.append(1.0 if rec['mode'] == 'hard' else 0.0)
    return np.array(v, dtype=np.float32)

def action_vec(rec, cand, seat):
    v = []
    if cand is None:  # 过牌
        v.extend([0.0]*(RANKS*SUITS))
        v.append(0.0)
        v.extend([0.0]*len(TYPES))
        v.extend([0.0, 0.0, 0.0])
        v.append(0.0)
        v.append(0.0)
        v.append(1.0)
    else:
        c = cand['c']; p = cand['p'] or {}
        g = count_grid(c)
        v.extend((g/2.0).flatten())        # 52
        v.append(joker_count(c)/8.0)       # 1
        v.extend(type_onehot(p.get('ty'))) # 10
        v.append((p.get('val') or 0)/12.0)
        v.append((p.get('size') or 0)/12.0)
        v.append((p.get('fan') or 0)/20.0)
        v.append(1.0 if p.get('ty') in BOMB_TYPES else 0.0)
        remain = rec['cnt'][seat] - (p.get('size') or 0)
        v.append(max(0.0, remain)/28.0)
        v.append(0.0)
    return np.array(v, dtype=np.float32)

S_DIM = None
A_DIM = None
F_DIM = None

def clamp_v(v):
    v = float(v)
    if math.isnan(v): v = 0.0
    return max(-8.0, min(8.0, v))

def build_dataset(records):
    X, Y = [], []
    for rec in records:
        seat = rec['turn']
        sv = state_vec(rec, seat)
        vals = [clamp_v(c['v']) for c in rec['cands']]
        if rec.get('passv') is not None:
            vals.append(clamp_v(rec['passv']))
        mean = sum(vals)/len(vals) if vals else 0.0  # 每局面中心化：只学「相对优势」，不学绝对强弱
        for c in rec['cands']:
            av = action_vec(rec, c, seat)
            X.append(np.concatenate([sv, av]))
            Y.append(clamp_v(c['v']) - mean)
        if rec.get('passv') is not None:
            av = action_vec(rec, None, seat)
            X.append(np.concatenate([sv, av]))
            Y.append(clamp_v(rec['passv']) - mean)
    if not X:
        return np.empty((0, F_DIM), dtype=np.float32), np.empty((0, 1), dtype=np.float32)
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32).reshape(-1, 1)
    return X, Y

class MLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        layers = []
        for i in range(len(sizes)-1):
            layers.append(nn.Linear(sizes[i], sizes[i+1]))
            if i < len(sizes)-2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

def eval_agreement(model, records, device):
    model.eval()
    agree = total = 0
    se = 0.0
    with torch.no_grad():
        for rec in records:
            seat = rec['turn']
            sv = torch.from_numpy(state_vec(rec, seat)).float()
            cands = rec['cands']
            tv = [c['v'] for c in cands]
            has_pass = rec.get('passv') is not None
            if has_pass: tv.append(rec['passv'])
            tbest = int(np.argmax(tv))
            best_q = -1e18; sbest = 0
            for i, c in enumerate(cands):
                av = torch.from_numpy(action_vec(rec, c, seat)).float()
                x = torch.cat([sv, av]).unsqueeze(0).to(device)
                q = model(x).item()
                if q > best_q: best_q = q; sbest = i
            if has_pass:
                av = torch.from_numpy(action_vec(rec, None, seat)).float()
                x = torch.cat([sv, av]).unsqueeze(0).to(device)
                q = model(x).item()
                if q > best_q: sbest = len(cands)
            if sbest == tbest: agree += 1
            se += (best_q - tv[tbest])**2
            total += 1
    return agree/total if total else 0.0, (se/total if total else 0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='ml/distill-raw.jsonl')
    ap.add_argument('--hidden', default='512,512,512')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--split', type=float, default=0.9)
    ap.add_argument('--wd', type=float, default=1e-4)
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device}', flush=True)
    if device.type == 'cuda':
        print(f'  GPU: {torch.cuda.get_device_name(0)} 显存 {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB', flush=True)

    print(f'读数据 {a.data} …', flush=True)
    records = []
    with open(a.data, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f'  共 {len(records)} 局面', flush=True)

    # 维度：从首条记录确定
    global S_DIM, A_DIM, F_DIM
    seat0 = records[0]['turn']
    s0 = state_vec(records[0], seat0)
    a0 = action_vec(records[0], records[0]['cands'][0], seat0)
    S_DIM, A_DIM = len(s0), len(a0)
    F_DIM = S_DIM + A_DIM

    # 按局（gid）切训练/测试，避免同局泄漏
    gids = [r['gid'] for r in records]
    uniq = list(dict.fromkeys(gids))
    n_train_games = int(len(uniq) * a.split)
    if len(uniq) > 1:
        n_train_games = max(1, min(n_train_games, len(uniq) - 1))
    train_gids = set(uniq[:n_train_games])
    tr = [r for r in records if r['gid'] in train_gids]
    te = [r for r in records if r['gid'] not in train_gids]
    if not tr or not te:
        # 退化：局太少时退化为记录级 90/10 随机切分
        idx = np.random.permutation(len(records))
        n = max(1, int(len(records) * a.split))
        tr = [records[i] for i in idx[:n]]
        te = [records[i] for i in idx[n:]]
    print(f'  训练 {len(tr)} 局面 / 测试 {len(te)} 局面', flush=True)

    Xtr, Ytr = build_dataset(tr)
    Xte, Yte = build_dataset(te)
    F = F_DIM
    print(f'  状态维度 {S_DIM} + 动作维度 {A_DIM} = {F}，训练样本 {Xtr.shape[0]}', flush=True)

    hidden = [int(x) for x in a.hidden.split(',')]
    sizes = [F] + hidden + [1]
    model = MLP(sizes).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f'  模型 {sizes}，参数量 {nparams}', flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossfn = nn.MSELoss()
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True)

    for ep in range(a.epochs):
        model.train()
        tot = 0.0; n = 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossfn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item()*xb.shape[0]; n += xb.shape[0]
        if (ep+1) % 5 == 0 or ep == 0:
            print(f'  epoch {ep+1}/{a.epochs}  MSE={tot/n:.4f}', flush=True)

    ag, mse = eval_agreement(model, te, device)
    print(f'>>> 学生 vs 老师 MC 一致率 = {ag*100:.1f}%（{int(ag*len(te))}/{len(te)}），测试 MSE={mse:.4f}', flush=True)

    out = a.data + '.pt'
    torch.save({'sizes': sizes, 'state': model.state_dict(), 'agreement': ag}, out)
    print(f'已保存模型到 {out}', flush=True)

if __name__ == '__main__':
    main()
