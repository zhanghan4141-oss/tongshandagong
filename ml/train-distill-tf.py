#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通山打拱 · 搜索蒸馏（transformer 版）
与 train-distill-gpu.py 的唯一区别：把手牌当「卡片 token 序列」过一层 transformer 自注意力，
学「这几张牌能凑成顺子/对子/炸」的组合结构（平坦 MLP 学不出的那部分），
再把池化后的手牌表示 + 状态/动作标量喂 MLP 头回归 MC 期望收益。
用法：py ml/train-distill-tf.py [--data ml/distill-combined.jsonl --d 64 --layers 3 --heads 4 ...]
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
MAX_HAND = 28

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

def team_of(rec, seat):
    if rec['mode'] == 'hard': return []
    ld, pt = rec['ld'], rec['pt']
    if seat in (ld, pt): return [ld, pt]
    return [i for i in range(4) if i not in (ld, pt)]

def state_vec(rec, seat):
    v = []
    own_c = count_grid(rec['hand']); played_c = count_grid(rec['played'])
    unseen_c = np.clip(2.0 - own_c - played_c, 0.0, 2.0)
    v.extend((own_c/2.0).flatten()); v.extend((played_c/2.0).flatten()); v.extend((unseen_c/2.0).flatten())
    v.append(joker_count(rec['hand'])/8.0); v.append(joker_count(rec['played'])/8.0)
    v.extend((np.array(rec['cnt'], dtype=np.float32)/28.0)); v.extend(np.array(rec['out'], dtype=np.float32))
    v.append(float(rec['tp'])/200.0)
    lp = rec['lp']; ls = rec.get('ls', -1)
    if lp is None:
        v.append(1.0); v.extend([0.0]*len(TYPES)); v.extend([0.0,0.0,0.0]); v.extend([0.0,0.0,0.0]); v.append(0.0)
    else:
        v.append(0.0); v.extend(type_onehot(lp['ty']))
        v.append((lp.get('val') or 0)/12.0); v.append((lp.get('size') or 0)/12.0); v.append((lp.get('fan') or 0)/20.0)
        rel = (ls - seat + 4) % 4 if ls >= 0 else 0
        for i in range(1,4): v.append(1.0 if rel == i else 0.0)
        v.append(1.0 if (ls >= 0 and ls in team_of(rec, seat)) else 0.0)
    v.append(1.0 if rec['ld'] == seat else 0.0); v.append(1.0 if rec['pt'] == seat else 0.0); v.append(1.0 if rec['hs'] == seat else 0.0)
    v.append(1.0 if rec['mode'] == '2v2' else 0.0); v.append(1.0 if rec['mode'] == 'hard' else 0.0)
    return np.array(v, dtype=np.float32)

def action_vec(rec, cand, seat):
    v = []
    if cand is None:
        v.extend([0.0]*(RANKS*SUITS)); v.append(0.0); v.extend([0.0]*len(TYPES)); v.extend([0.0,0.0,0.0]); v.append(0.0); v.append(0.0); v.append(1.0)
    else:
        c = cand['c']; p = cand['p'] or {}
        g = count_grid(c); v.extend((g/2.0).flatten()); v.append(joker_count(c)/8.0)
        v.extend(type_onehot(p.get('ty'))); v.append((p.get('val') or 0)/12.0); v.append((p.get('size') or 0)/12.0); v.append((p.get('fan') or 0)/20.0)
        v.append(1.0 if p.get('ty') in BOMB_TYPES else 0.0)
        remain = rec['cnt'][seat] - (p.get('size') or 0); v.append(max(0.0, remain)/28.0); v.append(0.0)
    return np.array(v, dtype=np.float32)

S_DIM = A_DIM = F_DIM = None

def clamp_v(v):
    v = float(v)
    if math.isnan(v): v = 0.0
    return max(-8.0, min(8.0, v))

# 手牌 → 卡片 token（rank/suit/joker 三路索引 + padding mask），供 transformer
def hand_tokens(hand):
    ranks = np.zeros(MAX_HAND, dtype=np.int64); suits = np.zeros(MAX_HAND, dtype=np.int64); jokers = np.zeros(MAX_HAND, dtype=np.int64)
    mask = np.ones(MAX_HAND, dtype=bool)  # True = 填充位
    n = min(len(hand), MAX_HAND)
    for i in range(n):
        r, s, j = int(hand[i][0]), int(hand[i][1]), int(hand[i][2])
        if j: ranks[i] = 0; suits[i] = 0; jokers[i] = 1
        else: ranks[i] = r + 1; suits[i] = s; jokers[i] = 0  # rank+1 让 0 留作占位
        mask[i] = False
    return ranks, suits, jokers, mask

def build_dataset(records):
    X = []; H = []; Y = []
    for rec in records:
        seat = rec['turn']; sv = state_vec(rec, seat)
        r, s, j, m = hand_tokens(rec['hand'])
        vals = [clamp_v(c['v']) for c in rec['cands']]
        if rec.get('passv') is not None: vals.append(clamp_v(rec['passv']))
        mean = sum(vals)/len(vals) if vals else 0.0
        for c in rec['cands']:
            av = action_vec(rec, c, seat)
            X.append(np.concatenate([sv, av])); H.append((r,s,j,m)); Y.append(clamp_v(c['v'])-mean)
        if rec.get('passv') is not None:
            av = action_vec(rec, None, seat)
            X.append(np.concatenate([sv, av])); H.append((r,s,j,m)); Y.append(clamp_v(rec['passv'])-mean)
    if not X:
        return None, None, None
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32).reshape(-1,1)
    R = np.stack([h[0] for h in H]); Ss = np.stack([h[1] for h in H]); J = np.stack([h[2] for h in H]); Mk = np.stack([h[3] for h in H])
    return X, (R, Ss, J, Mk), Y

class CardTransformer(nn.Module):
    def __init__(self, d=64, heads=4, layers=3):
        super().__init__()
        self.rank_emb = nn.Embedding(14, 32)   # 0=占位, 1..13=点数
        self.suit_emb = nn.Embedding(4, 16)
        self.joker_emb = nn.Embedding(2, 16)
        self.proj = nn.Linear(64, d)
        enc_layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=d*4, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.d = d
    def forward(self, R, Ss, J, mask):
        t = torch.cat([self.rank_emb(R), self.suit_emb(Ss), self.joker_emb(J)], dim=-1)  # (B,28,64)
        t = self.proj(t)
        t = self.enc(t, src_key_padding_mask=mask)  # mask True=pad
        valid = (~mask).float().unsqueeze(-1)
        pooled = (t * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        return pooled  # (B,d)

class Model(nn.Module):
    def __init__(self, d, heads, layers, flat_dim, mlp):
        super().__init__()
        self.tf = CardTransformer(d, heads, layers)
        sizes = [flat_dim + d] + mlp + [1]
        self.mlp = nn.Sequential()
        for i in range(len(sizes)-1):
            self.mlp.add_module('l%d'%i, nn.Linear(sizes[i], sizes[i+1]))
            if i < len(sizes)-2: self.mlp.add_module('r%d'%i, nn.ReLU())
    def forward(self, flat, R, Ss, J, mask):
        h = self.tf(R, Ss, J, mask)
        return self.mlp(torch.cat([flat, h], dim=-1))

def eval_agreement(model, records, device):
    model.eval(); agree = total = 0
    with torch.no_grad():
        for rec in records:
            seat = rec['turn']; sv = torch.from_numpy(state_vec(rec, seat)).float()
            R, Ss, J, mk = hand_tokens(rec['hand'])
            cands = rec['cands']
            tv = [c['v'] for c in cands]
            if rec.get('passv') is not None: tv.append(rec['passv'])
            tbest = int(np.argmax(tv))
            best_q = -1e18; sbest = 0
            for i, c in enumerate(cands):
                av = torch.from_numpy(action_vec(rec, c, seat)).float()
                flat = torch.cat([sv, av]).unsqueeze(0).to(device)
                R_t = torch.from_numpy(R).unsqueeze(0).to(device); S_t = torch.from_numpy(Ss).unsqueeze(0).to(device)
                J_t = torch.from_numpy(J).unsqueeze(0).to(device); m_t = torch.from_numpy(mk).unsqueeze(0).to(device)
                q = model(flat, R_t, S_t, J_t, m_t).item()
                if q > best_q: best_q = q; sbest = i
            if rec.get('passv') is not None:
                av = torch.from_numpy(action_vec(rec, None, seat)).float()
                flat = torch.cat([sv, av]).unsqueeze(0).to(device)
                q = model(flat, R_t, S_t, J_t, m_t).item()
                if q > best_q: sbest = len(cands)
            if sbest == tbest: agree += 1
            total += 1
    return agree/total if total else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='ml/distill-combined.jsonl')
    ap.add_argument('--d', type=int, default=64); ap.add_argument('--heads', type=int, default=4); ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--mlp', default='512,512')
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=512); ap.add_argument('--split', type=float, default=0.9); ap.add_argument('--wd', type=float, default=1e-4)
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device={device}', flush=True)

    records = []
    with open(a.data, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line: records.append(json.loads(line))
    print(f'共 {len(records)} 局面', flush=True)

    global S_DIM, A_DIM, F_DIM
    seat0 = records[0]['turn']; S_DIM = len(state_vec(records[0], seat0)); A_DIM = len(action_vec(records[0], records[0]['cands'][0], seat0)); F_DIM = S_DIM + A_DIM

    gids = [r['gid'] for r in records]; uniq = list(dict.fromkeys(gids))
    nt = int(len(uniq)*a.split)
    if len(uniq) > 1: nt = max(1, min(nt, len(uniq)-1))
    train_gids = set(uniq[:nt])
    tr = [r for r in records if r['gid'] in train_gids]; te = [r for r in records if r['gid'] not in train_gids]
    if not tr or not te:
        idx = np.random.permutation(len(records)); n = max(1, int(len(records)*a.split))
        tr = [records[i] for i in idx[:n]]; te = [records[i] for i in idx[n:]]
    print(f'训练 {len(tr)} / 测试 {len(te)}，flat 输入 {F_DIM}', flush=True)

    Xtr, Htr, Ytr = build_dataset(tr); Xte, Hte, Yte = build_dataset(te)
    mlp = [int(x) for x in a.mlp.split(',')]
    model = Model(a.d, a.heads, a.layers, F_DIM, mlp).to(device)
    print(f'模型 transformer(d={a.d},heads={a.heads},layers={a.layers}) + MLP{mlp}，参数量 {sum(p.numel() for p in model.parameters())}', flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossfn = nn.MSELoss()
    Rt, St, Jt, Mt = Htr
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Rt), torch.from_numpy(St), torch.from_numpy(Jt), torch.from_numpy(Mt), torch.from_numpy(Ytr))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True)

    for ep in range(a.epochs):
        model.train(); tot = 0.0; n = 0
        for xb, rb, sb, jb, mb, yb in dl:
            xb, rb, sb, jb, mb, yb = xb.to(device), rb.to(device), sb.to(device), jb.to(device), mb.to(device), yb.to(device)
            opt.zero_grad(); loss = lossfn(model(xb, rb, sb, jb, mb), yb); loss.backward(); opt.step()
            tot += loss.item()*xb.shape[0]; n += xb.shape[0]
        if (ep+1)%5 == 0 or ep == 0: print(f'  epoch {ep+1}/{a.epochs} MSE={tot/n:.4f}', flush=True)

    ag = eval_agreement(model, te, device)
    print(f'>>> 学生 vs 老师 MC 一致率 = {ag*100:.1f}%（{int(ag*len(te))}/{len(te)}）', flush=True)
    torch.save({'state': model.state_dict(), 'agreement': ag, 'd': a.d, 'heads': a.heads, 'layers': a.layers, 'mlp': mlp, 'flat_dim': F_DIM}, a.data + '.tf.pt')
    print('已保存模型', flush=True)

if __name__ == '__main__':
    main()
