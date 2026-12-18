"""Gaze-conditioned next-character prediction on SB-SAT. See README.md."""
import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SHA = '44c23228e64de64d888cd99dc3809df4f01264ce0f6518db3f3b5cd430efc78d'
CHARS = ' abcdefghijklmnopqrstuvwxyz'
BOS, EOS = 27, 28
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def read_data(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
            raise ValueError('Input differs from the SB-SAT file in README.md.')
    labels, readings = defaultdict(dict), defaultdict(list)
    with path.open(encoding='utf-8', errors='replace', newline='') as f:
        for row in csv.DictReader(f):
            if row['type'] != 'reading':
                continue
            key = row['book_name'], int(row['page'])
            idx = row['CURRENT_FIX_INTEREST_AREA_ID']
            if idx.isdigit():
                word = row['CURRENT_FIX_INTEREST_AREA_LABEL']
                assert labels[key].setdefault(int(idx), word) == word
            readings[(row['RECORDING_SESSION_LABEL'], *key)].append((
                row['PREVIOUS_SAC_ANGLE'], row['PREVIOUS_SAC_AMPLITUDE'],
                row['PREVIOUS_SAC_AVG_VELOCITY'], row['CURRENT_FIX_DURATION'],
                row['PREVIOUS_SAC_CONTAINS_BLINK'], row['CURRENT_FIX_PUPIL']))
    targets = {}
    for key, words in labels.items():
        assert sorted(words) == list(range(1, len(words)+1))
        page = ' '.join(words[i] for i in sorted(words)).lower()
        targets[key] = ' '.join(re.findall('[a-z]+', page))
    assert len(targets) == len(set(targets.values())) == 22
    counts = defaultdict(lambda: defaultdict(int))
    data = []
    for (reader, book, page), rows in readings.items():
        moves = []
        for i, (a, x, v, t, blink, pupil) in enumerate(rows):
            if blink != 'false':
                continue
            try:
                a, x, v = float(a), float(x), float(v)
            except ValueError:
                continue
            if x <= 0 or v <= 0 or not all(map(math.isfinite, (a, x, v))):
                continue
            # The four-title count baseline matches the original eligibility rules.
            try:
                if all(0 < float(w) < math.inf for w in (t, pupil)):
                    counts[reader][book] += 1
            except ValueError:
                pass
            if i == 0:
                continue
            try:
                delay = float(rows[i-1][3])
            except ValueError:
                continue
            if 0 <= delay < math.inf:
                r = math.radians(a)
                moves.append([math.cos(r), math.sin(r), math.log(x), math.log(v), math.log1p(delay)])
        if len(moves) >= 4:
            # Fixed event grid. No word, position, page number or length feature.
            arr = np.asarray(moves)
            grid = np.linspace(0, len(arr)-1, 64)
            gaze = np.stack([np.interp(grid, np.arange(len(arr)), c) for c in arr.T], axis=1)
            text = targets[book, page]
            data.append((reader, book, page, gaze, [CHARS.index(c) for c in text]+[EOS]))
    assert len(data) == 2046
    return sorted(data), counts


def count_baseline(counts):
    counts = np.array([[row[k] for k in sorted(row)] for row in counts.values()
                       if len(row) == 4 and min(row.values()) >= 250])
    assert counts.shape == (90, 4)
    fold = np.random.default_rng(17).permutation(90) % 5
    hits = 0
    for i in range(5):
        centers = np.median(counts[fold != i], axis=0)
        pred = np.abs(counts[fold == i, :, None]-centers).argmin(-1)
        hits += int((pred == np.arange(4)).sum())
    return dict(title_hits=hits, title_total=360)


class Pilot(nn.Module):
    def __init__(self, mode, dim=64):
        super().__init__()
        self.mode = mode
        self.embed = nn.Embedding(29, dim)
        self.pos = nn.Parameter(torch.randn(1, 800, dim)*0.1)
        self.gpos = nn.Parameter(torch.randn(1, 64, dim)*0.1)
        self.project = nn.Linear(5, dim)
        self.enc = nn.TransformerEncoderLayer(dim, 4, 128, dropout=0.1, batch_first=True)
        self.stats = nn.Linear(dim, 24)
        self.reconstruct = nn.Linear(12, 40)
        self.memory = nn.Linear(12, dim)
        self.dec = nn.TransformerDecoderLayer(dim, 4, 128, dropout=0.1, batch_first=True)
        self.head = nn.Linear(dim, 29)
        self.register_buffer('mask', torch.ones(800, 800, dtype=torch.bool).triu(1))

    def forward(self, x, y):
        # Content only flows from past characters and from the gaze bottleneck.
        if self.mode == 'text':
            z = x.new_zeros((len(x), 8, 12))
            kl = recon = x.new_zeros(())
        else:
            h = self.enc(self.project(x)+self.gpos).reshape(len(x), 8, 8, -1).mean(2)
            mu, logvar = self.stats(h).chunk(2, dim=-1)
            logvar = logvar.clamp(-6, 4)
            kl = 0.5*(mu.square()+logvar.exp()-1-logvar).mean()
            z = mu
            if self.mode == 'vae' and self.training:
                z = z + torch.randn_like(z)*(0.5*logvar).exp()
            recon = F.mse_loss(self.reconstruct(z).reshape_as(x), x)
        prev = F.pad(y[:, :-1].clamp_min(0), (1, 0), value=BOS)
        n = y.size(1)
        h = self.dec(self.embed(prev)+self.pos[:, :n], self.memory(z),
                     tgt_mask=self.mask[:n, :n], tgt_is_causal=True)
        return self.head(h), recon, kl


def ce(logits, y):
    return F.cross_entropy(logits.transpose(1, 2).float(), y, ignore_index=-1, reduction='none')


def chunks(ids, batch_size=48):
    return ids.split(batch_size)


def run(data, held, held_readers, mode, seed, epochs):
    train = [r for r in data if r[0] not in held_readers and r[1] != held]
    test = [r for r in data if r[0] in held_readers and r[1] == held]
    assert not set(r[0] for r in train) & set(r[0] for r in test)
    assert not set(tuple(r[4]) for r in train) & set(tuple(r[4]) for r in test)
    by_reader = defaultdict(list)
    for i, row in enumerate(test):
        by_reader[row[0]].append(i)
    swap = np.arange(len(test))
    for indices in by_reader.values():
        assert len(indices) > 1
        swap[indices] = np.roll(indices, -1)
    torch.manual_seed(seed)
    x = torch.tensor(np.stack([r[3] for r in train+test]), dtype=torch.float32, device=DEVICE)
    sd, mean = torch.std_mean(x[:len(train)], dim=(0,1))
    x = ((x-mean)/sd.clamp_min(1e-6)).clamp(-5, 5)
    y = nn.utils.rnn.pad_sequence([torch.tensor(r[4]) for r in train+test],
                                   batch_first=True, padding_value=-1).to(DEVICE)
    model = Pilot(mode).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        for ids in chunks(torch.randperm(len(train), generator=generator).to(DEVICE)):
            opt.zero_grad(set_to_none=True)
            logits, recon, kl = model(x[ids], y[ids])
            loss = ce(logits, y[ids]).sum()/(y[ids] != -1).sum() + 0.1*recon
            if mode == 'vae':
                loss = loss + 0.01*min((epoch+1)/3, 1)*kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
    model.eval()
    def score(order):
        bits, exact, top1 = [], 0, 0
        with torch.no_grad():
            for ids in chunks(torch.arange(len(test), device=DEVICE)):
                key = y[len(train)+ids]
                logits, _, _ = model(x[len(train)+order[ids]], key)
                mask = (key >= 0) & (key != EOS)
                bits.append((ce(logits, key)*mask).sum(1)/math.log(2))
                ok = logits.argmax(-1) == key
                exact += int((ok | (key == -1)).all(1).sum())
                top1 += int((ok & mask).sum())
        return torch.cat(bits).double().cpu().numpy(), exact, top1
    bits, exact, hits = score(torch.arange(len(test), device=DEVICE))
    swapped, _, _ = score(torch.tensor(swap, device=DEVICE))
    n = sum(len(r[4])-1 for r in test)
    assert np.isfinite(bits).all() and np.isfinite(swapped).all()
    return dict(held_book=held, mode=mode, seed=seed, train=len(train), test=len(test),
                chars=n, bpc=bits.sum()/n, swapped_bpc=swapped.sum()/n,
                top1_char=hits/n, greedy_exact=exact)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', type=Path)
    p.add_argument('--out', type=Path, default=Path('results.json'))
    p.add_argument('--seeds', nargs='+', type=int, default=[17, 29, 43])
    p.add_argument('--epochs', type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(4)
    if DEVICE == 'cuda':
        torch.set_float32_matmul_precision('high')
    data, counts = read_data(args.csv)
    readers = sorted(set(r[0] for r in data))
    held = set(np.random.default_rng(17).permutation(readers)[:19])
    report = dict(torch=torch.__version__, numpy=np.__version__, device=DEVICE,
                  labels=22, readers=len(readers), held_readers=len(held),
                  epochs=args.epochs, count_only=count_baseline(counts), runs=[])
    print(DEVICE, report['count_only'], flush=True)
    for seed in args.seeds:
        for book in sorted(set(r[1] for r in data)):
            for mode in ('text', 'ae', 'vae'):
                start = time.time()
                row = run(data, book, held, mode, seed, args.epochs)
                report['runs'].append(row)
                args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
                print(seed, book, mode, round(row['bpc'], 5), round(row['swapped_bpc'], 5),
                      round(time.time()-start, 1), flush=True)


if __name__ == '__main__':
    main()
