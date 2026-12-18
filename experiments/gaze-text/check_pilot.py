"""Check causality, the no-gaze control and the saved experiment matrix."""
import json
from pathlib import Path
import torch
from gaze_pilot import Pilot, DEVICE


def checks():
    torch.manual_seed(123)
    torch.set_num_threads(2)
    x = torch.randn(4, 64, 5, device=DEVICE)
    y = torch.randint(0, 27, (4, 128), device=DEVICE)
    changed = y.clone()
    changed[:, 57:] = (y[:, 57:] + 1) % 27
    with torch.no_grad():
        for mode in ('text', 'ae', 'vae'):
            net = Pilot(mode).eval().to(DEVICE)
            original = net(x, y)[0]
            alternate = net(x, changed)[0]
            rolled = net(x.roll(1, 0), y)[0]
            torch.testing.assert_close(original[:, :58], alternate[:, :58])
            assert not torch.allclose(original[:, 58:], alternate[:, 58:])
            assert torch.allclose(original, rolled) == (mode == 'text')
            print(mode, 'passed causality and input checks')


def report():
    d = json.loads(Path(__file__).with_name('results.json').read_text())
    rows = d['runs']
    seeds = sorted(set(r['seed'] for r in rows))
    books = sorted(set(r['held_book'] for r in rows))
    assert len(books) == 4 and len(rows) == len(seeds)*12
    for book in books:
        subset = [r for r in rows if r['held_book'] == book]
        assert len({(r['test'],r['train'],r['chars']) for r in subset}) == 1
        assert len({(r['seed'],r['mode']) for r in subset}) == len(seeds)*3
    assert all(r['bpc'] == r['swapped_bpc'] for r in rows if r['mode'] == 'text')
    for group in [[s] for s in seeds]+[seeds]:
        for mode in ('text', 'ae', 'vae'):
            runs = [r for r in rows if r['seed'] in group and r['mode'] == mode]
            def avg(f):
                return sum(r[f]*r['chars'] for r in runs)/sum(r['chars'] for r in runs)
            print(group, mode, sum(r['test'] for r in runs)//len(group), 'recordings per seed',
                  'BPC %.6f swapped %.6f top1 %.4f'%(avg('bpc'), avg('swapped_bpc'), avg('top1_char')),
                  'exact',sum(r['greedy_exact'] for r in runs))


if __name__ == '__main__':
    checks()
    report()
