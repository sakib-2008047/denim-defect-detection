import sys, os, glob
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import match
ROOT = sys.argv[1] if len(sys.argv) > 1 else 'heldout_runs'
NAMES = {0: 'Holes', 1: 'Abrasion mark', 2: 'Oil stain', 3: 'Missing yarn'}
THR = 0.6

def pooled(prefix):
    G = []
    for d in sorted(glob.glob(os.path.join(ROOT, prefix + '_run*'))):
        p, g = match(pd.read_csv(os.path.join(d, 'test_predictions.csv')), pd.read_csv(os.path.join(d, 'test_ground_truth.csv')))
        G.append(g)
    g = pd.concat(G, ignore_index=True)
    g['hit'] = g.mconf >= THR
    return g
key = ['image', 'cls', 'xc', 'yc', 'w', 'h']
r = pooled('random')
b = pooled('blocked')
m = r[key + ['hit']].merge(b[key + ['hit']], on=key, suffixes=('_r', '_b'))
assert len(m) == len(r) == len(b), 'the two protocols must cover the same instances'
m['cap'] = m.image.map(lambda s: s.rsplit('_', 1)[0] + '#' + str((int(s.rsplit('_', 1)[1].split('.')[0]) - 1) // 6))
print(f'instances: {len(m)}')
rng = np.random.default_rng(0)
for c in [None, 0, 1, 2, 3]:
    q = m if c is None else m[m.cls == c]
    caps = q.cap.unique()
    grp = {k: v for k, v in q.groupby('cap')}
    diff = q.hit_r.mean() - q.hit_b.mean()
    bs = []
    for _ in range(5000):
        s = pd.concat([grp[k] for k in rng.choice(caps, len(caps))])
        bs.append(s.hit_r.mean() - s.hit_b.mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{('All' if c is None else NAMES[c]):14s} random {q.hit_r.mean():.3f}  blocked {q.hit_b.mean():.3f}  difference {diff:+.3f}  (capture-bootstrap 95% CI {lo:.3f} to {hi:.3f})")
n10 = int((m.hit_r & ~m.hit_b).sum())
n01 = int((~m.hit_r & m.hit_b).sum())
print(f'McNemar: found only by random-split models {n10}, only by blocked-split models {n01}, exact p = {stats.binomtest(n10, n10 + n01).pvalue:.2e}')
