import csv, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats, optimize
from scipy.special import expit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import match
import argparse
ap = argparse.ArgumentParser(description='Round-2 statistics (Sections 4.4, 4.6, 4.10).')
ap.add_argument('--nb6', required=True, help='folder with the supplementary-trial logs (E1_..., E2_... run folders from NB6), archived dataset')
ap.add_argument('--sup', required=True, help='revision_2026/5_supplementary_trials folder of the code repository')
ap.add_argument('--speed_cells', required=True, help='revision_2026/6_figures/speed_cells_wilson.csv of the code repository')
ap.add_argument('--cv', required=True, help='cv_fold_predictions folder (fold0..4_predictions.csv / _ground_truth.csv)')
ap.add_argument('--out', default='r2_results.json')
args = ap.parse_args()
ROOT, SUP = (args.nb6, args.sup)
FOLD_THR = json.load(open(f'{SUP}/class_thresholds_per_fold.json'))
SETTINGS = [('0.60', 0.6)] + [(f'class_fold{i}', t) for i, t in enumerate(FOLD_THR)]
OUT = {}

def flagged(bs, thr):
    return any((b['conf'] >= (thr[b['cls']] if isinstance(thr, dict) else thr) for b in bs))

def runs(flags, k):
    ev = r = 0
    stopped = False
    for f in flags:
        r = r + 1 if f else 0
        if not stopped and r >= k:
            stopped = True
            ev += 1
        if stopped and (not f):
            stopped = False
    return ev

def load(run):
    d = glob.glob(os.path.join(ROOT, run + '*'))[0]
    det = list(csv.DictReader(open(os.path.join(d, 'detections.csv'))))
    t = np.array([float(r['t_s']) for r in csv.DictReader(open(os.path.join(d, 'frames.csv')))])
    return (t, [json.loads(r['boxes_json']) for r in det], json.load(open(os.path.join(d, 'meta.json'))))

def garwood(x, L):
    lo = 0.0 if x == 0 else stats.chi2.ppf(0.025, 2 * x) / 2
    hi = stats.chi2.ppf(0.975, 2 * x + 2) / 2
    return (x / L, lo / L, hi / L)

def cp(x, n):
    lo = 0.0 if x == 0 else stats.beta.ppf(0.025, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(0.975, x + 1, n - x)
    return (lo, hi)
E1 = {s: load(f'E1_clean_{s}') for s in ('S1', 'S2', 'S3')}
L1 = {s: float(E1[s][0][-1]) * E1[s][2]['speed_cm_s'] / 100 for s in E1}
LTOT = sum(L1.values())
print(f"A. Defect-free fabric: {LTOT:.2f} m ({', '.join((f'{s} {v:.2f} m' for s, v in L1.items()))}); {sum((len(E1[s][0]) for s in E1))} frames")
A = {'fabric_m': round(LTOT, 3), 'per_speed_m': {s: round(v, 3) for s, v in L1.items()}, 'settings': {}}
for name, thr in SETTINGS:
    A['settings'][name] = {}
    for k in (1, 2, 3):
        x = sum((runs([flagged(b, thr) for b in E1[s][1]], k) for s in E1))
        r, lo, hi = garwood(x, LTOT)
        A['settings'][name][f'k{k}'] = {'stops': x, 'per_m': round(r, 3), 'ci95': [round(lo, 3), round(hi, 3)], 'upper95_one_sided': round(stats.chi2.ppf(0.95, 2 * x + 2) / 2 / LTOT, 3)}
for name in ('0.60', 'class_fold0', 'class_fold3'):
    print(f'   {name:12s}', {k: (v['stops'], v['per_m'], v['ci95'], v['upper95_one_sided']) for k, v in A['settings'][name].items()})
cls_k = {k: [A['settings'][f'class_fold{i}'][f'k{k}']['stops'] for i in range(5)] for k in (1, 2, 3)}
print('   class-specific stops over folds:', cls_k)
OUT['A_false_stops_per_metre'] = A
lab = {r['run']: (r['defect_order'].split(), [float(v) for v in r['defect_time_in_video_s'].split()]) for r in csv.DictReader(open(f'{SUP}/E2_defect_labels.csv'))}
E2 = {}
L2 = {}
for s in ('S1', 'S2', 'S3'):
    t, boxes, m = load(f'E2_defects_{s}')
    n = len(t)
    order, sec = lab[f'E2_defects_{s}']
    L2[s] = float(t[-1]) * m['speed_cm_s'] / 100
    start = [t[min(int(x * 30), n - 1)] - 0.5 for x in sec] + [t[-1] + 1]
    E2[s] = []
    for i, c in enumerate(order):
        w = [j for j in range(n) if start[i] <= t[j] < start[i + 1]]
        E2[s].append({'defect': c, 'frames': len(w), 'boxes': [boxes[j] for j in w]})
B = {}
print('\nB. Table 7 with Clopper-Pearson 95% intervals (pooled over speeds, n = 9 per class)')
for name, thr in [('0.60', 0.6), ('class', FOLD_THR[0])]:
    for k in (1, 3):
        row = {}
        for c in ('H', 'MY', 'AM', 'OS'):
            det = [sum((runs([flagged(b, thr) for b in p['boxes']], k) > 0 and (c != 'OS' or any((any((bb['cls'] == 'Oil_Stain' and bb['conf'] >= (thr['Oil_Stain'] if isinstance(thr, dict) else thr) for bb in b)) for b in p['boxes']))) for p in E2[s] if p['defect'] == c)) for s in ('S1', 'S2', 'S3')]
            x = sum(det)
            lo, hi = cp(x, 9)
            row[c] = {'per_speed': det, 'x': x, 'n': 9, 'cp95': [round(lo, 3), round(hi, 3)]}
        B[f'{name}_k{k}'] = row
        print(f'   {name:5s} k={k}: ' + '  '.join((f"{c} {v['x']}/9 [{v['cp95'][0] * 100:.0f}-{v['cp95'][1] * 100:.0f}%]" for c, v in row.items())))
print('   per cell n = 3: 0/3 [0-71%], 1/3 [1-91%], 2/3 [9-99%], 3/3 [29-100%]')
OUT['B_table7_cp'] = B
L2T = sum(L2.values())
OUT['E2_fabric_m'] = round(L2T, 3)
print(f'   defect runs: {L2T:.2f} m of fabric with 36 defects ({36 / L2T:.1f} defects per m, set by the test, not by production)')
print('\nC. Separate stop events per defect pass (moving fabric; no actuation)')
C = {}
for name, thr in [('0.60', 0.6), ('class', FOLD_THR[0])]:
    for k in (1, 3):
        ev = [runs([flagged(b, thr) for b in p['boxes']], k) for s in E2 for p in E2[s] if p['defect'] != 'OS']
        tog = [sum((1 for a, b in zip(fl, fl[1:]) if a != b)) for s in E2 for p in E2[s] if p['defect'] != 'OS' for fl in [[flagged(b, thr) for b in p['boxes']]]]
        det = [e for e in ev if e > 0]
        C[f'{name}_k{k}'] = {'passes_detected': len(det), 'passes_with_more_than_one_event': sum((e > 1 for e in det)), 'events_total': sum(ev), 'extra_events': sum((e - 1 for e in det)), 'max_events_in_one_pass': max(ev), 'state_changes_total': sum(tog)}
        print(f'   {name:5s} k={k}:', C[f'{name}_k{k}'])
OUT['C_oscillations'] = C
cells = pd.read_csv(args.speed_cells)
cells['surface'] = cells['class'].str.startswith(('Oil', 'Abrasion')).astype(int)
grp = {c: i for i, c in enumerate(cells['class'].unique())}
cells['g'] = cells['class'].map(grp)
gh_x, gh_w = np.polynomial.hermite.hermgauss(30)

def nll(par, X):
    beta, logs = (par[:-1], par[-1])
    s = np.exp(logs)
    eta0 = X @ beta
    tot = 0.0
    for gi in range(len(grp)):
        idx = (cells.g == gi).to_numpy()
        y, n = (cells.detected.to_numpy()[idx], cells.n.to_numpy()[idx])
        u = np.sqrt(2) * s * gh_x
        p = expit(eta0[idx][:, None] + u[None, :])
        p = np.clip(p, 1e-12, 1 - 1e-12)
        ll = stats.binom.logpmf(y[:, None], n[:, None], p).sum(0)
        m = ll.max()
        tot += m + np.log((gh_w * np.exp(ll - m)).sum() / np.sqrt(np.pi))
    return -tot

def fit(X, names, start=None):
    p0 = np.zeros(X.shape[1] + 1)
    p0[0] = 1.0
    if start is not None:
        p0[:len(start)] = start
    r = optimize.minimize(nll, p0, args=(X,), method='Nelder-Mead', options={'maxiter': 40000, 'xatol': 1e-07, 'fatol': 1e-09})
    r = optimize.minimize(nll, r.x, args=(X,), method='BFGS')
    H = np.zeros((len(r.x),) * 2)
    h = 0.0001
    for i in range(len(r.x)):
        for j in range(len(r.x)):
            e_i = np.eye(len(r.x))[i] * h
            e_j = np.eye(len(r.x))[j] * h
            H[i, j] = (nll(r.x + e_i + e_j, X) - nll(r.x + e_i - e_j, X) - nll(r.x - e_i + e_j, X) + nll(r.x - e_i - e_j, X)) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    res = {nm: {'est': round(float(b), 4), 'se': round(float(e), 4), 'z_p': round(float(2 * stats.norm.sf(abs(b / e))), 4)} for nm, b, e in zip(names, r.x[:-1], se[:-1])}
    res['sd_random_intercept'] = round(float(np.exp(r.x[-1])), 3)
    return (r.fun, res, r.x)
sp = cells.speed.to_numpy()
sf = cells.surface.to_numpy()
one = np.ones(len(cells))
m0 = fit(np.c_[one, sf], ['intercept', 'surface'])
m1 = fit(np.c_[one, sf, sp], ['intercept', 'surface', 'speed'])
x1 = m1[2]
m2 = min((fit(np.c_[one, sf, sp, sp * sf], ['intercept', 'surface', 'speed', 'speed_x_surface'], start=np.r_[x1[:3], v, x1[3]]) for v in (-0.5, 0.0, 0.5)), key=lambda r: r[0])
ms = cells.surface == 1
D_ = {'m0': m0[1], 'm1': m1[1], 'm2': m2[1], 'LR_speed': {'chi2': round(2 * (m0[0] - m1[0]), 3), 'p': round(float(stats.chi2.sf(2 * (m0[0] - m1[0]), 1)), 4)}, 'nll': [round(m0[0], 4), round(m1[0], 4), round(m2[0], 4)], 'LR_interaction': {'chi2': round(2 * (m1[0] - m2[0]), 3), 'p': round(float(stats.chi2.sf(2 * (m1[0] - m2[0]), 1)), 4)}}
b = m1[1]['speed']
D_['OR_speed_per_cm_s'] = [round(float(np.exp(b['est'])), 3), round(float(np.exp(b['est'] - 1.96 * b['se'])), 3), round(float(np.exp(b['est'] + 1.96 * b['se'])), 3)]
b = m2[1]
D_['OR_speed_structural'] = round(float(np.exp(b['speed']['est'])), 3)
D_['OR_speed_surface'] = round(float(np.exp(b['speed']['est'] + b['speed_x_surface']['est'])), 3)
sub = cells[ms].reset_index(drop=True)
cells_bak = cells
cells = sub
grp_bak = grp
grp = {c: i for i, c in enumerate(cells['class'].unique())}
cells['g'] = cells['class'].map(grp)
s0 = fit(np.c_[np.ones(len(cells))], ['intercept'])
s1 = fit(np.c_[np.ones(len(cells)), cells.speed.to_numpy()], ['intercept', 'speed'])
b = s1[1]['speed']
D_['surface_only'] = {'OR_per_cm_s': [round(float(np.exp(b['est'])), 3), round(float(np.exp(b['est'] - 1.96 * b['se'])), 3), round(float(np.exp(b['est'] + 1.96 * b['se'])), 3)], 'LR_p': round(float(stats.chi2.sf(2 * (s0[0] - s1[0]), 1)), 4), 'sd_random_intercept': s1[1]['sd_random_intercept']}
cells = cells_bak
grp = grp_bak
print('\nD. Binomial mixed model on aggregated counts (sub-class random intercept, 7 sub-classes x 3 speeds)')
print('   speed OR per cm/s (all classes, surface fixed effect):', D_['OR_speed_per_cm_s'], 'LR p', D_['LR_speed']['p'])
print('   interaction LR p', D_['LR_interaction']['p'], ' OR structural', D_['OR_speed_structural'], ' OR surface', D_['OR_speed_surface'])
print('   surface classes only:', D_['surface_only'])
OUT['D_mixed_model'] = D_
print('\nE. Expected-cost comparison (illustrative), excluding oil stains')
opts = {}
for name, thr in [('0.60', 0.6), ('class', FOLD_THR[0])]:
    for k in (1, 3):
        det = sum((runs([flagged(b, thr) for b in p['boxes']], k) > 0 for s in E2 for p in E2[s] if p['defect'] != 'OS'))
        fs = [A['settings'][nm][f'k{k}']['stops'] for nm in (['0.60'] if name == '0.60' else [f'class_fold{i}' for i in range(5)])]
        opts[f'{name}_k{k}'] = {'miss_prob': round(1 - det / 27, 4), 'detected': det, 'n': 27, 'fs_per_m_mean': round(float(np.mean(fs)) / LTOT, 4), 'fs_per_m_max': round(max(fs) / LTOT, 4)}
for o, v in opts.items():
    print('  ', o, v)
E = {'options': opts, 'breakeven': {}}
for d in (0.01, 0.1, 1.0):
    row = {}
    for a, b2 in (('0.60_k1', 'class_k3'), ('0.60_k3', 'class_k3'), ('0.60_k1', '0.60_k3')):
        dfs = opts[b2]['fs_per_m_mean'] - opts[a]['fs_per_m_mean']
        dm = opts[a]['miss_prob'] - opts[b2]['miss_prob']
        row[f'{a}_vs_{b2}'] = None if dm == 0 else round(dfs / (d * dm), 3)
    E['breakeven'][f'd={d}'] = row
print('   break-even R = cost(miss)/cost(false stop) above which the second setting is cheaper:', E['breakeven'])
OUT['E_cost'] = E
G = []
for i in range(5):
    p, g = match(pd.read_csv(os.path.join(args.cv, f'fold{i}_predictions.csv')), pd.read_csv(os.path.join(args.cv, f'fold{i}_ground_truth.csv')))
    G.append(g)
g = pd.concat(G, ignore_index=True)
g['area'] = g.w * g.h
g['aspect'] = np.maximum(g.w / g.h, g.h / g.w)
g['edge'] = (g.xc - g.w / 2 < 0.02) | (g.xc + g.w / 2 > 0.98) | (g.yc - g.h / 2 < 0.02) | (g.yc + g.h / 2 > 0.98)
g['cap'] = g.image.map(lambda s: s.rsplit('_', 1)[0] + '#' + str((int(s.rsplit('_', 1)[1].split('.')[0]) - 1) // 6 + 1))
g['n_in_img'] = g.groupby('image').cls.transform('size')
g['hit'] = g.mconf >= 0.6
F = {}
NAMES = {0: 'Holes', 1: 'Abrasion_Mark', 2: 'Oil_Stain', 3: 'Missing_Yarn'}
print('\nF. Missed instances at 0.60 in held-out CV folds (YOLOv8n, 2,408 instances)')
for c in (1, 3, 0):
    q = g[g.cls == c]
    miss, hit = (q[~q.hit], q[q.hit])
    capmiss = q.groupby('cap').hit.apply(lambda s: (~s).mean())
    r = {'n': len(q), 'missed': len(miss), 'recall': round(q.hit.mean(), 3)}
    for v in ('area', 'aspect'):
        r[v] = {'median_missed': round(float(miss[v].median()), 4), 'median_detected': round(float(hit[v].median()), 4), 'MW_p': round(float(stats.mannwhitneyu(miss[v], hit[v]).pvalue), 4)}
    qa = pd.qcut(q.area, 4, labels=False)
    r['recall_by_area_quartile'] = [round(float(q.hit[qa == i].mean()), 3) for i in range(4)]
    r['edge'] = {'recall_touching_edge': round(float(q.hit[q.edge].mean()), 3) if q.edge.any() else None, 'n_edge': int(q.edge.sum()), 'recall_inside': round(float(q.hit[~q.edge].mean()), 3)}
    r['multi_instance_images'] = {'recall_single': round(float(q.hit[q.n_in_img == 1].mean()), 3), 'recall_multi': round(float(q.hit[q.n_in_img > 1].mean()), 3), 'n_multi': int((q.n_in_img > 1).sum())}
    r['captures'] = {'n': int(capmiss.size), 'all_missed': int((capmiss == 1).sum()), 'none_missed': int((capmiss == 0).sum())}
    r['missed_seen_below_0.60'] = int(((miss.mconf > 0) & (miss.mconf < 0.6)).sum())
    F[NAMES[c]] = r
    print('  ', NAMES[c], json.dumps(r))
OUT['F_error_analysis'] = F
json.dump(OUT, open(args.out, 'w'), indent=1, default=float)
print('\nSaved r2_results.json')
