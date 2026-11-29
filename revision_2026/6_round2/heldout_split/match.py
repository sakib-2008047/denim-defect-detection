import numpy as np, pandas as pd, glob, os

def iou(a, b):
    ax1, ay1, ax2, ay2 = (a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2)
    bx1, by1, bx2, by2 = (b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2)
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    return inter / (a[2] * a[3] + b[:, 2] * b[:, 3] - inter + 1e-12)

def match(p, g):
    p = p.sort_values('conf', ascending=False).reset_index(drop=True)
    p['tp'] = False
    g = g.reset_index(drop=True)
    g['mconf'] = 0.0
    idx = {k: v.index.to_numpy() for k, v in g.groupby(['image', 'cls'])}
    used = {k: np.zeros(len(v), bool) for k, v in idx.items()}
    for i, r in p.iterrows():
        k = (r.image, r.cls)
        if k not in idx:
            continue
        gi = idx[k]
        ious = iou(np.array([r.xc, r.yc, r.w, r.h]), g.loc[gi, ['xc', 'yc', 'w', 'h']].to_numpy())
        ious[used[k]] = -1
        j = int(np.argmax(ious))
        if ious[j] >= 0.5:
            used[k][j] = True
            p.at[i, 'tp'] = True
            g.at[gi[j], 'mconf'] = r.conf
    return (p, g)

def ap_per_class(p, g):
    p, g = match(p, g)
    out = {}
    for c in range(4):
        q = p[p.cls == c].sort_values('conf', ascending=False)
        n = (g.cls == c).sum()
        tp = q.tp.to_numpy().astype(float)
        ctp = np.cumsum(tp)
        cfp = np.cumsum(1 - tp)
        rec = ctp / n
        prec = ctp / np.maximum(ctp + cfp, 1e-09)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[1], prec, [0]])
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        x = np.linspace(0, 1, 101)
        out[c] = np.trapezoid(np.interp(x, mrec, mpre), x)
    return out
