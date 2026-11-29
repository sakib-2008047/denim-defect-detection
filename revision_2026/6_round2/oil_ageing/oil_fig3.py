import sys, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 7})
stain, out, dpi = (sys.argv[1], sys.argv[2], int(sys.argv[3]))
D = sys.argv[4] if len(sys.argv) > 4 else 'oil_ageing'
conf = {}
for r in csv.DictReader(open(f'{D}/oil_ageing_detections.csv')):
    if r['stain'] == stain:
        conf[r['path'], int(r['nominal_age_s'])] = float(r['max_oil_conf'] or 0)
ages = [0, 15, 30, 60, 120, 300]
paths = [('hi', 'jpg', '1920 × 1080 still'), ('lo', 'png', '640 × 480 frame')]
W = 7.0
L, R, T, B = (0.19, 0.01, 0.17, 0.14)
ws, hs = (0.03, 0.17)
pw = (W - L - R - 5 * ws) / 6
hh, lh = (pw * 9 / 16, pw * 3 / 4)
H = T + hh + hs + lh + B
fig = plt.figure(figsize=(W, H))
y_hi = H - T - hh
y_lo = y_hi - hs - lh
for i, (p, ext, lab) in enumerate(paths):
    y, h = (y_hi, hh) if i == 0 else (y_lo, lh)
    for j, a in enumerate(ages):
        ax = fig.add_axes([(L + j * (pw + ws)) / W, y / H, pw / W, h / H])
        ax.imshow(Image.open(f'{D}/{stain}/{p}_t{a:03d}.{ext}'), aspect='auto')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        c = conf[p, a]
        det = c >= 0.6
        ax.text(0.5, -0.03, f'{c:.2f}', transform=ax.transAxes, ha='center', va='top', fontsize=7, color='black' if det else '#b00020', fontweight='normal' if det else 'bold')
        if i == 0:
            ax.set_title(f'{a} s', fontsize=8, pad=2)
        if j == 0:
            ax.set_ylabel(lab, fontsize=7, labelpad=2)
plt.savefig(out, dpi=dpi, pil_kwargs={'quality': 92} if out.endswith(('.jpg', '.jpeg')) else {})
print(W, round(H, 2))
