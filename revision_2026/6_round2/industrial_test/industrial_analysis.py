import sys, os, csv, json, collections
from scipy.stats import beta
ROOT = sys.argv[1] if len(sys.argv) > 1 else 'industrial_test'
CLS = {'hole': 'Holes', 'missing yarn': 'Missing_Yarn', 'oil stain': 'Oil_Stain', 'abrasion mark': 'Abrasion_Mark'}

def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f'{100 * lo:.0f}-{100 * hi:.0f}%'
labels = {r['File name']: r for r in csv.DictReader(open(os.path.join(ROOT, 'industrial_labels.csv')))}
boxes = {}
for fab in 'AB':
    for r in csv.DictReader(open(os.path.join(ROOT, 'nb9', f'static_industrial_{fab}', 'images.csv'))):
        boxes[r['file']] = json.loads(r['boxes_json'])
res = collections.defaultdict(list)
for fn, lab in labels.items():
    cls = lab['Class (assigned by the authors)'].strip().lower()
    best = max([b['conf'] for b in boxes[fn] if b['cls'] == CLS[cls]], default=0.0)
    res[lab['Fabric'], cls].append(best)
print('Fabric  Class          n   detected@0.60 (95% CI)   detected@0.25')
allv = []
for k in sorted(res):
    v = res[k]
    allv += v
    d60 = sum((c >= 0.6 for c in v))
    d25 = sum((c >= 0.25 for c in v))
    print(f'{k[0]:6s}  {k[1]:13s} {len(v):3d}   {d60:3d} ({cp(d60, len(v))})        {d25:3d}')
d60 = sum((c >= 0.6 for c in allv))
d25 = sum((c >= 0.25 for c in allv))
print(f'All                    {len(allv):3d}   {d60:3d} ({cp(d60, len(allv))})        {d25:3d}')
clean = [r['File name'] for r in csv.DictReader(open(os.path.join(ROOT, 'defect_free_photos.csv')))]
fs = sum((max([b['conf'] for b in boxes[f]], default=0) >= 0.6 for f in clean))
print(f'Defect-free photos with any box >= 0.60: {fs} of {len(clean)} ({cp(fs, len(clean))})')
