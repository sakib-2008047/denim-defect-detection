import sys, csv, statistics
from scipy.stats import binomtest
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else 'oil_ageing_detections.csv')))
conf = {(r['stain'], int(r['nominal_age_s']), r['path']): float(r['max_oil_conf'] or 0) for r in rows}
ages = sorted({a for _, a, _ in conf})
stains = sorted({s for s, _, _ in conf})
for p in ('hi', 'lo'):
    print(p, 'detected:', [sum((conf[s, a, p] >= 0.6 for s in stains)) for a in ages], ' median conf:', [round(statistics.median((conf[s, a, p] for s in stains)), 2) for a in ages], ' ages (s):', ages)
both = neither = hi_only = lo_only = 0
for s in stains:
    for a in ages:
        h, l = (conf[s, a, 'hi'] >= 0.6, conf[s, a, 'lo'] >= 0.6)
        both += h and l
        neither += not h and (not l)
        hi_only += h and (not l)
        lo_only += l and (not h)
print(f'{len(stains) * len(ages)} stain-age pairs: both {both}, neither {neither}, hi only {hi_only}, lo only {lo_only}; exact McNemar p = {binomtest(hi_only, hi_only + lo_only).pvalue:.4f}')
