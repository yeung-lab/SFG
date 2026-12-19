#!/usr/bin/env python3
"""paired_hps.py <base hps_per_image.json> <method hps_per_image.json>: paired HPS difference with a style-stratified prompt bootstrap (10k)."""
import json, sys
import numpy as np
a, b = (json.load(open(p)) for p in sys.argv[1:3])
pa = {r['index']: r for r in a['per_image']}; pb = {r['index']: r for r in b['per_image']}
assert set(pa) == set(pb) and all(pa[i]['prompt'] == pb[i]['prompt'] for i in pa)
idx = sorted(pa); d = np.array([pb[i]['hps'] - pa[i]['hps'] for i in idx]); st = np.array([pa[i]['style'] for i in idx])
rng = np.random.default_rng(0); groups = [np.where(st == s)[0] for s in sorted(set(st))]
boots = np.empty(10000)
for k in range(10000):
    boots[k] = np.concatenate([d[rng.choice(g, len(g))] for g in groups]).mean()
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"n={len(d)} base={a['hpsv21']:.3f} method={b['hpsv21']:.3f} diff={d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] win={np.mean(d>0):.3f}")
for s, g in zip(sorted(set(st)), groups):
    print(f"  {s}: base {np.mean([pa[idx[j]]['hps'] for j in g]):.3f} method {np.mean([pb[idx[j]]['hps'] for j in g]):.3f} diff {d[g].mean():+.3f}")
