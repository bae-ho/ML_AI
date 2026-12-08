"""C-2 step 2: fit beta per category on validation good images + synthetic lighting (no test data).

Criterion (pre-registered): smallest beta in BETA_GRID such that the 95th percentile of image scores
(max A') of the synthetic-lighting variants is <= the 95th percentile of the clean validation images'
scores. If no beta satisfies it, the beta with the smallest gap (ties -> smaller beta).

Usage: python scripts/c2_fit_beta.py --fit superadd/outputs/c2/fit/baseline \
          --ref superadd/outputs/c2/reference --out configs/c2_beta_baseline.json --diag results/c2_fit_baseline.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from industrial.illumination import BETA_GRID, adjust, deviation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit', type=Path, required=True)
    ap.add_argument('--ref', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--diag', type=Path, required=True)
    args = ap.parse_args()
    betas, diag = {}, []
    for cat_dir in sorted(p for p in args.fit.iterdir() if p.is_dir()):
        category = cat_dir.name
        ref = np.load(args.ref / f'{category}.npz')
        items = []
        for f in sorted(cat_dir.glob('*.npz')):
            d = np.load(f)
            variant = f.stem.split('__')[1]
            items.append((variant, d['A'].astype(np.float32), deviation(d['L'].astype(np.float32), ref['mu'], ref['q'])))
        clean = [it for it in items if it[0] == 'clean']
        syn = [it for it in items if it[0] != 'clean']
        rows = []
        for beta in BETA_GRID:
            sc = np.array([adjust(A, D, beta).max() for _, A, D in clean])
            ss = np.array([adjust(A, D, beta).max() for _, A, D in syn])
            r = dict(category=category, beta=beta, p95_clean=np.percentile(sc, 95), p95_synthetic=np.percentile(ss, 95),
                     n_clean=len(sc), n_synthetic=len(ss),
                     mean_D_clean=float(np.mean([D.mean() for _, _, D in clean])),
                     mean_D_synthetic=float(np.mean([D.mean() for _, _, D in syn])))
            for kind in ['spotlight', 'gradient', 'exposure']:
                sk = np.array([adjust(A, D, beta).max() for v, A, D in syn if v.startswith(kind)])
                r[f'p95_{kind}'] = np.percentile(sk, 95)
            r['gap'] = r['p95_synthetic'] - r['p95_clean']
            rows.append(r)
        ok = [r for r in rows if r['gap'] <= 0]
        chosen = ok[0] if ok else min(rows, key=lambda r: (r['gap'], r['beta']))
        betas[category] = chosen['beta']
        for r in rows:
            r['chosen'] = r['beta'] == chosen['beta']
        diag += rows
        print(f"{category}: beta={chosen['beta']} gap={chosen['gap']:.4f} (beta=0 gap {rows[0]['gap']:.4f})")
    args.out.write_text(json.dumps(betas, indent=2) + '\n')
    pd.DataFrame(diag).to_csv(args.diag, index=False, float_format='%.5f')


if __name__ == '__main__':
    main()
