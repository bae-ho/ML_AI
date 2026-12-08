"""Build the per-image score table from split anomaly maps (scripts/extract_superadd.py output).

--norm none      (baseline)  score = max(A)                       raw anomaly map maximum
--norm robust_z  (control 1) score = (max(A) - median(A)) / (1.4826 * MAD(A))
                 per-image normalisation by the map's own robust statistics; no parameters, nothing
                 fitted, so nothing is tuned on any split. Median/MAD are used instead of mean/std
                 because the defect and the spotlight region are a minority of pixels and would inflate
                 mean/std; the rule was fixed before looking at test results.

Usage: python -m eval.image_scores <maps dir> <out csv> [--norm none|robust_z]
"""
import argparse
import csv
from pathlib import Path

import numpy as np

EXPECTED = {  # test_public (good, bad) counts per category
    'can': (72, 90), 'fabric': (66, 90), 'fruit_jelly': (20, 60), 'rice': (42, 90),
    'sheet_metal': (24, 90), 'vial': (35, 105), 'wallplugs': (60, 90), 'walnuts': (60, 90),
}


def image_score(a: np.ndarray, norm: str) -> float:
    a = a.astype(np.float32)
    if norm == 'none':
        return float(a.max())
    if norm == 'robust_z':
        med = np.median(a)
        mad = 1.4826 * np.median(np.abs(a - med))
        return float((a.max() - med) / mad)
    raise ValueError(norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('maps_dir', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--norm', default='none', choices=['none', 'robust_z'])
    args = ap.parse_args()
    rows = []
    for category, (n_good, n_bad) in EXPECTED.items():
        for label, n in [('good', n_good), ('bad', n_bad)]:
            files = sorted((args.maps_dir / category / label).glob('*.npy'))
            assert len(files) == n, f'{category}/{label}: {len(files)} maps, expected {n}'
            for f in files:
                scene, lighting = f.stem.split('_', 1)
                rows.append(dict(category=category, label=label, scene=int(scene), lighting=lighting,
                                 stem=f.stem, score=repr(image_score(np.load(f), args.norm))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {len(rows)} rows to {args.out}')


if __name__ == '__main__':
    main()
