"""Per-image spatial non-uniformity of the lighting change relative to the regular image.

For every test_public image of condition c (c != regular) and its same-scene regular image:
    ratio = blur(I_c) / blur(I_regular)   (grayscale, 1/8 resolution, Gaussian sigma 8 px,
                                           pixels with blurred regular intensity <= 10 ignored)
A pure exposure (global) change gives a spatially flat ratio; additional local light sources do not.

Columns: mean_ratio (overall brightness change), ratio_cv (std/mean of ratio, main measure),
frac_dev25 (fraction of pixels whose ratio deviates > 25 % from its median).
Caveat: the heavy blur captures large-scale gradients; small specular highlights (vial, can) are
underestimated.

Usage: python scripts/lighting_nonuniformity.py <mvtec_ad_2 dir> results/lighting_nonuniformity.csv
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

CONDITIONS = ['overexposed', 'underexposed', 'shift_1', 'shift_2', 'shift_3', 'shift_4']


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    img = cv2.resize(img, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (0, 0), 8)


def main(root: Path, out: Path):
    rows = []
    for category in sorted(p.name for p in root.iterdir() if (p / 'test_public').is_dir()):
        for label in ['good', 'bad']:
            for path in sorted((root / category / 'test_public' / label).glob('*.png')):
                stem = path.stem
                scene, lighting = stem.split('_', 1)
                if lighting not in CONDITIONS:
                    continue
                a, b = load(path), load(path.with_name(f'{scene}_regular.png'))
                valid = b > 10
                r = a[valid] / b[valid]
                rows.append(dict(category=category, label=label, scene=int(scene), lighting=lighting,
                                 mean_ratio=round(float(r.mean()), 5),
                                 ratio_cv=round(float(r.std() / r.mean()), 5),
                                 frac_dev25=round(float((np.abs(r / np.median(r) - 1) > 0.25).mean()), 5)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {len(rows)} rows to {out}')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
