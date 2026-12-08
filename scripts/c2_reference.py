"""C-2 step 0: per-category lighting reference from TRAIN good images (regular lighting only).

Saves <out>/<category>.npz with mu (mean low-pass log luminance) and q (per-pixel 95th percentile of
|L - mu|) on the evaluation grid (input // 4). CPU only, no model needed.

Usage: python scripts/c2_reference.py --data superadd/data/mvtec_ad_2 --out superadd/outputs/c2/reference [category ...]
"""
import argparse
from pathlib import Path

import numpy as np

from industrial.illumination import REF_PERCENTILE, log_lowpass, read_rgb01

CATEGORIES = ['can', 'fabric', 'fruit_jelly', 'rice', 'sheet_metal', 'vial', 'wallplugs', 'walnuts']
DOWNSCALE = 4  # config evaluation_downscale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('categories', nargs='*')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for category in args.categories or CATEGORIES:
        paths = sorted((args.data / category / 'train' / 'good').glob('*.png'))
        Ls = []
        for p in paths:
            rgb = read_rgb01(p)
            Ls.append(log_lowpass(rgb, (rgb.shape[0] // DOWNSCALE, rgb.shape[1] // DOWNSCALE)))
        Ls = np.stack(Ls)
        mu = Ls.mean(axis=0)
        q = np.percentile(np.abs(Ls - mu), REF_PERCENTILE, axis=0)
        np.savez(args.out / f'{category}.npz', mu=mu.astype(np.float32), q=q.astype(np.float32), n=len(paths))
        print(f'{category}: {len(paths)} train images, grid {mu.shape}', flush=True)


if __name__ == '__main__':
    main()
