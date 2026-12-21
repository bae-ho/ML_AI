"""EXPLORATORY (review response): image scores = mean of the top 0.1 % / 1 % pixels of the saved anomaly maps.

Definition fixed in README.md ("탐색 분석(리뷰 대응)") before this was run: mean of the ceil(p*N) largest pixels of the
float16 map, no normalisation. The maximum is recomputed and must equal results/superadd_image_scores.csv.

Usage: python -m eval.topk_scores [--maps ../analysis_lighting/maps/superadd]   -> results/topk_image_scores.csv
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FRACTIONS = {'top0.1pct': 0.001, 'top1pct': 0.01}


def scores(path):
    a = np.load(path).astype(np.float64).ravel()
    out = {'max': a.max(), 'n_pixels': a.size}
    for name, p in FRACTIONS.items():
        k = math.ceil(p * a.size)
        out[name] = np.partition(a, a.size - k)[a.size - k:].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=Path, default=ROOT / '../analysis_lighting/maps/superadd')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / 'results/superadd_image_scores.csv')
    files = [a.maps / r.category / r.label / f'{r.stem}.npy' for r in df.itertuples()]
    with ProcessPoolExecutor(a.workers) as ex:
        s = pd.DataFrame(ex.map(scores, files, chunksize=8))
    assert np.array_equal(s['max'].to_numpy(), df.score.to_numpy()), 'maps do not match the score table'
    out = pd.concat([df.drop(columns='score'), s], axis=1)
    out.to_csv(ROOT / 'results/topk_image_scores.csv', index=False)
    print(f'{len(out)} images, maxima equal superadd_image_scores.csv')


if __name__ == '__main__':
    main()
