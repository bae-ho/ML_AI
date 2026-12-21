"""EXPLORATORY (not pre-registered): is the anomaly-map maximum inside the spotlight region?

Good test_public images under shift_1..3, saved SuperADD maps only (no training, no inference).
All definitions were fixed in README.md ("탐색 분석: 최댓값 위치와 스포트라이트 영역") before this was run.

  region    R = blur(I_shift) / max(blur(I_regular), 10) >= 1.25, same scene, blur as in
            scripts/lighting_nonuniformity.py, R interpolated to the map grid
  hit       share of the maximum pixels (ties in float16 maps) that lie in the region
  area      share of map pixels in the region = expected hit rate of a uniformly random position
  reg_hit   the same, for the maximum of the same scene's *regular* map (location reference)
  false alarm  image score >= the category's FPR@R95 threshold
CI: percentile bootstrap over scenes within category (B=2000, seed 20261208), thresholds held fixed.

Usage: python -m eval.spotlight_peak [--maps ../analysis_lighting/maps/superadd] [--data superadd/data/mvtec_ad_2]
Writes results/figure1_images.csv and results/figure1_summary.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eval.baseline_table import CATEGORIES
from eval.metrics import threshold_at_recall

ROOT = Path(__file__).resolve().parent.parent
LIGHTS = ['shift_1', 'shift_2', 'shift_3']
MACRO = [c for c in CATEGORIES if c != 'vial']
FLOOR = 10.0
# name -> region rule on the brightness ratio; 'main' is the analysis, the others are sensitivity checks
RULES = {
    'main': lambda r: r >= 1.25,
    'ge1.1': lambda r: r >= 1.1,
    'ge1.5': lambda r: r >= 1.5,
    'two_sided': lambda r: (r >= 1.25) | (r <= 0.8),
}
SUBSETS = ['all', 'false_alarm', 'no_false_alarm']
MEASURES = ['hit', 'area', 'reg_hit', 'diff', 'diff_reg']  # diff = hit - area, diff_reg = hit - reg_hit
TAG = '탐색 분석 (exploratory, not pre-registered)'


def blurred(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert img is not None, path
    img = cv2.resize(img.astype(np.float32), None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (0, 0), 8)


def brightness_ratio(shift_path, regular_path, shape):
    """Blurred brightness ratio shift / regular on the anomaly-map grid (h, w)."""
    r = blurred(shift_path) / np.maximum(blurred(regular_path), FLOOR)
    return cv2.resize(r, shape[::-1], interpolation=cv2.INTER_LINEAR)


def thresholds(scores):
    return {c: threshold_at_recall(g[g.label == 'bad'].score.to_numpy(float), 0.95)
            for c, g in scores.groupby('category')}


def category_rows(c, maps, data):
    cv2.setNumThreads(1)  # one process per category
    scores = pd.read_csv(ROOT / 'results/superadd_image_scores.csv')
    thr = thresholds(scores)
    table = scores[scores.label == 'good'].set_index(['category', 'stem']).score
    rows = []
    img_dir = data / c / 'test_public/good'
    for f in sorted((maps / c / 'good').glob('*.npy')):
        scene, light = f.stem.split('_', 1)
        if light not in LIGHTS:
            continue
        a = np.load(f)
        reg = np.load(f.with_name(f'{scene}_regular.npy'))
        assert a.shape == reg.shape and np.isfinite(a).all()
        score = float(a.max())
        assert abs(score - table[c, f.stem]) < 1e-6, f'{f}: map does not match the score table'
        peak, reg_peak = a == a.max(), reg == reg.max()
        y, x = np.argwhere(peak)[0]
        ratio = brightness_ratio(img_dir / f'{f.stem}.png', img_dir / f'{scene}_regular.png', a.shape)
        row = dict(analysis='탐색 분석', category=c, scene=int(scene), lighting=light, stem=f.stem, score=score,
                   threshold=thr[c], false_alarm=int(score >= thr[c]), peak_y=y, peak_x=x,
                   n_peak_pixels=int(peak.sum()), map_h=a.shape[0], map_w=a.shape[1],
                   ratio_at_peak=float(ratio[y, x]))
        for name, rule in RULES.items():
            m = rule(ratio)
            row.update({f'hit_{name}': float(m[peak].mean()), f'area_{name}': float(m.mean()),
                        f'reg_hit_{name}': float(m[reg_peak].mean())})
        rows.append(row)
    return rows


def image_rows(maps, data, workers):
    with ProcessPoolExecutor(workers) as ex:
        parts = ex.map(category_rows, CATEGORIES, [maps] * len(CATEGORIES), [data] * len(CATEGORIES))
        return pd.DataFrame([r for part in parts for r in part])


def summarise(df, boot, seed):
    cats = {c: g for c, g in df.groupby('category')}
    # scene resampling weights, shared by all rules and subsets so that differences are paired
    weights = {}
    for k, c in enumerate(CATEGORIES):
        rng = np.random.default_rng([seed, k])
        scenes = np.unique(cats[c].scene)
        draws = rng.integers(0, len(scenes), size=(boot, len(scenes)))
        counts = np.stack([(draws == j).sum(1) for j in range(len(scenes))], axis=1)
        weights[c] = counts[:, np.searchsorted(scenes, cats[c].scene)]  # (B, images)
    out = []
    for rule in RULES:
        for subset in SUBSETS:
            point, reps, n = {}, {}, {}
            for c in CATEGORIES:
                g = cats[c]
                sel = {'all': np.ones(len(g), bool), 'false_alarm': g.false_alarm.to_numpy() == 1,
                       'no_false_alarm': g.false_alarm.to_numpy() == 0}[subset]
                n[c] = int(sel.sum())
                if n[c] == 0:
                    continue
                v = {m: g[f'{m}_{rule}'].to_numpy() for m in ('hit', 'area', 'reg_hit')}
                v['diff'], v['diff_reg'] = v['hit'] - v['area'], v['hit'] - v['reg_hit']
                w = weights[c] * sel
                point[c] = {m: v[m][sel].mean() for m in MEASURES}
                with np.errstate(invalid='ignore'):  # replicate without any image of the subset -> nan
                    reps[c] = {m: (w @ v[m]) / w.sum(1) for m in MEASURES}

            def add(scope, members, pt, rp):
                row = dict(analysis='탐색 분석', rule=rule, subset=subset, scope=scope, n_categories=len(members),
                           categories=' '.join(members), n_images=sum(n[c] for c in members))
                for m in MEASURES:
                    lo, hi = np.nanpercentile(rp[m], [2.5, 97.5])
                    row.update({m: pt[m], f'{m}_lo': lo, f'{m}_hi': hi})
                out.append(row)

            for c in point:
                add(c, [c], point[c], reps[c])
            members = [c for c in MACRO if c in point]
            add('macro7', members, {m: np.mean([point[c][m] for c in members]) for m in MEASURES},
                {m: np.nanmean([reps[c][m] for c in members], axis=0) for m in MEASURES})
    s = pd.DataFrame(out)
    s.insert(1, 'bootstrap', f'scene B={boot} seed={seed}')
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=Path, default=ROOT / '../analysis_lighting/maps/superadd')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    df = image_rows(args.maps, args.data, args.workers)
    df.to_csv(ROOT / 'results/figure1_images.csv', index=False, float_format='%.6g')
    s = summarise(df, args.boot, args.seed)
    s.to_csv(ROOT / 'results/figure1_summary.csv', index=False, float_format='%.4f')
    print(f'{TAG}: {len(df)} images, {len(s)} summary rows')


if __name__ == '__main__':
    main()
