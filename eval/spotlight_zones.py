"""EXPLORATORY (not pre-registered): is the map maximum inside the spotlight region, on its border, or elsewhere, and
how far is it from the maximum of the same scene's regular map? Definitions: README.md, "Figure 1 보강", fixed before
this was run. Saved maps only. Region definition and bootstrap draws are those of eval/spotlight_peak.py.

Usage: python -m eval.spotlight_zones   -> results/figure1_zones_images.csv, results/figure1_zones_summary.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eval.spotlight_peak import CATEGORIES, LIGHTS, MACRO, ROOT, RULES, brightness_ratio, thresholds

BANDS = [16, 8, 32]  # map pixels; 16 = main
NEAR = 16
ZONES = ['inside', 'band', 'outside']


def peaks(a):
    return np.argwhere(a == a.max()).astype(float)


def pair_distance(p, q):
    return float(np.sqrt(((p[:, None] - q[None]) ** 2).sum(-1)).min())


def distance_to(p, shape):
    """Distance of every pixel to the nearest point of p."""
    y, x = np.mgrid[:shape[0], :shape[1]]
    return np.sqrt(np.min([(y - a) ** 2 + (x - b) ** 2 for a, b in p], axis=0))


def category_rows(c, maps, data, thr):
    cv2.setNumThreads(1)
    img = data / c / 'test_public/good'
    rows = []
    for f in sorted((maps / c / 'good').glob('*.npy')):
        scene, light = f.stem.split('_', 1)
        if light == 'regular':
            continue
        a, reg = (np.load(p).astype(np.float32) for p in (f, f.with_name(f'{scene}_regular.npy')))
        p, q = peaks(a), peaks(reg)
        far = distance_to(q, a.shape)
        at = reg[p[:, 0].astype(int), p[:, 1].astype(int)]
        row = dict(analysis='탐색 분석', category=c, scene=int(scene), lighting=light, stem=f.stem,
                   false_alarm=int(a.max() >= thr), dist_px=pair_distance(p, q), random_dist_px=float(np.median(far)),
                   near=float(pair_distance(p, q) <= NEAR), random_near=float((far <= NEAR).mean()),
                   reg_percentile=float(np.mean([(reg <= v).mean() for v in at]) * 100))
        if light in LIGHTS:
            region = RULES['main'](brightness_ratio(img / f'{f.stem}.png', img / f'{scene}_regular.png', a.shape))
            row['has_region'] = int(region.any())
            if region.any():
                d = cv2.distanceTransform((~region).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                m = a == a.max()
                row['dist_to_region_px'] = float(d[m].min())
                for n in BANDS:
                    for z, zone in zip(ZONES, (region, ~region & (d <= n), d > n)):
                        row.update({f'{z}_{n}': float(zone[m].mean()), f'area_{z}_{n}': float(zone.mean())})
        rows.append(row)
    return rows


def scene_weights(k, g, boot, seed):  # same draws as eval/spotlight_peak.py
    scenes = np.unique(g.scene)
    draws = np.random.default_rng([seed, k]).integers(0, len(scenes), size=(boot, len(scenes)))
    return np.stack([(draws == j).sum(1) for j in range(len(scenes))], axis=1), scenes


def summarise(df, boot, seed):
    W = {c: scene_weights(k, df[df.category == c], boot, seed) for k, c in enumerate(CATEGORIES)}
    out = []

    def add(name, group, subset, stat, measures):
        """group -> images; stat 'mean' or 'median'; per category, then the 7-category macro."""
        pt, rp, n = {}, {}, {}
        for c in CATEGORIES:
            g = group[group.category == c]
            if len(g) == 0:
                continue
            counts, scenes = W[c]
            w = counts[:, np.searchsorted(scenes, g.scene)]
            n[c], pt[c], rp[c] = len(g), {}, {}
            for m in measures:
                v = g[m].to_numpy(float)
                if stat == 'mean':
                    pt[c][m] = v.mean()
                    with np.errstate(invalid='ignore'):
                        rp[c][m] = (w @ v) / w.sum(1)
                else:
                    pt[c][m] = np.median(v)
                    rp[c][m] = np.array([np.median(np.repeat(v, k)) if k.any() else np.nan for k in w])
        members = [c for c in MACRO if c in pt]
        for scope, cats in [(c, [c]) for c in pt] + [('macro', members)]:
            for m in measures:
                r = np.nanmean([rp[c][m] for c in cats], axis=0) if len(cats) > 1 else rp[cats[0]][m]
                lo, hi = np.nanpercentile(r, [2.5, 97.5])
                out.append(dict(analysis='탐색 분석', bootstrap=f'scene B={boot} seed={seed}', table=name, subset=subset,
                                scope=scope, n_categories=len(cats), n_images=sum(n[c] for c in cats), measure=m,
                                stat=stat, value=np.mean([pt[c][m] for c in cats]), lo=lo, hi=hi))

    sp = df[df.lighting.isin(LIGHTS)]
    subsets = {'all': sp, 'false_alarm': sp[sp.false_alarm == 1], 'no_false_alarm': sp[sp.false_alarm == 0]}
    for s, g in subsets.items():
        z = g[g.has_region == 1].copy()
        cols = []
        for n in BANDS:
            for k in ZONES:
                z[f'diff_{k}_{n}'] = z[f'{k}_{n}'] - z[f'area_{k}_{n}']
                cols += [f'{k}_{n}', f'area_{k}_{n}', f'diff_{k}_{n}']
        add('zones', z, s, 'mean', cols)
        add('distance', g, s, 'median', ['dist_px', 'random_dist_px', 'reg_percentile'])
        add('distance', g, s, 'mean', ['near', 'random_near'])
    g = df[df.lighting.isin(['overexposed', 'underexposed'])]
    add('distance_global', g, 'all', 'median', ['dist_px', 'random_dist_px', 'reg_percentile'])
    add('distance_global', g, 'all', 'mean', ['near', 'random_near'])
    # paired gap spotlight - global exposure (7 categories, same scene draws)
    for m, fn, stat in (('dist_px', np.median, 'median'), ('near', np.mean, 'mean')):
        pt, rp = [], []
        for c in MACRO:
            counts, scenes = W[c]
            v = []
            for d in (sp[sp.category == c], g[g.category == c]):
                w = counts[:, np.searchsorted(scenes, d.scene)]
                x = d[m].to_numpy(float)
                v.append((fn(x), np.array([fn(np.repeat(x, k)) for k in w])))
            pt.append(v[0][0] - v[1][0])
            rp.append(v[0][1] - v[1][1])
        lo, hi = np.percentile(np.mean(rp, axis=0), [2.5, 97.5])
        out.append(dict(analysis='탐색 분석', bootstrap=f'scene B={boot} seed={seed}', table='distance_gap', subset='all',
                        scope='macro', n_categories=len(MACRO), n_images=int(sp.category.isin(MACRO).sum()), measure=m,
                        stat=stat, value=np.mean(pt), lo=lo, hi=hi))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=Path, default=ROOT / '../analysis_lighting/maps/superadd')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    thr = thresholds(pd.read_csv(ROOT / 'results/superadd_image_scores.csv'))
    n = len(CATEGORIES)
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(category_rows, CATEGORIES, [a.maps] * n, [a.data] * n, [thr[c] for c in CATEGORIES]))
    df = pd.DataFrame([r for p in parts for r in p])
    df = df[df.lighting != 'shift_4'].reset_index(drop=True)  # vial only; Figure 1 uses shift_1..3
    old = pd.read_csv(ROOT / 'results/figure1_images.csv')
    chk = old.merge(df, on=['category', 'stem'], suffixes=('_o', ''))
    assert len(chk) == len(old) == 182
    assert (chk.has_region == (chk.area_main > 0)).all() and (chk.false_alarm == chk.false_alarm_o).all()
    z = chk[chk.has_region == 1]
    assert np.allclose(z.inside_16, z.hit_main, atol=1e-4) and np.allclose(z.area_inside_16, z.area_main, atol=1e-4)
    df.to_csv(ROOT / 'results/figure1_zones_images.csv', index=False, float_format='%.6g')
    s = summarise(df, a.boot, a.seed)
    s.to_csv(ROOT / 'results/figure1_zones_summary.csv', index=False, float_format='%.4f')
    print(f'{len(df)} images, {len(s)} summary rows; inside/area agree with figure1_images.csv')


if __name__ == '__main__':
    main()
