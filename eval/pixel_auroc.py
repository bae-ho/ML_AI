"""Pixel-level partial AUROC (max_fpr = 0.05, McClish-standardised, as sklearn / upstream test.py) per lighting.

Same computation as upstream test.py: anomaly maps (float16, evaluation grid), GT = mask (>0.5) resized with
cv2.INTER_LINEAR to the map shape, > 0; pixels of all images of a category pooled. Settings:
  bad_only  : bad images only (paper setting; reproduces AU of results/superadd_test_public_badonly.csv)
  with_good : bad + good images (good pixels are all negatives; reproduces the with-good csv)
Per lighting condition / group the pool is restricted to the images of that condition / group.

Exactness: each category's maps are float16, so every distinct value is a histogram bin; pooled ROC curves
are rebuilt from per-image (positive, negative) histograms, which equals sklearn on the raw pixels
(checked by --check). Bootstrap replicates re-weight the per-image histograms.
CI: percentile bootstrap, image bootstrap for single conditions, scene bootstrap for groups and Δ
(same scheme as eval/baseline_table.py).

Usage: python -m eval.pixel_auroc --maps <split maps dir> [--data superadd/data/mvtec_ad_2] [--boot 1000]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from eval.baseline_table import (CATEGORIES, CONDITIONS, SCOPES, SHIFTS, SINGLE, image_resample, image_strata,
                                 scene_clusters, scene_resample)

ROOT = Path(__file__).resolve().parent.parent
MAX_FPR = 0.05
DELTAS = [('spotlight', 'regular'), ('global_exposure', 'regular'), ('spotlight_excl_sheet_metal', 'regular')]


def load_gt(mask_path, img_path, shape):
    if mask_path is None:
        return np.zeros(shape, bool)
    m = Image.open(mask_path).convert('L')
    size = Image.open(img_path).size
    if m.size != size:
        m = m.resize(size, Image.NEAREST)
    gt = (np.asarray(m, np.float32) / 255 > 0.5).astype(np.uint8)
    return cv2.resize(gt, shape[::-1], interpolation=cv2.INTER_LINEAR) > 0


def category_hists(maps_dir, data_dir, category):
    files, gts, maps = [], [], []
    for label in ['good', 'bad']:
        for f in sorted((maps_dir / category / label).glob('*.npy')):
            a = np.load(f)
            img = data_dir / category / 'test_public' / label / f'{f.stem}.png'
            mask = data_dir / category / 'test_public' / 'ground_truth' / 'bad' / f'{f.stem}_mask.png'
            gts.append(load_gt(mask if label == 'bad' else None, img, a.shape))
            maps.append(a)
            scene, lighting = f.stem.split('_', 1)
            files.append(dict(label=label, scene=int(scene), lighting=lighting))
    uniq = np.unique(np.concatenate([m.ravel() for m in maps]))
    U = len(uniq)
    pos = np.zeros((len(maps), U), np.float64)
    neg = np.zeros((len(maps), U), np.float64)
    for i, (a, g) in enumerate(zip(maps, gts)):
        code = np.searchsorted(uniq, a.ravel())
        gv = g.ravel()
        pos[i] = np.bincount(code[gv], minlength=U)
        neg[i] = np.bincount(code[~gv], minlength=U)
    return pd.DataFrame(files), pos, neg, maps, gts


def pauroc(p, n):
    """Standardised partial AUROC from pooled histograms p, n (ascending score bins), as sklearn."""
    P, N = p.sum(), n.sum()
    if P == 0 or N == 0:
        return np.nan
    tpr = np.concatenate([[0], np.cumsum(p[::-1]) / P])
    fpr = np.concatenate([[0], np.cumsum(n[::-1]) / N])
    stop = np.searchsorted(fpr, MAX_FPR, 'right')
    x0, x1, y0, y1 = fpr[stop - 1], fpr[stop], tpr[stop - 1], tpr[stop]
    t_end = y0 + (y1 - y0) * (MAX_FPR - x0) / (x1 - x0) if x1 > x0 else y1
    xs = np.append(fpr[:stop], MAX_FPR)
    ys = np.append(tpr[:stop], t_end)
    area = np.trapezoid(ys, xs)
    lo, hi = 0.5 * MAX_FPR ** 2, MAX_FPR
    return 0.5 * (1 + (area - lo) / (hi - lo))


def metrics(info, pos, neg, w, category):
    """{(setting, condition): pAUROC} for per-image weights w (bootstrap counts)."""
    out = {}
    light, bad = info.lighting.to_numpy(), (info.label == 'bad').to_numpy()
    for setting, keep in [('bad_only', bad), ('with_good', np.ones_like(bad))]:
        for cond, (lights, excluded) in CONDITIONS.items():
            if category in excluded:
                continue
            m = np.isin(light, lights) & keep
            if not np.any(m & bad):
                continue
            ww = w * m
            out[(setting, cond)] = pauroc(ww @ pos, ww @ neg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/pixel_auroc_by_lighting')
    ap.add_argument('--categories', nargs='*', default=CATEGORIES)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--check', action='store_true', help='compare all-lighting values with sklearn on raw pixels')
    args = ap.parse_args()

    point, boot = {}, {}
    for ci, c in enumerate(args.categories):
        info, pos, neg, maps, gts = category_hists(args.maps, args.data, c)
        n = len(info)
        point[c] = metrics(info, pos, neg, np.ones(n), c)
        if args.check:
            from sklearn.metrics import roc_auc_score
            b = (info.label == 'bad').to_numpy()
            for setting, keep in [('bad_only', b), ('with_good', np.ones(n, bool))]:
                idx = np.flatnonzero(keep)
                sk = roc_auc_score(np.concatenate([gts[i].ravel() for i in idx]),
                                   np.concatenate([maps[i].ravel() for i in idx]), max_fpr=MAX_FPR)
                print(f'check {c} {setting}: hist {point[c][(setting, "all_lighting")]:.6f} sklearn {sk:.6f}', flush=True)
        del maps, gts
        light, bad, scene = info.lighting.to_numpy(), (info.label == 'bad').to_numpy(), info.scene.to_numpy()
        boot[c] = {}
        for unit_id, unit in enumerate(['image', 'scene']):
            rng = np.random.default_rng([args.seed, 11, unit_id, ci])
            groups = image_strata(light, bad) if unit == 'image' else scene_clusters(scene, bad)
            reps = []
            for _ in range(args.boot):
                idx = image_resample(rng, groups) if unit == 'image' else scene_resample(rng, groups)
                reps.append(metrics(info, pos, neg, np.bincount(idx, minlength=n).astype(float), c))
            boot[c][unit] = {k: np.array([r.get(k, np.nan) for r in reps]) for k in point[c]}
        print(c, 'done', {k: round(v * 100, 2) for k, v in point[c].items() if k[1] in ('regular', 'spotlight', 'all_lighting')}, flush=True)

    rows = []
    for scope, cats in list(SCOPES.items()) + [(c, [c]) for c in CATEGORIES]:
        cats = [c for c in cats if c in point]
        for setting in ['bad_only', 'with_good']:
            for cond in list(CONDITIONS) + [f'{a} - {b}' for a, b in DELTAS]:
                if ' - ' in cond:
                    a, b = cond.split(' - ')
                    cs = [c for c in cats if (setting, a) in point[c] and (setting, b) in point[c]]
                    if not cs:
                        continue
                    pt = np.mean([point[c][(setting, a)] - point[c][(setting, b)] for c in cs])
                    bt = np.mean([boot[c]['scene'][(setting, a)] - boot[c]['scene'][(setting, b)] for c in cs], axis=0)
                    unit = 'scene'
                else:
                    cs = [c for c in cats if (setting, cond) in point[c]]
                    if not cs:
                        continue
                    unit = 'image' if cond in SINGLE else 'scene'
                    pt = np.mean([point[c][(setting, cond)] for c in cs])
                    bt = np.mean([boot[c][unit][(setting, cond)] for c in cs], axis=0)
                lo, hi = np.nanpercentile(bt, [2.5, 97.5])
                rows.append(dict(scope=scope, setting=setting, condition=cond, n_categories=len(cs), ci_unit=unit,
                                 pauroc=pt, lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    t.insert(0, 'bootstrap', f'B={args.boot} seed={args.seed}')
    t.to_csv(args.out.with_suffix('.csv'), index=False, float_format='%.4f')
    args.out.with_suffix('.md').write_text(to_md(t, args))
    print(f'wrote {args.out}.csv / .md')


LABEL = {'global_exposure': '전역 노출 그룹', 'spotlight': '국소 조명 그룹 †', 'spotlight_excl_sheet_metal': '국소 조명 그룹, sheet_metal 제외',
         'spotlight_excl_can': '(참고) 국소 조명 그룹, can 제외', 'all_lighting': '전체 조명'}


def to_md(t, args):
    def sec(scope):
        s = t[t.scope == scope]
        conds = [c for c in s.condition.unique()]
        out = ['| 조건 | bad-only AUROC₀.₀₅ (%) | 정상 포함 AUROC₀.₀₅ (%) | CI 단위 |', '|---|---:|---:|---|']
        for cond in conds:
            cells = []
            for setting in ['bad_only', 'with_good']:
                r = s[(s.setting == setting) & (s.condition == cond)]
                if r.empty:
                    cells.append('–')
                    continue
                r = r.iloc[0]
                sg = '+' if ' - ' in cond else ''
                cells.append(f'{r.pauroc*100:{sg}.2f} [{r.lo*100:{sg}.2f}, {r.hi*100:{sg}.2f}]')
            unit = s[s.condition == cond].iloc[0].ci_unit
            out.append(f'| {LABEL.get(cond, cond)} | ' + ' | '.join(cells) + f' | {unit} |')
        return '\n'.join(out) + '\n'
    md = ['# 조명 조건별 픽셀 AUROC₀.₀₅ (SuperADD 기준선, test_public)\n',
          '원본 test.py와 같은 계산(범주별 픽셀 풀링, sklearn roc_auc_score max_fpr=0.05의 McClish 표준화 값). '
          f'괄호는 95% 부트스트랩 CI (B={args.boot}, seed={args.seed}); 단일 조명은 이미지, 그룹과 Δ는 scene 재표집. '
          '"전체 조명" 행이 원본 test.py 출력(bad-only 83.93 / 정상 포함 84.53, 8개 범주)과 같아야 한다. '
          '† sheet_metal의 shift는 두 번째 링 조명.\n',
          '## 주 수치: 7개 범주 macro (vial 제외)\n', sec('macro_excl_vial'),
          '\n## 부록: 8개 범주 macro\n', sec('macro_all'), '\n## 부록: 범주별\n']
    for c in CATEGORIES:
        if c in t.scope.values:
            md += [f'\n### {c}\n', sec(c)]
    return '\n'.join(md)


if __name__ == '__main__':
    main()
