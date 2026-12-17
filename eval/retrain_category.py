"""Evaluate one category of a retrained model (A v1 or the global-brightness control) vs the baseline.

Same metrics, paired scene bootstrap and seeds as eval/partial_av1.py, one category at a time, so it can run as
soon as a category is finished (scripts/retrain_sequential.sh). Single categories give a direction only; the
pre-registered verdict uses eval/compare.py + eval/verdict.py on all categories.
Rows are added to (or replaced in) results/retrain_by_category.csv / .md.

Usage: python -m eval.retrain_category --method spotlightaug --maps superadd/outputs/maps_spotlightaug --category rice
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval.baseline_table import scene_clusters, scene_resample
from eval.partial_av1 import ROOT, load, summary

CATS = ['can', 'fruit_jelly', 'sheet_metal', 'vial', 'wallplugs', 'rice', 'fabric', 'walnuts']  # index = bootstrap seed
METHODS = {'spotlightaug': 'A v1 (스포트라이트 증강)', 'globalaug': '대조군 2 (전역 밝기 증강)'}
COLS = [('fpr_r95/regular', 'regular ΔFPR@R95 (%p)'), ('fpr_r95/spotlight', '국소 조명 ΔFPR@R95 (%p)'),
        ('auroc/spotlight', '국소 조명 ΔAUROC (%p)'), ('segf1_badonly/regular', 'regular ΔSegF1 bad-only (pt)')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=list(METHODS), required=True)
    ap.add_argument('--maps', type=Path, required=True)
    ap.add_argument('--category', choices=CATS, required=True)
    ap.add_argument('--base', type=Path, default=ROOT.parent / 'analysis_lighting/maps/superadd')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/retrain_by_category')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    a = ap.parse_args()
    base, new = load(a.base, a.data, a.category), load(a.maps, a.data, a.category)
    assert (base.stem.values == new.stem.values).all() and (base.label.values == new.label.values).all()
    pb, pn = summary(base), summary(new)
    cl = scene_clusters(base.scene.to_numpy(), (base.label == 'bad').to_numpy())
    rng = np.random.default_rng([a.seed, 31, CATS.index(a.category)])
    reps = []
    for _ in range(a.boot):
        idx = scene_resample(rng, cl)
        sb, sn = summary(base.iloc[idx].reset_index(drop=True)), summary(new.iloc[idx].reset_index(drop=True))
        reps.append({k: sn[k] - sb[k] for k in pb if k in sb and k in sn})
    rows = []
    for k in pb:
        lo, hi = np.percentile([r[k] for r in reps if k in r], [2.5, 97.5])
        rows.append(dict(method=a.method, category=a.category, metric=k, baseline=pb[k], value=pn[k],
                         delta=pn[k] - pb[k], lo=lo, hi=hi))
    t, f = pd.DataFrame(rows), a.out.with_suffix('.csv')
    if f.exists():
        old = pd.read_csv(f)
        t = pd.concat([old[~((old.method == a.method) & (old.category == a.category))], t], ignore_index=True)
    t.to_csv(f, index=False, float_format='%.4f')
    md = ['# 재학습 모델: 범주별 기준선 대비 Δ\n',
          f'괄호는 paired scene 부트스트랩 95% CI (B={a.boot}, seed={a.seed}). 범주별 수치는 방향만 보여 주며, '
          '사전 등록한 판정은 verdict_table.md(7개 범주 macro)에서 한다.\n']
    for m, label in METHODS.items():
        d = t[t.method == m]
        if d.empty:
            continue
        md += [f'\n## {label}\n', '| 범주 | ' + ' | '.join(c for _, c in COLS) + ' |', '|---|' + '---:|' * len(COLS)]
        for c in [c for c in CATS if (d.category == c).any()]:
            r = d[d.category == c].set_index('metric')
            cells = [f'{r.delta[k] * 100:+.1f} [{r.lo[k] * 100:+.1f}, {r.hi[k] * 100:+.1f}]' if k in r.index else '–'
                     for k, _ in COLS]
            md.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    a.out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    print(t[(t.method == a.method) & (t.category == a.category)].to_string(index=False))


if __name__ == '__main__':
    main()
