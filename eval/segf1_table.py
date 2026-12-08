"""Pixel SegF1 per lighting condition (guardrail metric), same layout as eval/baseline_table.py.

SegF1 is computed exactly as upstream test.py (see eval/pixel_counts.py): per category, pixels of all
selected images are pooled on the 1/4 evaluation grid and F1 = 2TP / (2TP + FP + FN) of the binary map.
- segf1_badonly : bad images only = paper setting (evaluate_good_images=false); guardrail reference.
- segf1_withgood: bad + good images (evaluate_good_images=true); false-positive pixels on good images count.
Macro over categories; main figure = 7-category macro without vial, vial own row, 8-category in appendix.
CIs: percentile bootstrap (same B/seed/units as baseline_table: image-level within a lighting cell,
scene-cluster for groups and differences).

Usage: python -m eval.segf1_table [--counts results/superadd_pixel_counts.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval.baseline_table import (CATEGORIES, CONDITIONS, DELTAS, REPORT, ROOT, SCOPES, SINGLE, ci_unit, cond_label,
                                 image_resample, image_strata, scene_clusters, scene_resample)

METRICS = ['segf1_badonly', 'segf1_withgood']


def f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else np.nan


def category_metrics(category, tp, fp, fn, bad, light):
    out = {}
    for cond, (lights, excluded) in CONDITIONS.items():
        if category in excluded:
            continue
        sel = np.isin(light, lights)
        if not sel.any():
            continue
        b = sel & bad
        out[cond] = {'n_good': int((sel & ~bad).sum()), 'n_bad': int(b.sum()),
                     'segf1_badonly': f1(tp[b].sum(), fp[b].sum(), fn[b].sum()),
                     'segf1_withgood': f1(tp[sel].sum(), fp[sel].sum(), fn[sel].sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--counts', type=Path, default=ROOT / 'results/superadd_pixel_counts.csv')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/segf1_table')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    args = ap.parse_args()

    df = pd.read_csv(args.counts)
    data = {c: (g.tp.to_numpy(np.int64), g.fp.to_numpy(np.int64), g.fn.to_numpy(np.int64),
                (g.label == 'bad').to_numpy(), g.lighting.to_numpy(str), g.scene.to_numpy(int))
            for c, g in df.groupby('category')}
    point = {c: category_metrics(c, *d[:5]) for c, d in data.items()}

    boot = {}
    for unit_id, unit in enumerate(['image', 'scene']):
        boot[unit] = {}
        for cat_id, c in enumerate(CATEGORIES):
            tp, fp, fn, bad, light, scene = data[c]
            rng = np.random.default_rng([args.seed, unit_id, cat_id])
            groups = image_strata(light, bad) if unit == 'image' else scene_clusters(scene, bad)
            reps = []
            for _ in range(args.boot):
                idx = image_resample(rng, groups) if unit == 'image' else scene_resample(rng, groups)
                reps.append(category_metrics(c, tp[idx], fp[idx], fn[idx], bad[idx], light[idx]))
            boot[unit][c] = {cond: {m: np.array([r[cond][m] for r in reps]) for m in METRICS} for cond in point[c]}

    rows = []

    def add_row(scope, cond, cats, pt, bv, n_good, n_bad, kind='condition'):
        row = dict(kind=kind, report=REPORT.get(scope, 'category'), scope=scope, condition=cond,
                   n_categories=len(cats), categories=' '.join(cats), n_good=n_good, n_bad=n_bad,
                   ci_unit=ci_unit(cond) if kind == 'condition' else 'scene')
        for m in METRICS:
            lo, hi = np.nanpercentile(bv[m], [2.5, 97.5])
            row.update({m: pt[m], f'{m}_lo': float(lo), f'{m}_hi': float(hi)})
        rows.append(row)

    for cond in CONDITIONS:
        unit = ci_unit(cond)
        for c in CATEGORIES:
            if cond in point[c]:
                p = point[c][cond]
                add_row(c, cond, [c], p, boot[unit][c][cond], p['n_good'], p['n_bad'])
        for scope, scope_cats in SCOPES.items():
            cats = [c for c in scope_cats if cond in point[c]]
            if not cats:
                continue
            pt = {m: float(np.mean([point[c][cond][m] for c in cats])) for m in METRICS}
            bv = {m: np.mean([boot[unit][c][cond][m] for c in cats], axis=0) for m in METRICS}
            add_row(scope, cond, cats, pt, bv, sum(point[c][cond]['n_good'] for c in cats),
                    sum(point[c][cond]['n_bad'] for c in cats))

    for a, b in DELTAS:
        name = f'{a} - {b}'
        per_cat = {}
        for c in CATEGORIES:
            if a in point[c] and b in point[c]:
                pt = {m: point[c][a][m] - point[c][b][m] for m in METRICS}
                bv = {m: boot['scene'][c][a][m] - boot['scene'][c][b][m] for m in METRICS}
                per_cat[c] = (pt, bv)
                add_row(c, name, [c], pt, bv, point[c][a]['n_good'], point[c][a]['n_bad'], kind='delta')
        for scope, scope_cats in SCOPES.items():
            cats = [c for c in scope_cats if c in per_cat]
            if not cats:
                continue
            pt = {m: float(np.mean([per_cat[c][0][m] for c in cats])) for m in METRICS}
            bv = {m: np.mean([per_cat[c][1][m] for c in cats], axis=0) for m in METRICS}
            add_row(scope, name, cats, pt, bv, sum(point[c][a]['n_good'] for c in cats),
                    sum(point[c][a]['n_bad'] for c in cats), kind='delta')

    table = pd.DataFrame(rows)
    table.insert(0, 'bootstrap', f'B={args.boot} seed={args.seed}')
    table.to_csv(args.out.with_suffix('.csv'), index=False, float_format='%.4f')
    args.out.with_suffix('.md').write_text(to_markdown(table, args))
    print(f'wrote {args.out}.csv / .md ({len(table)} rows)')


def fmt(row, m, signed=False):
    v, lo, hi = (getattr(row, k) * 100 for k in (m, f'{m}_lo', f'{m}_hi'))
    s = '+' if signed else ''
    return f'{v:{s}.2f} [{lo:{s}.2f}, {hi:{s}.2f}]'


def section(table, scope, kind='condition'):
    t = table[(table.scope == scope) & (table.kind == kind)]
    signed = kind == 'delta'
    if signed:
        head = ('| 비교 | 범주 수 | n 정상/불량 (앞 조건) | **ΔSegF1 bad-only (pt)** | ΔSegF1 정상 포함 (pt) | CI 단위 |\n'
                '|---|---:|---:|---:|---:|---|\n')
    else:
        head = ('| 조건 | 범주 수 | n 정상/불량 | **SegF1 bad-only (%)** | SegF1 정상 포함 (%) | CI 단위 |\n'
                '|---|---:|---:|---:|---:|---|\n')
    body = ''.join(
        f"| {cond_label(r) if not signed else r.condition} | {r.n_categories} | {r.n_good}/{r.n_bad} | "
        f"**{fmt(r, 'segf1_badonly', signed)}** | {fmt(r, 'segf1_withgood', signed)} | {r.ci_unit} |\n"
        for r in t.itertuples())
    return head + body


def to_markdown(table, args):
    reg = table[(table.scope == 'macro_excl_vial') & (table.condition == 'regular') & (table.kind == 'condition')].iloc[0]
    md = ['# SuperADD 기준선: 조명 조건별 픽셀 SegF1 (보호지표, MVTec AD 2 test_public)\n',
          '원본 test.py와 같은 방법: 범주별로 1/4 평가 그리드의 이진 맵 픽셀을 모아 F1 = 2TP/(2TP+FP+FN). '
          '**bad-only = 논문 설정**(evaluate_good_images=false, 보호지표 기준), 정상 포함 = 정상 이미지의 오탐 픽셀까지 포함. '
          '전체 수치는 범주별 값의 macro 평균이며, 주 수치는 vial을 뺀 7개 범주 macro(vial은 별도 행, 8개 범주는 부록). '
          f'괄호는 95% 부트스트랩 CI (B={args.boot}, seed={args.seed}; image = (범주, 조명, 라벨) 안에서 이미지 재표집, '
          'scene = (범주, 라벨) 안에서 scene 재표집). † sheet_metal의 shift는 두 번째 링 조명. '
          '‡ can은 모든 조건에서 SegF1 0 (기준선이 동작하지 않음).\n',
          f'**보호지표 기준값: regular 조명 SegF1 (bad-only, 7개 범주 macro) = {reg.segf1_badonly * 100:.2f}** '
          f'(정상 포함 {reg.segf1_withgood * 100:.2f}). 목표: 이 값의 하락을 1pt 이내로 유지.\n',
          '## 주 수치: 7개 범주 macro (vial 제외)\n', section(table, 'macro_excl_vial'),
          '\n## vial (별도 행)\n', section(table, 'vial'),
          '\n## 조명 간 비교 (Δ, scene 부트스트랩)\n', '### 주 수치: 7개 범주 macro (vial 제외)\n',
          section(table, 'macro_excl_vial', 'delta'), '\n### vial\n', section(table, 'vial', 'delta'),
          '\n## 부록 A. 8개 범주 macro (vial 포함)\n', section(table, 'macro_all'),
          '\n### 조명 간 비교 (Δ), 8개 범주 macro\n', section(table, 'macro_all', 'delta'),
          '\n## 부록 B. 범주별 표\n']
    for c in CATEGORIES:
        if c == 'vial':
            continue
        md += [f'\n### {c}\n', section(table, c), '\n', section(table, c, 'delta')]
    return '\n'.join(md)


if __name__ == '__main__':
    main()
