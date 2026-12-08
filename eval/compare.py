"""Paired comparison of a method against the baseline on the same test images.

For every bootstrap replicate the *same* resampled image set is scored with both the baseline and the
method, so the CI is for the paired difference Δ = method - baseline. Protocol, units, seeds, scopes
and layout are those of eval/baseline_table.py (FPR@R95 primary, threshold per category from all bad
images; 7-category macro without vial = main, vial own row, 8-category macro = appendix) and
eval/segf1_table.py (pixel SegF1, guardrail = regular SegF1 bad-only).

If the method does not change the binary maps (score-only methods), pass no --method-counts: the
baseline pixel counts are used and ΔSegF1 = 0 by construction.

Usage:
  python -m eval.compare --name control_norm --method-scores results/control_norm_image_scores.csv \
      [--method-counts results/<method>_pixel_counts.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval import baseline_table as bt
from eval import segf1_table as st

KEY = ['category', 'label', 'scene', 'lighting']
SCORE_M = ['fpr_r95', 'fpr_r90', 'auroc']
SEG_M = ['segf1_badonly', 'segf1_withgood']
ALL_M = SCORE_M + SEG_M


def load(scores_base, scores_method, counts_base, counts_method):
    s = pd.read_csv(scores_base).merge(pd.read_csv(scores_method)[KEY + ['score']], on=KEY, suffixes=('', '_m'))
    c = pd.read_csv(counts_base).merge(pd.read_csv(counts_method)[KEY + ['tp', 'fp', 'fn']], on=KEY, suffixes=('', '_m'))
    df = s.merge(c[KEY + ['tp', 'fp', 'fn', 'tp_m', 'fp_m', 'fn_m']], on=KEY)
    assert len(df) == len(s) == len(c) == 1084, (len(df), len(s), len(c))
    return df


def both_metrics(cat, d, idx):
    """{'base'|'method': {condition: {metric: value}}} on the image subset idx."""
    out = {}
    for who, suf in [('base', ''), ('method', '_m')]:
        sc = bt.category_metrics(cat, d['score' + suf][idx], d['bad'][idx], d['light'][idx])
        sg = st.category_metrics(cat, d['tp' + suf][idx], d['fp' + suf][idx], d['fn' + suf][idx], d['bad'][idx],
                                 d['light'][idx])
        out[who] = {cond: {**{m: sc[cond][m] for m in SCORE_M}, **{m: sg[cond][m] for m in SEG_M},
                           'n_good': sc[cond]['n_good'], 'n_bad': sc[cond]['n_bad']} for cond in sc}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--label', default=None, help='human-readable method name for the markdown')
    ap.add_argument('--method-scores', type=Path, required=True)
    ap.add_argument('--method-counts', type=Path, default=None)
    ap.add_argument('--base-scores', type=Path, default=bt.ROOT / 'results/superadd_image_scores.csv')
    ap.add_argument('--base-counts', type=Path, default=bt.ROOT / 'results/superadd_pixel_counts.csv')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    args = ap.parse_args()
    df = load(args.base_scores, args.method_scores, args.base_counts, args.method_counts or args.base_counts)

    data = {}
    for c, g in df.groupby('category'):
        data[c] = {'score': g.score.to_numpy(float), 'score_m': g.score_m.to_numpy(float),
                   'bad': (g.label == 'bad').to_numpy(), 'light': g.lighting.to_numpy(str),
                   'scene': g.scene.to_numpy(int)}
        for k in ['tp', 'fp', 'fn', 'tp_m', 'fp_m', 'fn_m']:
            data[c][k] = g[k].to_numpy(np.int64)

    point = {c: both_metrics(c, d, np.arange(len(d['bad']))) for c, d in data.items()}
    boot = {}  # boot[unit][cat][who][cond][metric] -> array
    for unit_id, unit in enumerate(['image', 'scene']):
        boot[unit] = {}
        for cat_id, c in enumerate(bt.CATEGORIES):
            d = data[c]
            rng = np.random.default_rng([args.seed, unit_id, cat_id])
            groups = bt.image_strata(d['light'], d['bad']) if unit == 'image' else bt.scene_clusters(d['scene'], d['bad'])
            reps = []
            for _ in range(args.boot):
                idx = bt.image_resample(rng, groups) if unit == 'image' else bt.scene_resample(rng, groups)
                reps.append(both_metrics(c, d, idx))
            boot[unit][c] = {who: {cond: {m: np.array([r[who][cond][m] for r in reps]) for m in ALL_M}
                                   for cond in point[c][who]} for who in ('base', 'method')}

    rows = []
    for cond in bt.CONDITIONS:
        unit = bt.ci_unit(cond)
        scopes = [(c, [c]) for c in bt.CATEGORIES] + list(bt.SCOPES.items())
        for scope, scope_cats in scopes:
            cats = [c for c in scope_cats if cond in point[c]['base']]
            if not cats:
                continue
            row = dict(method=args.name, report=bt.REPORT.get(scope, 'category'), scope=scope, condition=cond,
                       n_categories=len(cats), categories=' '.join(cats),
                       n_good=sum(point[c]['base'][cond]['n_good'] for c in cats),
                       n_bad=sum(point[c]['base'][cond]['n_bad'] for c in cats), ci_unit=unit)
            for m in ALL_M:
                b = float(np.mean([point[c]['base'][cond][m] for c in cats]))
                v = float(np.mean([point[c]['method'][cond][m] for c in cats]))
                rep = np.mean([boot[unit][c]['method'][cond][m] - boot[unit][c]['base'][cond][m] for c in cats], axis=0)
                lo, hi = np.nanpercentile(rep, [2.5, 97.5])
                row.update({f'{m}_base': b, f'{m}_method': v, f'd_{m}': v - b, f'd_{m}_lo': float(lo),
                            f'd_{m}_hi': float(hi)})
            rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(0, 'bootstrap', f'B={args.boot} seed={args.seed} paired')
    out = bt.ROOT / f'results/compare_{args.name}'
    table.to_csv(out.with_suffix('.csv'), index=False, float_format='%.4f')
    out.with_suffix('.md').write_text(to_markdown(table, args))
    print(f'wrote {out}.csv / .md ({len(table)} rows)')


def pct(v, signed=False, nd=1):
    return f'{v * 100:{"+" if signed else ""}.{nd}f}'


def section(table, scope):
    t = table[table.scope == scope]
    head = ('| 조건 | 범주 수 | n 정상/불량 | FPR@R95 기준선 → 방법 (%) | **ΔFPR@R95 (%p)** | ΔFPR@R90 (%p) | ΔAUROC (%p) '
            '| ΔSegF1 bad-only (pt) | ΔSegF1 정상 포함 (pt) | CI 단위 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n')
    body = ''
    for r in t.itertuples():
        cells = []
        for m, nd in [('fpr_r95', 1), ('fpr_r90', 1), ('auroc', 1), ('segf1_badonly', 2), ('segf1_withgood', 2)]:
            d, lo, hi = getattr(r, f'd_{m}'), getattr(r, f'd_{m}_lo'), getattr(r, f'd_{m}_hi')
            s = f'{pct(d, True, nd)} [{pct(lo, True, nd)}, {pct(hi, True, nd)}]'
            cells.append(f'**{s}**' if m == 'fpr_r95' else s)
        body += (f'| {bt.cond_label(r)} | {r.n_categories} | {r.n_good}/{r.n_bad} | '
                 f'{pct(r.fpr_r95_base)} → {pct(r.fpr_r95_method)} | ' + ' | '.join(cells) + f' | {r.ci_unit} |\n')
    return head + body


def to_markdown(table, args):
    label = args.label or args.name
    md = [f'# {label}: 기준선 대비 paired Δ (MVTec AD 2 test_public)\n',
          f'Δ = 방법 − 기준선(SuperADD), 같은 이미지 재표집으로 계산한 paired 95% 부트스트랩 CI '
          f'(B={args.boot}, seed={args.seed}; image = (범주, 조명, 라벨) 안 이미지 재표집, scene = (범주, 라벨) 안 scene 재표집). '
          'FPR@R95/R90: 범주별 불량 이미지 전체로 임계값 고정. 주 수치 = vial 제외 7개 범주 macro, vial 별도, 8개 범주는 부록. '
          'ΔFPR은 음수가 좋음. 보호지표 = regular 행의 ΔSegF1 bad-only (−1pt 이내). † sheet_metal shift = 링 조명, ‡ can 제외 참고 행.\n',
          '## 주 수치: 7개 범주 macro (vial 제외)\n', section(table, 'macro_excl_vial'),
          '\n## vial (별도 행)\n', section(table, 'vial'),
          '\n## 부록 A. 8개 범주 macro (vial 포함)\n', section(table, 'macro_all'),
          '\n## 부록 B. 범주별\n']
    for c in bt.CATEGORIES:
        if c != 'vial':
            md += [f'\n### {c}\n', section(table, c)]
    return '\n'.join(md)


if __name__ == '__main__':
    main()
