"""Permutation null for the oracle per-lighting thresholds (eval/oracle_threshold.py).

The oracle gain has two sources: (1) real lighting information (spotlight good images score higher, so a
condition-specific threshold helps), and (2) in-sample optimism: any per-group threshold fitted on ~15 test
bad images per group lowers FPR, even for groups that carry no lighting information.
Null: within each category, the lighting labels are permuted among good images and, separately, among bad
images (group sizes kept). The oracle gain on the pseudo "spotlight" group under the null measures (2) alone.
One-sided p = P(null gain <= observed gain) (gain = Δ FPR@R95, negative is better), 7-category macro (no vial).

Usage: python -m eval.oracle_null [--perm 1000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval.oracle_threshold import RULES, category_metrics

ROOT = Path(__file__).resolve().parent.parent
CATS = ['can', 'fabric', 'fruit_jelly', 'rice', 'sheet_metal', 'wallplugs', 'walnuts']


def gains(data, cats, rng=None):
    out = {r: {g: [] for g in ['spotlight', 'regular']} for r in RULES}
    for c in cats:
        s, b, l = data[c]
        if rng is not None:
            l = l.copy()
            for lab in (True, False):
                i = np.flatnonzero(b == lab)
                l[i] = l[rng.permutation(i)]
        m = category_metrics(s, b, l)
        for r in RULES:
            for g in out[r]:
                out[r][g].append(m[r][g][0] - m['baseline'][g][0])
    return {r: {g: float(np.mean(v)) for g, v in d.items()} for r, d in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', type=Path, default=ROOT / 'results/superadd_image_scores.csv')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/oracle_null')
    ap.add_argument('--perm', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261208)
    args = ap.parse_args()
    df = pd.read_csv(args.scores)
    data = {c: (g.score.to_numpy(float), (g.label == 'bad').to_numpy(), g.lighting.to_numpy(str)) for c, g in df.groupby('category')}
    obs = gains(data, CATS)
    rng = np.random.default_rng([args.seed, 99])
    null = [gains(data, CATS, rng) for _ in range(args.perm)]
    rows = []
    for r in RULES[1:]:
        for g in ['spotlight', 'regular']:
            nv = np.array([n[r][g] for n in null])
            rows.append(dict(rule=r, group=g, observed=obs[r][g], null_mean=nv.mean(), null_lo=np.percentile(nv, 2.5),
                             null_hi=np.percentile(nv, 97.5), excess=obs[r][g] - nv.mean(), p_one_sided=(np.sum(nv <= obs[r][g]) + 1) / (len(nv) + 1)))
    t = pd.DataFrame(rows)
    t.insert(0, 'perm', f'n={args.perm} seed={args.seed}')
    t.to_csv(args.out.with_suffix('.csv'), index=False, float_format='%.4f')
    lines = ['# 오라클 임계값 이득의 순열 귀무분포 (7개 범주 macro, vial 제외)\n',
             f'범주마다 조명 라벨을 정상끼리, 불량끼리 무작위로 섞어(조건별 장수 유지) 같은 오라클을 적용한 이득(ΔFPR@R95). '
             f'관측 이득이 귀무 이득보다 크게 음수여야 조명 정보가 실제로 임계값 보정에 쓸모 있다는 뜻이다. 순열 {args.perm}회, seed {args.seed}.\n',
             '| 규칙 | 그룹 | 관측 Δ (%p) | 귀무 Δ 평균 [95% 범위] (%p) | 조명 정보에 의한 초과 이득 (%p) | 단측 p |', '|---|---|---:|---:|---:|---:|']
    for x in t.itertuples():
        lines.append(f'| {x.rule} | {x.group} | {x.observed*100:+.1f} | {x.null_mean*100:+.1f} [{x.null_lo*100:+.1f}, {x.null_hi*100:+.1f}] | '
                     f'{x.excess*100:+.1f} | {x.p_one_sided:.3f} |')
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
