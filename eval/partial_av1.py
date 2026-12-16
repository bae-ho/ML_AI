"""Partial A v1 evaluation (only the categories whose A v1 memory banks exist: can, fruit_jelly).

The overnight retrain was OOM-killed after can and fruit_jelly; this compares A v1 with the baseline on those
two categories only. It is a direction check, not a verdict (pre-registered verdict needs 7 categories).
Reported per category, A v1 vs baseline on the same images:
- image FPR@R95 / AUROC per lighting group (eval/baseline_table.category_metrics; thresholds per model)
- spotlight score inflation of good images: score(shift_k) - score(regular) of the same scene, divided by the
  model's own R95 threshold (so the two models are on a comparable scale); lower is better
- pixel SegF1 bad-only (protective metric) under regular lighting and all lighting, from the *_bin.png maps
CI: paired scene bootstrap (B, seed) of A v1 - baseline.

Usage: python -m eval.partial_av1 --av1 superadd/outputs/maps_spotlightaug --base ../analysis_lighting/maps/superadd
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eval.baseline_table import category_metrics, scene_clusters, scene_resample
from eval.metrics import threshold_at_recall
from eval.pixel_auroc import load_gt

ROOT = Path(__file__).resolve().parent.parent
CATS = ['can', 'fruit_jelly']
SHIFTS = ['shift_1', 'shift_2', 'shift_3', 'shift_4']


def load(maps, data, c):
    rows = []
    for label in ['good', 'bad']:
        for f in sorted((maps / c / label).glob('*.npy')):
            a = np.load(f)
            binary = cv2.imread(str(f.with_name(f'{f.stem}_bin.png')), cv2.IMREAD_UNCHANGED) > 0
            img = data / c / 'test_public' / label / f'{f.stem}.png'
            mask = data / c / 'test_public' / 'ground_truth' / 'bad' / f'{f.stem}_mask.png'
            gt = load_gt(mask if label == 'bad' else None, img, binary.shape)
            scene, lighting = f.stem.split('_', 1)
            rows.append(dict(label=label, scene=int(scene), lighting=lighting, stem=f.stem, score=float(a.max()),
                             tp=int((binary & gt).sum()), fp=int((binary & ~gt).sum()), fn=int((~binary & gt).sum())))
    return pd.DataFrame(rows).sort_values(['label', 'stem']).reset_index(drop=True)


def summary(d):
    s, b, l = d.score.to_numpy(), (d.label == 'bad').to_numpy(), d.lighting.to_numpy()
    m = category_metrics('x', s, b, l)
    out = {}
    for cond in ['regular', 'global_exposure', 'spotlight', 'all_lighting']:
        if cond in m:
            out[f'fpr_r95/{cond}'] = m[cond]['fpr_r95']
            out[f'auroc/{cond}'] = m[cond]['auroc']
    t = threshold_at_recall(s[b], 0.95)
    g = d[~b]
    reg = g[g.lighting == 'regular'].drop_duplicates('scene').set_index('scene').score  # bootstrap repeats scenes
    sh = g[g.lighting.isin(SHIFTS)]
    if len(sh):
        out['inflation/spotlight'] = float(np.mean((sh.score.to_numpy() - reg.loc[sh.scene].to_numpy()) / t))
    for name, sel in [('regular', d.lighting == 'regular'), ('all_lighting', np.ones(len(d), bool))]:
        x = d[sel & b]
        out[f'segf1_badonly/{name}'] = 2 * x.tp.sum() / max(2 * x.tp.sum() + x.fp.sum() + x.fn.sum(), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--av1', type=Path, default=ROOT / 'superadd/outputs/maps_spotlightaug')
    ap.add_argument('--base', type=Path, default=ROOT.parent / 'analysis_lighting/maps/superadd')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/partial_av1')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    args = ap.parse_args()
    rows = []
    for ci, c in enumerate(CATS):
        base, av1 = load(args.base, args.data, c), load(args.av1, args.data, c)
        assert (base.stem.values == av1.stem.values).all() and (base.label.values == av1.label.values).all()
        pb, pa = summary(base), summary(av1)
        b = (base.label == 'bad').to_numpy()
        cl = scene_clusters(base.scene.to_numpy(), b)
        rng = np.random.default_rng([args.seed, 31, ci])
        reps = []
        for _ in range(args.boot):
            idx = scene_resample(rng, cl)
            sb, sa = summary(base.iloc[idx].reset_index(drop=True)), summary(av1.iloc[idx].reset_index(drop=True))
            reps.append({k: sa[k] - sb[k] for k in pb if k in sb and k in sa})
        for k in pb:
            v = np.array([r[k] for r in reps if k in r])
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append(dict(category=c, metric=k, baseline=pb[k], av1=pa[k], delta=pa[k] - pb[k], lo=lo, hi=hi))
        print(c, 'done', flush=True)
    t = pd.DataFrame(rows)
    t.insert(0, 'bootstrap', f'B={args.boot} seed={args.seed} scene paired')
    t.to_csv(args.out.with_suffix('.csv'), index=False, float_format='%.4f')
    name = {'fpr_r95': 'FPR@R95 (%)', 'auroc': '이미지 AUROC (%)', 'inflation': '정상 점수 상승 / 임계값 (%)',
            'segf1_badonly': '픽셀 SegF1 bad-only (%)'}
    md = ['# A v1 부분 평가 (can, fruit_jelly): 기준선 대비\n',
          f'A v1 = 스포트라이트/그라디언트 증강으로 재학습한 메모리 뱅크(야간 배치에서 OOM 전에 저장된 2개 범주). '
          f'Δ = A v1 − 기준선, 괄호는 paired scene 부트스트랩 95% CI (B={args.boot}, seed={args.seed}). '
          '"정상 점수 상승"은 같은 scene의 regular 정상 이미지 대비 shift 정상 이미지 점수 증가를 그 모델의 R95 임계값으로 나눈 값(낮을수록 좋음). '
          '2개 범주만으로는 사전 등록한 판정을 할 수 없고, 방향만 본다.\n']
    for c in CATS:
        md += [f'\n## {c}\n', '| 지표 | 조건 | 기준선 | A v1 | Δ [95% CI] |', '|---|---|---:|---:|---:|']
        for r in t[t.category == c].itertuples():
            m, cond = r.metric.split('/')
            md.append(f'| {name[m]} | {cond} | {r.baseline*100:.1f} | {r.av1*100:.1f} | {r.delta*100:+.1f} [{r.lo*100:+.1f}, {r.hi*100:+.1f}] |')
    args.out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    print(f'wrote {args.out}.csv / .md')


if __name__ == '__main__':
    main()
