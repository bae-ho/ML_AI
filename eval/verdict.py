"""Verdict table: every method vs the baseline (and vs its matched simple control) in one table.

Reads results/compare_<name>.csv (eval/compare.py output). Main scope = 7-category macro without vial.
Pre-registered decision rule (README): continue if
    spotlight-group ΔFPR@R95 <= -10 %p   AND   regular SegF1 (bad-only) Δ >= -1 pt
otherwise switch to the analysis paper. SegF1 with good images is monitored only.

Usage: python -m eval.verdict
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
# name, label, matched-control comparison file (method vs its simple control) or None
METHODS = [
    ('control_norm', '대조군 1: 이미지별 점수 정규화', None),
    ('c2', 'C-2: 조명 인지 임계값 맵', 'c2_vs_control_norm'),
    ('globalaug', '대조군 2: 전역 밝기 증강 (예산 일치)', None),
    ('spotlightaug', 'A v1: 스포트라이트 증강', 'spotlightaug_vs_globalaug'),
    ('spotlightaug_c2', 'A+C (A v1 + C-2)', None),
]
FPR_GOAL, SEG_LIMIT = -0.10, -0.01
RETRAINED, N_CATS = ('globalaug', 'spotlightaug'), 8


def progress(name):
    """Retraining status: categories evaluated so far (results/retrain_by_category.csv)."""
    if name not in RETRAINED:
        return '–'
    t = pd.read_csv(R / 'retrain_by_category.csv')
    n = t[t.method == name].category.nunique()
    return f'완료 ({n}/{N_CATS})' if n == N_CATS else f'진행 중(완료 범주 {n}/{N_CATS})'


def get(t, cond, scope='macro_excl_vial'):
    return t[(t.scope == scope) & (t.condition == cond)].iloc[0]


def ci(r, m, nd=1):
    f = lambda v: f'{v * 100:+.{nd}f}'
    return f"{f(r[f'd_{m}'])} [{f(r[f'd_{m}_lo'])}, {f(r[f'd_{m}_hi'])}]"


def main():
    rows, md_rows = [], []
    for name, label, vs in METHODS:
        f = R / f'compare_{name}.csv'
        if not f.exists():
            continue
        t = pd.read_csv(f)
        sp, reg = get(t, 'spotlight'), get(t, 'regular')
        ok_fpr = sp.d_fpr_r95 <= FPR_GOAL
        ok_seg = reg.d_segf1_badonly >= SEG_LIMIT
        verdict = '계속' if (ok_fpr and ok_seg) else '전환'
        vs_txt = '–'
        row = dict(method=name, label=label, retrain_status=progress(name),
                   spotlight_fpr_r95_base=sp.fpr_r95_base, spotlight_fpr_r95_method=sp.fpr_r95_method,
                   d_spotlight_fpr_r95=sp.d_fpr_r95, d_spotlight_fpr_r95_lo=sp.d_fpr_r95_lo,
                   d_spotlight_fpr_r95_hi=sp.d_fpr_r95_hi, d_spotlight_fpr_r90=sp.d_fpr_r90,
                   d_spotlight_auroc=sp.d_auroc, d_regular_fpr_r95=reg.d_fpr_r95,
                   d_regular_segf1_badonly=reg.d_segf1_badonly, d_regular_segf1_badonly_lo=reg.d_segf1_badonly_lo,
                   d_regular_segf1_badonly_hi=reg.d_segf1_badonly_hi, d_regular_segf1_withgood=reg.d_segf1_withgood,
                   d_spotlight_segf1_withgood=sp.d_segf1_withgood, fpr_goal_met=ok_fpr, guardrail_met=ok_seg,
                   verdict=verdict)
        if vs and (R / f'compare_{vs}.csv').exists():
            v = get(pd.read_csv(R / f'compare_{vs}.csv'), 'spotlight')
            row.update(d_vs_control_spotlight_fpr_r95=v.d_fpr_r95, d_vs_control_lo=v.d_fpr_r95_lo,
                       d_vs_control_hi=v.d_fpr_r95_hi)
            vs_txt = ci(v, 'fpr_r95')
        rows.append(row)
        md_rows.append(
            f"| {label} | {progress(name)} | {sp.fpr_r95_base * 100:.1f} → {sp.fpr_r95_method * 100:.1f} | **{ci(sp, 'fpr_r95')}** | "
            f"{ci(sp, 'fpr_r90')} | {ci(sp, 'auroc')} | {vs_txt} | {ci(reg, 'fpr_r95')} | "
            f"**{ci(reg, 'segf1_badonly', 2)}** | {ci(reg, 'segf1_withgood', 2)} | {ci(sp, 'segf1_withgood', 2)} | "
            f"{'✔' if ok_fpr else '✘'} / {'✔' if ok_seg else '✘'} → **{verdict}** |")
    pd.DataFrame(rows).to_csv(R / 'verdict_table.csv', index=False, float_format='%.4f')
    head = ('| 방법 | 재학습 범주 | 국소 조명 FPR@R95 기준선 → 방법 (%) | **국소 조명 ΔFPR@R95 (%p)** | 국소 조명 ΔFPR@R90 | 국소 조명 ΔAUROC '
            '| 짝 대조군 대비 국소 조명 ΔFPR@R95 | regular ΔFPR@R95 | **regular ΔSegF1 bad-only (pt)** '
            '| regular ΔSegF1 정상 포함 | 국소 조명 ΔSegF1 정상 포함 | FPR 목표 / 보호지표 → 판정 |\n'
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n')
    md = ['# 판정 표: 기준선(SuperADD) 대비 paired Δ, 7개 범주 macro (vial 제외)\n',
          '괄호는 paired 95% 부트스트랩 CI (B=2000, seed 20261208; 단일 조명은 이미지 단위, 그룹은 scene 단위). '
          'ΔFPR은 음수가 좋음. 판정 기준(사전 등록): 국소 조명 ΔFPR@R95 ≤ −10%p 그리고 regular ΔSegF1(bad-only) ≥ −1pt → 계속, '
          '아니면 분석 논문으로 전환. 짝 대조군: C-2 ↔ 대조군 1, A v1 ↔ 전역 밝기 대조군 (같은 이미지 paired, 음수면 방법이 더 나음).\n',
          head + '\n'.join(md_rows) + '\n']
    (R / 'verdict_table.md').write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
